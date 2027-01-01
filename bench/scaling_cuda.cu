// Products by Q4_K weights on the tensor cores with one activation scale to 256
// values, timed by scaling_cuda.cr. Compiled after cuda/prelude.cu, blocks.cu and
// matrix_units.cu.

// Returns the 6-bit codes of four groups of the Q4_K block at p, a byte each, the
// first lowest: of the scales, or with `of` 1 the minimums. `half` picks groups 0
// to 3 or 4 to 7.
__device__ int q4_k_codes(const int* p, unsigned int half, unsigned int of) {
    int top = p[1 + of];
    if (half == 0) return top & 0x3f3f3f3f;
    return ((p[3] >> (4 * of)) & 0x0f0f0f0f) | ((top >> 2) & 0x30303030);
}

// units_matmul for Q4_K, walking k by STAGE groups, 4 or 8. Activations have one
// scale for each block of 256 values, and the sum of each group's as an int16.
// For each output, with q, a, s and t a block's values, activations and codes:
//
// 1. S = Σ s · Σ q · a and M = Σ t · Σ a, over the stage's groups, are whole
//    numbers, whose order of addition does not matter.
// 2. sx · (d · S - dm · M) is added to the output's total, with FUSED in fused
//    multiply-adds. Without SCALED, S alone is.
template <unsigned int WARPS, unsigned int STAGE, bool FUSED, bool SCALED>
__device__ void whole_matmul(const unsigned char* w, const float* scales, const short* sums, const signed char* qs,
                             float* dst, unsigned int n, unsigned int k, unsigned int count) {
    constexpr unsigned int HIGH = 32 * WARPS, ACROSS = UNIT_COLS / 8, QUADS = STAGE / 4;
    constexpr unsigned int A_STRIDE = STAGE * 8 + 4, B_STRIDE = STAGE * 4 + 4;
    __shared__ int4 as[HIGH * A_STRIDE / 4], bs[UNIT_COLS * B_STRIDE / 4];
    __shared__ float a_scales[HIGH];
    __shared__ int a_sums[HIGH * STAGE / 2];
    // For columns 2i and 2i + 1: the scale and minimum of each one's block, and
    // the codes of four groups' scales and minimums.
    __shared__ float4 b_scales[UNIT_COLS / 2];
    __shared__ int4 b_codes[QUADS * UNIT_COLS / 2];
    unsigned int t = threadIdx.x, threads = blockDim.x, r = t % 32 / 4, s = t % 4, row = t / 32 * 32 + r;
    unsigned int m = count / n, groups = k / 32, stride = k / 256 * 144;
    unsigned int row0 = blockIdx.x * HIGH, col0 = blockIdx.y * UNIT_COLS;
    unsigned int rows = min(HIGH, m - row0), cols = min(UNIT_COLS, n - col0);
    float total[UNIT_TILES][ACROSS][4];
#pragma unroll
    for (unsigned int i = 0; i < UNIT_TILES * ACROSS * 4; i++) total[i / (ACROSS * 4)][i / 4 % ACROSS][i % 4] = 0.0f;
    for (unsigned int first = 0; first < groups; first += STAGE) {
        unsigned int inside = first % Q4_K_GROUPS;
        for (unsigned int e = t; e < rows * STAGE * 2; e += threads) {
            unsigned int at = e / (STAGE * 2), line = e % (STAGE * 2);
            as[at * (A_STRIDE / 4) + line] = ((const int4*)(qs + (row0 + at) * k + first * 32))[line];
        }
        for (unsigned int e = t; e < rows * STAGE / 2; e += threads) {
            unsigned int at = e / (STAGE / 2), pair = e % (STAGE / 2);
            a_sums[pair * HIGH + at] = ((const int*)(sums + (row0 + at) * groups + first))[pair];
            if (pair == 0) a_scales[at] = scales[(row0 + at) * (groups / Q4_K_GROUPS) + first / Q4_K_GROUPS];
        }
        for (unsigned int e = t; e < cols * STAGE; e += threads) {
            unsigned int at = e / STAGE, g = e % STAGE;
            const unsigned char* p = w + (col0 + at) * stride + first / Q4_K_GROUPS * 144;
            bs[at * (B_STRIDE / 4) + g] = ((const int4*)(p + 16 + inside * 16))[g];
            if (g == 0) {
                ((float*)b_scales)[at * 2] = block_half(p);
                ((float*)b_scales)[at * 2 + 1] = block_half(p + 2);
            }
            if (g % 4 == 0) {
                int* to = (int*)b_codes + (g / 4 * UNIT_COLS + at) * 2;
                to[0] = q4_k_codes((const int*)p, (inside + g) / 4, 0);
                to[1] = q4_k_codes((const int*)p, (inside + g) / 4, 1);
            }
        }
        __syncthreads();
        int a[STAGE][UNIT_TILES][4], a_sum[STAGE / 2][UNIT_TILES][2];
        float sx[UNIT_TILES][2];
#pragma unroll
        for (unsigned int i = 0; i < STAGE * UNIT_TILES; i++) {
            unsigned int g = i / UNIT_TILES, tile = i % UNIT_TILES, at = row + tile * 16;
            const int* mine = (const int*)as + at * A_STRIDE + g * 8 + s;
#pragma unroll
            for (unsigned int part = 0; part < 4; part++) a[g][tile][part] = mine[part % 2 * 8 * A_STRIDE + part / 2 * 4];
#pragma unroll
            for (unsigned int below = 0; below < 2; below++) {
                if (g % 2 == 0) a_sum[g / 2][tile][below] = a_sums[g / 2 * HIGH + at + below * 8];
                if (g == 0) sx[tile][below] = a_scales[at + below * 8];
            }
        }
#pragma unroll
        for (unsigned int j = 0; j < ACROSS; j++) {
            int whole[UNIT_TILES][4], low[UNIT_TILES][4];
#pragma unroll
            for (unsigned int i = 0; i < UNIT_TILES * 4; i++) whole[i / 4][i % 4] = low[i / 4][i % 4] = 0;
#pragma unroll
            for (unsigned int quad = 0; quad < QUADS; quad++) {
                int4 codes = b_codes[quad * (UNIT_COLS / 2) + j * 4 + s];
#pragma unroll
                for (unsigned int i = 0; SCALED && i < UNIT_TILES * 4; i++) {
                    int minimums = i % 2 ? codes.w : codes.y, tile = i / 4, below = i % 4 / 2;
                    low[tile][i % 4] = __dp2a_lo(a_sum[quad * 2][tile][below], minimums, low[tile][i % 4]);
                    low[tile][i % 4] = __dp2a_hi(a_sum[quad * 2 + 1][tile][below], minimums, low[tile][i % 4]);
                }
#pragma unroll
                for (unsigned int pair = quad * 2; pair < quad * 2 + 2; pair++) {
                    const int* theirs = (const int*)bs + (j * 8 + r) * B_STRIDE + pair * 8 + s;
                    int words[2] = {theirs[0], theirs[4]};
#pragma unroll
                    for (unsigned int half = 0; half < 2; half++) {
                        unsigned int g = pair * 2 + half;
                        int b[2] = {(words[0] >> (4 * half)) & 0x0f0f0f0f, (words[1] >> (4 * half)) & 0x0f0f0f0f};
                        int code[2] = {(codes.x >> (g % 4 * 8)) & 0xff, (codes.z >> (g % 4 * 8)) & 0xff};
#pragma unroll
                        for (unsigned int tile = 0; tile < UNIT_TILES; tile++) {
                            int c[4];
                            multiply_tile(c, a[g][tile], b);
#pragma unroll
                            for (unsigned int i = 0; i < 4; i++) whole[tile][i] += SCALED ? c[i] * code[i % 2] : c[i];
                        }
                    }
                }
            }
            float4 both = b_scales[j * 4 + s];
#pragma unroll
            for (unsigned int i = 0; i < UNIT_TILES * 4; i++) {
                unsigned int tile = i / 4, part = i % 4;
                float d = part % 2 ? both.z : both.x, dm = part % 2 ? both.w : both.y, x = sx[tile][part / 2];
                float sum = float(whole[tile][part]), minimum = float(low[tile][part]);
                if (!SCALED) total[tile][j][part] += sum;
                else if (FUSED) total[tile][j][part] = fmaf(x, fmaf(d, sum, -(dm * minimum)), total[tile][j][part]);
                else total[tile][j][part] += x * (d * sum - dm * minimum);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned int i = 0; i < UNIT_TILES * ACROSS * 4; i++) {
        unsigned int tile = i / (ACROSS * 4), j = i / 4 % ACROSS, part = i % 4;
        unsigned int at = row + tile * 16 + part / 2 * 8, col = j * 8 + 2 * s + part % 2;
        if (at < rows && col < cols) dst[(row0 + at) * n + col0 + col] = total[tile][j][part];
    }
}

#define WHOLE(name, warps, stage, fused, scaled)                                                                      \
    extern "C" __global__ void name(const unsigned char* w, const float* scales, const short* sums,                   \
                                    const signed char* qs, float* dst, const float* bias, unsigned int kind,          \
                                    unsigned int bytes, unsigned int offset, unsigned int n, unsigned int k,          \
                                    unsigned int count) {                                                             \
        whole_matmul<warps, stage, fused, scaled>(w, scales, sums, qs, dst, n, k, count);                             \
    }

WHOLE(whole_128_8, 4, 8, false, true)
WHOLE(whole_128_8_fused, 4, 8, true, true)
WHOLE(whole_64_8, 2, 8, false, true)
WHOLE(whole_128_4, 4, 4, false, true)
WHOLE(whole_128_4_fused, 4, 4, true, true)
WHOLE(whole_128_4_unscaled, 4, 4, false, false)
