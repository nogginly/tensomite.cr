// Products by block-format weights on the GPU's tensor cores, which multiply rows
// of 32 bytes from compute capability 8.0. Compiled by NVRTC after prelude.cu and
// blocks.cu, for one format at a time: that of UNITS_KIND (0 Q8_0, 1 Q4_0, 2 Q4_1,
// 3 Q4_K), or all of them without it.

// Sets c to the products of 16 rows of 32 signed bytes and 8 columns of 32,
// summed as whole numbers. The 32 threads of a warp call it together. Thread t,
// with r = t / 4 and s = t % 4, gives words s and s + 4 of
//
// - row r in a[0] and a[2], and of row r + 8 in a[1] and a[3];
// - column r in b[0] and b[1];
//
// and takes, for columns 2s and 2s + 1, row r in c[0] and c[1], and row r + 8 in
// c[2] and c[3].
#ifdef __CUDACC__
__device__ __forceinline__ void multiply_tile(int* c, const int* a, const int* b) {
    c[0] = c[1] = c[2] = c[3] = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

// Outputs of a block of threads, rows by columns, those rows a warp computes, in
// tiles of 16, and the groups of 32 values a block takes at a time.
#define UNIT_ROWS 128u
#define UNIT_COLS 64u
#define UNIT_TILES 2u
#define UNIT_GROUPS 4u

// x · wᵀ for a block-format weight and many rows, on the tensor cores: one block
// of up to 4 warps per UNIT_ROWS x UNIT_COLS outputs, each warp computing 32 of
// the rows. It walks k by UNIT_GROUPS groups of 32 values:
//
// 1. The threads copy those groups of the block's activations and weights into
//    shared memory, nibbles still packed, with their scales.
// 2. For 8 columns at a time, each warp unpacks the weights and multiplies them
//    by its two tiles of rows, and each thread adds the contributions of its 8
//    outputs to their totals, in group order.
//
// A group's integer dot product is exact, and contributions are added from zero
// with block_contribution's expressions, so the result has the host's bits.
// Blocks of threads that run side by side share their columns, and so their
// weights. The weights must start at an even byte offset, and the activations at
// a multiple of 16.
template <unsigned int KIND>
__device__ void units_matmul(const unsigned char* w, const float* scales, const float* sums, const signed char* qs,
                             float* dst, const float* bias, unsigned int bytes, unsigned int offset, unsigned int n,
                             unsigned int k, unsigned int count) {
    // Words of a group's weights, and the bytes before them. Each row of words is
    // padded by 4, so that a warp's reads avoid bank conflicts.
    constexpr unsigned int WORDS = KIND == 0 ? 8 : 4, HEAD = KIND == 2 ? 4 : 2, ACROSS = UNIT_COLS / 8;
    constexpr unsigned int A_STRIDE = UNIT_GROUPS * 8 + 4, B_STRIDE = UNIT_GROUPS * WORDS + 4;
    __shared__ int4 as[UNIT_ROWS * A_STRIDE / 4], bs[UNIT_COLS * B_STRIDE / 4];
    __shared__ float a_scales[UNIT_GROUPS * UNIT_ROWS], a_sums[UNIT_GROUPS * UNIT_ROWS];
    // The scales and minimums of columns 2i and 2i + 1, for each group.
    __shared__ float4 b_scales[UNIT_GROUPS * UNIT_COLS / 2];
    unsigned int t = threadIdx.x, threads = blockDim.x, r = t % 32 / 4, s = t % 4, row = t / 32 * 32 + r;
    unsigned int m = count / n, groups = k / 32, stride = row_bytes(KIND, bytes, k);
    unsigned int row0 = blockIdx.x * UNIT_ROWS, col0 = blockIdx.y * UNIT_COLS;
    unsigned int rows = min(UNIT_ROWS, m - row0), cols = min(UNIT_COLS, n - col0);
    float total[UNIT_TILES][ACROSS][4];
#pragma unroll
    for (unsigned int i = 0; i < UNIT_TILES * ACROSS * 4; i++) total[i / (ACROSS * 4)][i / 4 % ACROSS][i % 4] = 0.0f;
    for (unsigned int first = 0; first < groups; first += UNIT_GROUPS) {
        unsigned int run = min(UNIT_GROUPS, groups - first);
        for (unsigned int e = t; e < rows * UNIT_GROUPS * 2; e += threads) {
            unsigned int at = e / (UNIT_GROUPS * 2), line = e % (UNIT_GROUPS * 2);
            if (line < run * 2) as[at * (A_STRIDE / 4) + line] = ((const int4*)(qs + (row0 + at) * k + first * 32))[line];
        }
        for (unsigned int e = t; e < rows * UNIT_GROUPS; e += threads) {
            unsigned int at = e / UNIT_GROUPS, g = e % UNIT_GROUPS, from = (row0 + at) * groups + first + g;
            if (g < run) {
                a_scales[g * UNIT_ROWS + at] = scales[from];
                a_sums[g * UNIT_ROWS + at] = sums[from];
            }
        }
        for (unsigned int e = t; e < cols * UNIT_GROUPS * WORDS; e += threads) {
            unsigned int at = e / (UNIT_GROUPS * WORDS), g = e / WORDS % UNIT_GROUPS, word = e % WORDS;
            if (g >= run) continue;
            int packed = word_at(w + offset + (col0 + at) * stride + (first + g) * bytes + HEAD + 4 * word);
            // Q4_0's nibbles less 8, as signed ones.
            ((int*)bs)[at * B_STRIDE + g * WORDS + word] = KIND == 1 ? packed ^ int(0x88888888u) : packed;
        }
        for (unsigned int e = t; e < cols * UNIT_GROUPS; e += threads) {
            unsigned int at = e / UNIT_GROUPS, g = e % UNIT_GROUPS;
            if (g >= run) continue;
            const unsigned char* p = w + offset + (col0 + at) * stride;
            float* to = (float*)b_scales + (g * UNIT_COLS + at) * 2;
            p += (first + g) * bytes;
            to[0] = block_half(p);
            to[1] = KIND == 2 ? block_half(p + 2) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (unsigned int pair = 0; pair < UNIT_GROUPS / 2; pair++) {
            int a[2][UNIT_TILES][4];
            float sx[2][UNIT_TILES][2], mx[2][UNIT_TILES][2];
#pragma unroll
            for (unsigned int i = 0; i < 2 * UNIT_TILES; i++) {
                unsigned int half = i % 2, tile = i / 2, at = row + tile * 16, g = pair * 2 + half;
                const int* mine = (const int*)as + at * A_STRIDE + g * 8 + s;
#pragma unroll
                for (unsigned int part = 0; part < 4; part++)
                    a[half][tile][part] = mine[part % 2 * 8 * A_STRIDE + part / 2 * 4];
#pragma unroll
                for (unsigned int below = 0; below < 2; below++) {
                    sx[half][tile][below] = a_scales[g * UNIT_ROWS + at + below * 8];
                    mx[half][tile][below] = a_sums[g * UNIT_ROWS + at + below * 8];
                }
            }
#pragma unroll
            for (unsigned int j = 0; j < ACROSS; j++) {
                const int* theirs = (const int*)bs + (j * 8 + r) * B_STRIDE + pair * 2 * WORDS + s;
                int words[2] = {theirs[0], theirs[4]};
#pragma unroll
                for (unsigned int half = 0; half < 2; half++) {
                    unsigned int g = pair * 2 + half;
                    if (g >= run) continue;
                    int b[2];
                    if (KIND == 0) {
                        b[0] = half == 0 ? words[0] : theirs[8];
                        b[1] = half == 0 ? words[1] : theirs[12];
                    } else if (KIND == 1) {
                        // In the high halves of the bytes, which makes the sums 16 times theirs.
                        b[0] = (words[half] << 4) & int(0xf0f0f0f0u);
                        b[1] = words[half] & int(0xf0f0f0f0u);
                    } else {
                        b[0] = words[half] & 0x0f0f0f0f;
                        b[1] = (words[half] >> 4) & 0x0f0f0f0f;
                    }
                    float4 both = b_scales[g * (UNIT_COLS / 2) + j * 4 + s];
#pragma unroll
                    for (unsigned int tile = 0; tile < UNIT_TILES; tile++) {
                        int c[4];
                        multiply_tile(c, a[half][tile], b);
#pragma unroll
                        for (unsigned int i = 0; i < 4; i++) {
                            float d = i % 2 ? both.z : both.x, low = i % 2 ? both.w : both.y, x = sx[half][tile][i / 2];
                            float part;
                            if (KIND == 0) part = float(c[i]) * (d * x);
                            else if (KIND == 1) part = float(c[i] >> 4) * d * x;
                            else part = (d * x) * float(c[i]) + low * mx[half][tile][i / 2];
                            total[tile][j][i] += part;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned int tile = 0; tile < UNIT_TILES; tile++)
#pragma unroll
        for (unsigned int j = 0; j < ACROSS; j++)
#pragma unroll
            for (unsigned int i = 0; i < 4; i++) {
                unsigned int at = row + tile * 16 + i / 2 * 8, col = j * 8 + 2 * s + i % 2;
                if (at < rows && col < cols) dst[(row0 + at) * n + col0 + col] = with_bias(total[tile][j][i], bias, col0 + col);
            }
}

// units_matmul for Q4_K, whose activations share a scale for each UNIT_GROUPS
// groups, half a block, and have a 16-bit sum for each group. In step 2, each
// thread adds those groups' sums times their codes, as whole numbers, and then
// the half's contribution to each of its outputs. The weights must start at a
// multiple of 16, as the activations must.
__device__ void units_matmul_q4_k(const unsigned char* w, const float* scales, const short* sums, const signed char* qs,
                                  float* dst, const float* bias, unsigned int bytes, unsigned int offset,
                                  unsigned int n, unsigned int k, unsigned int count) {
    // Each row of words is padded by 4, so that a warp's reads avoid bank conflicts.
    constexpr unsigned int ACROSS = UNIT_COLS / 8, A_STRIDE = UNIT_GROUPS * 8 + 4, B_STRIDE = UNIT_GROUPS * 4 + 4;
    __shared__ int4 as[UNIT_ROWS * A_STRIDE / 4], bs[UNIT_COLS * B_STRIDE / 4];
    __shared__ float a_scales[UNIT_ROWS];
    // The sums of a row's groups, two to an int.
    __shared__ int a_sums[UNIT_GROUPS / 2 * UNIT_ROWS];
    // For columns 2i and 2i + 1: each one's block's scale and minimum, and the
    // codes of the groups' scales and minimums.
    __shared__ float4 b_scales[UNIT_COLS / 2];
    __shared__ int4 b_codes[UNIT_COLS / 2];
    unsigned int t = threadIdx.x, threads = blockDim.x, r = t % 32 / 4, s = t % 4, row = t / 32 * 32 + r;
    unsigned int m = count / n, groups = k / 32, stride = row_bytes(Q4_K, bytes, k);
    unsigned int row0 = blockIdx.x * UNIT_ROWS, col0 = blockIdx.y * UNIT_COLS;
    unsigned int rows = min(UNIT_ROWS, m - row0), cols = min(UNIT_COLS, n - col0);
    float total[UNIT_TILES][ACROSS][4];
#pragma unroll
    for (unsigned int i = 0; i < UNIT_TILES * ACROSS * 4; i++) total[i / (ACROSS * 4)][i / 4 % ACROSS][i % 4] = 0.0f;
    for (unsigned int first = 0; first < groups; first += UNIT_GROUPS) {
        for (unsigned int e = t; e < rows * UNIT_GROUPS * 2; e += threads) {
            unsigned int at = e / (UNIT_GROUPS * 2), line = e % (UNIT_GROUPS * 2);
            as[at * (A_STRIDE / 4) + line] = ((const int4*)(qs + (row0 + at) * k + first * 32))[line];
        }
        for (unsigned int e = t; e < rows * UNIT_GROUPS / 2; e += threads) {
            unsigned int at = e / (UNIT_GROUPS / 2), pair = e % (UNIT_GROUPS / 2), from = (row0 + at) * groups + first;
            a_sums[pair * UNIT_ROWS + at] = ((const int*)(sums + from))[pair];
            if (pair == 0) a_scales[at] = scales[from / UNIT_GROUPS];
        }
        for (unsigned int e = t; e < cols * UNIT_GROUPS; e += threads) {
            unsigned int at = e / UNIT_GROUPS, g = e % UNIT_GROUPS, half = first / UNIT_GROUPS % 2;
            const unsigned char* p = w + offset + (col0 + at) * stride + first / Q4_K_GROUPS * bytes;
            bs[at * (B_STRIDE / 4) + g] = ((const int4*)(p + 16 + half * 64))[g];
            if (g < 2) {
                ((float*)b_scales)[at * 2 + g] = block_half(p + 2 * g);
                ((int*)b_codes)[at * 2 + g] = q4_k_codes(p, half, g);
            }
        }
        __syncthreads();
        int a[UNIT_GROUPS][UNIT_TILES][4], a_sum[UNIT_GROUPS / 2][UNIT_TILES][2];
        float sx[UNIT_TILES][2];
#pragma unroll
        for (unsigned int i = 0; i < UNIT_GROUPS * UNIT_TILES; i++) {
            unsigned int g = i / UNIT_TILES, tile = i % UNIT_TILES, at = row + tile * 16;
            const int* mine = (const int*)as + at * A_STRIDE + g * 8 + s;
#pragma unroll
            for (unsigned int part = 0; part < 4; part++) a[g][tile][part] = mine[part % 2 * 8 * A_STRIDE + part / 2 * 4];
#pragma unroll
            for (unsigned int below = 0; below < 2; below++) {
                if (g % 2 == 0) a_sum[g / 2][tile][below] = a_sums[g / 2 * UNIT_ROWS + at + below * 8];
                if (g == 0) sx[tile][below] = a_scales[at + below * 8];
            }
        }
#pragma unroll
        for (unsigned int j = 0; j < ACROSS; j++) {
            int4 codes = b_codes[j * 4 + s];
            int whole[UNIT_TILES][4], low[UNIT_TILES][4];
#pragma unroll
            for (unsigned int i = 0; i < UNIT_TILES * 4; i++) {
                unsigned int tile = i / 4, part = i % 4;
                int minimums = part % 2 ? codes.w : codes.y;
                whole[tile][part] = 0;
                low[tile][part] = __dp2a_lo(a_sum[0][tile][part / 2], minimums, 0);
                low[tile][part] = __dp2a_hi(a_sum[1][tile][part / 2], minimums, low[tile][part]);
            }
#pragma unroll
            for (unsigned int g = 0; g < UNIT_GROUPS; g++) {
                const int* theirs = (const int*)bs + (j * 8 + r) * B_STRIDE + g / 2 * 8 + s;
                unsigned int shift = g % 2 * 4;
                int b[2] = {(theirs[0] >> shift) & 0x0f0f0f0f, (theirs[4] >> shift) & 0x0f0f0f0f};
                int code[2] = {(codes.x >> (8 * g)) & 0xff, (codes.z >> (8 * g)) & 0xff};
#pragma unroll
                for (unsigned int tile = 0; tile < UNIT_TILES; tile++) {
                    int c[4];
                    multiply_tile(c, a[g][tile], b);
#pragma unroll
                    for (unsigned int i = 0; i < 4; i++) whole[tile][i] += c[i] * code[i % 2];
                }
            }
            float4 both = b_scales[j * 4 + s];
#pragma unroll
            for (unsigned int i = 0; i < UNIT_TILES * 4; i++) {
                unsigned int tile = i / 4, part = i % 4;
                float d = part % 2 ? both.z : both.x, dm = part % 2 ? both.w : both.y;
                total[tile][j][part] += half_contribution(d, dm, sx[tile][part / 2], whole[tile][part], low[tile][part]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned int i = 0; i < UNIT_TILES * ACROSS * 4; i++) {
        unsigned int tile = i / (ACROSS * 4), j = i / 4 % ACROSS, part = i % 4;
        unsigned int at = row + tile * 16 + part / 2 * 8, col = j * 8 + 2 * s + part % 2;
        if (at < rows && col < cols) dst[(row0 + at) * n + col0 + col] = with_bias(total[tile][j][part], bias, col0 + col);
    }
}

#if !defined(UNITS_KIND) || UNITS_KIND == 0
extern "C" __global__ void block_matmul_units_q8_0(const unsigned char* w, const float* scales, const float* sums,
                                                    const signed char* qs, float* dst, const float* bias,
                                                    unsigned int kind, unsigned int bytes, unsigned int offset,
                                                    unsigned int n, unsigned int k, unsigned int count) {
    units_matmul<0>(w, scales, sums, qs, dst, bias, bytes, offset, n, k, count);
}
#endif

#if !defined(UNITS_KIND) || UNITS_KIND == 1
extern "C" __global__ void block_matmul_units_q4_0(const unsigned char* w, const float* scales, const float* sums,
                                                    const signed char* qs, float* dst, const float* bias,
                                                    unsigned int kind, unsigned int bytes, unsigned int offset,
                                                    unsigned int n, unsigned int k, unsigned int count) {
    units_matmul<1>(w, scales, sums, qs, dst, bias, bytes, offset, n, k, count);
}
#endif

#if !defined(UNITS_KIND) || UNITS_KIND == 2
extern "C" __global__ void block_matmul_units_q4_1(const unsigned char* w, const float* scales, const float* sums,
                                                    const signed char* qs, float* dst, const float* bias,
                                                    unsigned int kind, unsigned int bytes, unsigned int offset,
                                                    unsigned int n, unsigned int k, unsigned int count) {
    units_matmul<2>(w, scales, sums, qs, dst, bias, bytes, offset, n, k, count);
}
#endif

#if !defined(UNITS_KIND) || UNITS_KIND == 3
extern "C" __global__ void block_matmul_units_q4_k(const unsigned char* w, const float* scales, const short* sums,
                                                    const signed char* qs, float* dst, const float* bias,
                                                    unsigned int kind, unsigned int bytes, unsigned int offset,
                                                    unsigned int n, unsigned int k, unsigned int count) {
    units_matmul_q4_k(w, scales, sums, qs, dst, bias, bytes, offset, n, k, count);
}
#endif
