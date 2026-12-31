// Products of many rows by Q4_K weights on the GPU's tensor cores, timed by
// tensor_cores.cr. Compiled after cuda/prelude.cu and cuda/kernels.cu.

// Sets c to the products of 16 rows of 32 signed bytes and 8 columns of 32,
// summed as whole numbers. The 32 threads of a warp call it together. Thread t,
// with r = t / 4 and s = t % 4, gives words s and s + 4 of
//
// - row r in a[0] and a[2], and of row r + 8 in a[1] and a[3];
// - column r in b[0] and b[1];
//
// and takes, for columns 2s and 2s + 1, row r in c[0] and c[1], and row r + 8 in
// c[2] and c[3]. Needs a GPU of compute capability 8.0 or later.
#ifdef __CUDACC__
__device__ __forceinline__ void multiply_tile(int* c, const int* a, const int* b) {
    c[0] = c[1] = c[2] = c[3] = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

// What bounds the speed: nothing left out, sums added without their scales, or
// weights and activations staged once and never again.
enum Leave { NOTHING, SCALES, STAGING };

// Words between rows of a tile's staged values: 4 more than they fill, so that a
// warp's reads fall in 32 different banks.
#define STAGED(groups) ((groups) * 8 + 4)

// x · wᵀ for Q4_K: a block of threads computes 16 * WARPS rows by WIDE columns
// of outputs, each warp 16 rows of them, and walks k by STAGE groups of 32
// values, a multiple of 2 (a divisor of 8):
//
// 1. The threads copy the tile's activations and weights for those groups into
//    shared memory, nibbles widened to bytes, with their scales.
// 2. For each group, each warp multiplies its 16 rows by 8 columns at a time on
//    the tensor cores, and each thread scales its 4 sums and adds them to its
//    totals, in group order.
//
// The sums are of whole numbers, so their order does not matter, and the scales
// are applied as the library applies them, so the bits are the library's. With
// ROWS_FIRST, blocks of threads that run side by side share their columns, that
// is, their weights.
template <unsigned int WARPS, unsigned int WIDE, unsigned int STAGE, bool ROWS_FIRST, Leave LEAVE>
__device__ __forceinline__ void tensor_tiles(const unsigned char* w, const float* scales, const float* sums,
                                             const signed char* qs, float* dst, unsigned int bytes, unsigned int n,
                                             unsigned int k, unsigned int count, int* as, int* bs, float* a_scales,
                                             float* a_sums, float* b_scales, float* b_minimums) {
    constexpr unsigned int HIGH = 16 * WARPS, THREADS = 32 * WARPS, STRIDE = STAGED(STAGE), ACROSS = WIDE / 8;
    unsigned int t = threadIdx.x, r = t % 32 / 4, s = t % 4, row = t / 32 * 16 + r;
    unsigned int m = count / n, groups = k / 32, stride = row_bytes(Q4_K, bytes, k);
    unsigned int row0 = (ROWS_FIRST ? blockIdx.x : blockIdx.y) * HIGH, col0 = (ROWS_FIRST ? blockIdx.y : blockIdx.x) * WIDE;
    unsigned int rows = min(HIGH, m - row0), cols = min(WIDE, n - col0);
    float total[ACROSS][4];
#pragma unroll
    for (unsigned int j = 0; j < ACROSS; j++)
#pragma unroll
        for (unsigned int i = 0; i < 4; i++) total[j][i] = 0.0f;
    for (unsigned int first = 0; first < groups; first += STAGE) {
        if (LEAVE != STAGING || first == 0) {
            for (unsigned int e = t; e < rows * STAGE * 8; e += THREADS) {
                unsigned int at = e / (STAGE * 8), word = e % (STAGE * 8);
                as[at * STRIDE + word] = ((const int*)(qs + (row0 + at) * k + first * 32))[word];
            }
            for (unsigned int e = t; e < rows * STAGE; e += THREADS) {
                unsigned int at = e / STAGE, g = e % STAGE, from = (row0 + at) * groups + first + g;
                a_scales[g * HIGH + at] = scales[from];
                a_sums[g * HIGH + at] = sums[from];
            }
            for (unsigned int e = t; e < cols * STAGE * 4; e += THREADS) {
                unsigned int at = e / (STAGE * 4), word = e % (STAGE * 4), pair = word / 8;
                const unsigned char* block = w + (col0 + at) * stride + first / Q4_K_GROUPS * bytes;
                int both = ((const int*)(block + 16 + first % Q4_K_GROUPS * 16))[word];
                int* to = bs + at * STRIDE + pair * 16 + word % 8;
                to[0] = both & 0x0f0f0f0f;
                to[8] = (both >> 4) & 0x0f0f0f0f;
            }
            for (unsigned int e = t; e < cols * STAGE; e += THREADS) {
                unsigned int at = e / STAGE, g = first + e % STAGE;
                Scales by = q4_k_scales(w + (col0 + at) * stride + g / Q4_K_GROUPS * bytes, g % Q4_K_GROUPS);
                b_scales[e % STAGE * WIDE + at] = by.scale;
                b_minimums[e % STAGE * WIDE + at] = by.minimum;
            }
        }
        __syncthreads();
#pragma unroll
        for (unsigned int g = 0; g < STAGE; g++) {
            const int* mine = as + row * STRIDE + g * 8 + s;
            int a[4] = {mine[0], mine[8 * STRIDE], mine[4], mine[8 * STRIDE + 4]};
            float sx[2] = {a_scales[g * HIGH + row], a_scales[g * HIGH + row + 8]};
            float mx[2] = {a_sums[g * HIGH + row], a_sums[g * HIGH + row + 8]};
#pragma unroll
            for (unsigned int j = 0; j < ACROSS; j++) {
                const int* theirs = bs + (j * 8 + r) * STRIDE + g * 8 + s;
                int b[2] = {theirs[0], theirs[4]}, c[4];
                multiply_tile(c, a, b);
#pragma unroll
                for (unsigned int i = 0; i < 4; i++) {
                    if (LEAVE == SCALES) {
                        total[j][i] += float(c[i]);
                    } else {
                        unsigned int col = g * WIDE + j * 8 + 2 * s + i % 2;
                        total[j][i] += (b_scales[col] * sx[i / 2]) * float(c[i]) + b_minimums[col] * mx[i / 2];
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned int j = 0; j < ACROSS; j++)
#pragma unroll
        for (unsigned int i = 0; i < 4; i++) {
            unsigned int at = row + i / 2 * 8, col = j * 8 + 2 * s + i % 2;
            if (at < rows && col < cols) dst[(row0 + at) * n + col0 + col] = total[j][i];
        }
}

#define VARIANT(name, warps, cols, groups, rows_first, leave)                                                         \
    extern "C" __global__ void name(const unsigned char* w, const float* scales, const float* sums,                   \
                                    const signed char* qs, float* dst, const float* bias, unsigned int kind,          \
                                    unsigned int bytes, unsigned int offset, unsigned int n, unsigned int k,          \
                                    unsigned int count) {                                                             \
        __shared__ int as[16 * warps * STAGED(groups)], bs[cols * STAGED(groups)];                                    \
        __shared__ float a_scales[16 * warps * groups], a_sums[16 * warps * groups];                                  \
        __shared__ float b_scales[cols * groups], b_minimums[cols * groups];                                          \
        tensor_tiles<warps, cols, groups, rows_first, leave>(w, scales, sums, qs, dst, bytes, n, k, count, as, bs,    \
                                                             a_scales, a_sums, b_scales, b_minimums);                 \
    }

VARIANT(tiles_64_64_columns, 4, 64, 4, false, NOTHING)
VARIANT(tiles_64_64, 4, 64, 4, true, NOTHING)
VARIANT(tiles_64_64_long, 4, 64, 8, true, NOTHING)
VARIANT(tiles_64_128, 4, 128, 4, true, NOTHING)
VARIANT(tiles_128_64, 8, 64, 4, true, NOTHING)
VARIANT(tiles_128_128, 8, 128, 4, true, NOTHING)
VARIANT(tiles_128_128_short, 8, 128, 2, true, NOTHING)
VARIANT(tiles_128_128_unscaled, 8, 128, 4, true, SCALES)
VARIANT(tiles_128_128_unstaged, 8, 128, 4, true, STAGING)
