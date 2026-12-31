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

VARIANT(tiles_64_64, 4, 64, 4, true, NOTHING)
VARIANT(tiles_128_64, 8, 64, 4, true, NOTHING)

// What bounds the speed of the packed tiles: nothing left out, sums added
// without their scales, or every tile given the weights of the first, which stay
// in the GPU's cache.
enum Without { NONE, SCALING, MEMORY };

// What a block of threads stages for STAGE groups of a tile's HIGH rows and WIDE
// columns, 16 bytes at a time. Weights stay packed, two groups to 32 bytes, so
// they take half the room.
template <unsigned int THREADS, unsigned int HIGH, unsigned int WIDE, unsigned int STAGE, Without WITHOUT>
struct Stage {
    static constexpr unsigned int A_LINES = HIGH * STAGE * 2 / THREADS, B_LINES = WIDE * STAGE / THREADS;
    static constexpr unsigned int A_SCALES = HIGH * STAGE / THREADS, B_SCALES = WIDE * STAGE / THREADS;
    static constexpr unsigned int A_STRIDE = STAGE * 8 + 4, B_STRIDE = STAGE * 4 + 4;
    int4 a[A_LINES], b[B_LINES];
    float scales[A_SCALES], sums[A_SCALES];
    Scales by[B_SCALES];

    // Reads this thread's share of the groups from *first* on.
    __device__ __forceinline__ void fetch(const unsigned char* w, const float* from_scales, const float* from_sums,
                                          const signed char* qs, unsigned int t, unsigned int first, unsigned int row0,
                                          unsigned int col0, unsigned int rows, unsigned int cols, unsigned int k,
                                          unsigned int bytes) {
        unsigned int stride = row_bytes(Q4_K, bytes, k);
        const unsigned char* tile = w + (WITHOUT == MEMORY ? 0 : col0) * stride + first / Q4_K_GROUPS * bytes;
#pragma unroll
        for (unsigned int i = 0; i < A_LINES; i++) {
            unsigned int e = t + i * THREADS, at = e / (STAGE * 2);
            if (at < rows) a[i] = ((const int4*)(qs + (row0 + at) * k + first * 32))[e % (STAGE * 2)];
        }
#pragma unroll
        for (unsigned int i = 0; i < A_SCALES; i++) {
            unsigned int e = t + i * THREADS, at = e / STAGE, from = (row0 + at) * (k / 32) + first + e % STAGE;
            if (at < rows) {
                scales[i] = from_scales[from];
                sums[i] = from_sums[from];
            }
        }
#pragma unroll
        for (unsigned int i = 0; i < B_LINES; i++) {
            unsigned int e = t + i * THREADS, at = e / STAGE;
            if (at < cols) {
                b[i] = ((const int4*)(tile + at * stride + 16 + first % Q4_K_GROUPS * 16))[e % STAGE];
                by[i] = q4_k_scales(tile + at * stride, first % Q4_K_GROUPS + e % STAGE);
            }
        }
    }

    // Writes what fetch read to shared memory.
    __device__ __forceinline__ void store(unsigned int t, int4* as, int4* bs, float* a_scales, float* a_sums,
                                          float4* b_scales) const {
#pragma unroll
        for (unsigned int i = 0; i < A_LINES; i++) {
            unsigned int e = t + i * THREADS;
            as[e / (STAGE * 2) * (A_STRIDE / 4) + e % (STAGE * 2)] = a[i];
        }
#pragma unroll
        for (unsigned int i = 0; i < A_SCALES; i++) {
            unsigned int e = t + i * THREADS;
            a_scales[e % STAGE * HIGH + e / STAGE] = scales[i];
            a_sums[e % STAGE * HIGH + e / STAGE] = sums[i];
        }
#pragma unroll
        for (unsigned int i = 0; i < B_LINES; i++) {
            unsigned int e = t + i * THREADS;
            bs[e / STAGE * (B_STRIDE / 4) + e % STAGE] = b[i];
            float* to = (float*)b_scales + (e % STAGE * WIDE + e / STAGE) * 2;
            to[0] = by[i].scale;
            to[1] = by[i].minimum;
        }
    }
};

// tensor_tiles with packed weights: each of WARPS warps computes TILES times 16
// rows, reading a column's weights and scales once for all of them. AHEAD reads
// the next groups before it multiplies the present ones, so that the wait for
// memory overlaps the arithmetic.
template <unsigned int WARPS, unsigned int TILES, unsigned int WIDE, unsigned int STAGE, bool AHEAD, Without WITHOUT>
__device__ __forceinline__ void packed_tiles(const unsigned char* w, const float* scales, const float* sums,
                                             const signed char* qs, float* dst, unsigned int bytes, unsigned int n,
                                             unsigned int k, unsigned int count, int4* as, int4* bs, float* a_scales,
                                             float* a_sums, float4* b_scales) {
    constexpr unsigned int HIGH = 16 * WARPS * TILES, THREADS = 32 * WARPS, ACROSS = WIDE / 8;
    typedef Stage<THREADS, HIGH, WIDE, STAGE, WITHOUT> Staged;
    unsigned int t = threadIdx.x, r = t % 32 / 4, s = t % 4, row = t / 32 * 16 * TILES + r;
    unsigned int m = count / n, groups = k / 32, row0 = blockIdx.x * HIGH, col0 = blockIdx.y * WIDE;
    unsigned int rows = min(HIGH, m - row0), cols = min(WIDE, n - col0);
    float total[TILES][ACROSS][4];
#pragma unroll
    for (unsigned int i = 0; i < TILES * ACROSS * 4; i++) total[i / (ACROSS * 4)][i / 4 % ACROSS][i % 4] = 0.0f;
    Staged staged;
    if (AHEAD) staged.fetch(w, scales, sums, qs, t, 0, row0, col0, rows, cols, k, bytes);
    for (unsigned int first = 0; first < groups; first += STAGE) {
        if (!AHEAD) staged.fetch(w, scales, sums, qs, t, first, row0, col0, rows, cols, k, bytes);
        staged.store(t, as, bs, a_scales, a_sums, b_scales);
        __syncthreads();
        if (AHEAD && first + STAGE < groups)
            staged.fetch(w, scales, sums, qs, t, first + STAGE, row0, col0, rows, cols, k, bytes);
#pragma unroll
        for (unsigned int pair = 0; pair < STAGE / 2; pair++) {
            int a[2][TILES][4];
            float sx[2][TILES][2], mx[2][TILES][2];
#pragma unroll
            for (unsigned int i = 0; i < 2 * TILES; i++) {
                unsigned int half = i % 2, tile = i / 2, at = row + tile * 16, g = pair * 2 + half;
                const int* mine = (const int*)as + at * Staged::A_STRIDE + g * 8 + s;
                a[half][tile][0] = mine[0];
                a[half][tile][1] = mine[8 * Staged::A_STRIDE];
                a[half][tile][2] = mine[4];
                a[half][tile][3] = mine[8 * Staged::A_STRIDE + 4];
                sx[half][tile][0] = a_scales[g * HIGH + at];
                sx[half][tile][1] = a_scales[g * HIGH + at + 8];
                mx[half][tile][0] = a_sums[g * HIGH + at];
                mx[half][tile][1] = a_sums[g * HIGH + at + 8];
            }
#pragma unroll
            for (unsigned int j = 0; j < ACROSS; j++) {
                const int* theirs = (const int*)bs + (j * 8 + r) * Staged::B_STRIDE + pair * 8 + s;
                int low = theirs[0], high = theirs[4];
#pragma unroll
                for (unsigned int half = 0; half < 2; half++) {
                    int b[2] = {(low >> (4 * half)) & 0x0f0f0f0f, (high >> (4 * half)) & 0x0f0f0f0f};
                    float4 both = b_scales[(pair * 2 + half) * (WIDE / 2) + j * 4 + s];
#pragma unroll
                    for (unsigned int tile = 0; tile < TILES; tile++) {
                        int c[4];
                        multiply_tile(c, a[half][tile], b);
#pragma unroll
                        for (unsigned int i = 0; i < 4; i++) {
                            float scale = i % 2 ? both.z : both.x, minimum = i % 2 ? both.w : both.y;
                            total[tile][j][i] += WITHOUT == SCALING ? float(c[i])
                                                                   : (scale * sx[half][tile][i / 2]) * float(c[i]) +
                                                                         minimum * mx[half][tile][i / 2];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned int tile = 0; tile < TILES; tile++)
#pragma unroll
        for (unsigned int j = 0; j < ACROSS; j++)
#pragma unroll
            for (unsigned int i = 0; i < 4; i++) {
                unsigned int at = row + tile * 16 + i / 2 * 8, col = j * 8 + 2 * s + i % 2;
                if (at < rows && col < cols) dst[(row0 + at) * n + col0 + col] = total[tile][j][i];
            }
}

#define PACKED(name, warps, tiles, wide, stage, ahead, without)                                                       \
    extern "C" __global__ void name(const unsigned char* w, const float* scales, const float* sums,                   \
                                    const signed char* qs, float* dst, const float* bias, unsigned int kind,          \
                                    unsigned int bytes, unsigned int offset, unsigned int n, unsigned int k,          \
                                    unsigned int count) {                                                             \
        __shared__ int4 as[16 * warps * tiles * (stage * 2 + 1)], bs[wide * (stage + 1)];                             \
        __shared__ float a_scales[16 * warps * tiles * stage], a_sums[16 * warps * tiles * stage];                    \
        __shared__ float4 b_scales[wide / 2 * stage];                                                                 \
        packed_tiles<warps, tiles, wide, stage, ahead, without>(w, scales, sums, qs, dst, bytes, n, k, count, as, bs, \
                                                                a_scales, a_sums, b_scales);                          \
    }

PACKED(packed_64_64, 4, 1, 64, 4, false, NONE)
PACKED(packed_64_64_long, 4, 1, 64, 8, false, NONE)
PACKED(packed_128_64, 8, 1, 64, 4, false, NONE)
PACKED(packed_128_64_paired, 4, 2, 64, 4, false, NONE)
PACKED(packed_64_64_ahead, 4, 1, 64, 4, true, NONE)
PACKED(packed_128_64_ahead, 8, 1, 64, 4, true, NONE)
PACKED(packed_128_64_paired_ahead, 4, 2, 64, 4, true, NONE)
PACKED(packed_128_128_paired_ahead, 4, 2, 128, 4, true, NONE)
PACKED(packed_128_64_unscaled, 4, 2, 64, 4, true, SCALING)
PACKED(packed_128_64_cached, 4, 2, 64, 4, true, MEMORY)
