// Ways to multiply one row of activations by Q4_K weights, timed by
// q4_k_lanes_cuda.cr beside the library's kernels. Compiled after
// cuda/prelude.cu and cuda/kernels.cu, and called as block_matmul_lanes_q4_k is.

// What a lane takes at a time: 16 bytes, holding half the values of each of two
// groups, whose sums neighbours swap; 32 bytes, holding both groups; or one
// group, reading the same 32 bytes as the lane beside it.
enum Share { HALF_PAIR, PAIR, GROUP };

// One output a warp. ORDERED adds the groups' contributions in order, as the
// library does; otherwise each lane adds its own and shuffles add the lanes'.
template <Share SHARE, bool ORDERED>
__device__ void q4_k_lanes(const unsigned char* w, const float* scales, const float* sums, const signed char* qs,
                           float* dst, const float* bias, unsigned int kind, unsigned int bytes, unsigned int offset,
                           unsigned int n, unsigned int k, unsigned int count, float* parts) {
    constexpr unsigned int EACH = SHARE == PAIR ? 2 : 1, WORDS = SHARE == HALF_PAIR ? 4 : 8;
    unsigned int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned int output = blockIdx.x * (blockDim.x / 32) + warp, i = min(output, count - 1);
    unsigned int row = i / n, col = i % n, groups = k / 32;
    const unsigned char* weights = w + offset + col * row_bytes(kind, bytes, k);
    float* mine = parts + warp * 66;
    float sum = 0.0f;
    for (unsigned int start = 0; start < groups; start += 32 * EACH) {
        unsigned int group = start + lane * EACH, g = group % Q4_K_GROUPS, at = row * groups + group;
        const unsigned char* p = weights + group / Q4_K_GROUPS * bytes;
        int even = 0, odd = 0;
        if (group < groups) {
            const int* a = (const int*)(qs + row * k + group / 2 * 64);
            const int* words = (const int*)(p + 16 + g / 2 * 32);
            if (SHARE == HALF_PAIR) {
                a += group % 2 * 4;
                words += group % 2 * 4;
            }
#pragma unroll
            for (unsigned int j = 0; j < WORDS; j++) {
                int word = words[j];
                if (SHARE == GROUP) {
                    even = __dp4a((word >> g % 2 * 4) & 0x0f0f0f0f, a[g % 2 * 8 + j], even);
                } else {
                    even = __dp4a(word & 0x0f0f0f0f, a[j], even);
                    odd = __dp4a((word >> 4) & 0x0f0f0f0f, a[8 + j], odd);
                }
            }
        }
        if (SHARE == HALF_PAIR) {
            int other = __shfl_xor_sync(0xffffffffu, g % 2 == 0 ? odd : even, 1);
            even = (g % 2 == 0 ? even : odd) + other;
        }
        if (group < groups) {
            Scales by = q4_k_scales(p, g);
            float first = (by.scale * scales[at]) * float(even) + by.minimum * sums[at], second = 0.0f;
            if (SHARE == PAIR) {
                by = q4_k_scales(p, g + 1);
                second = (by.scale * scales[at + 1]) * float(odd) + by.minimum * sums[at + 1];
            }
            if (ORDERED) {
                mine[lane * EACH] = first;
                if (SHARE == PAIR) mine[lane * EACH + 1] = second;
            } else {
                sum += first + second;
            }
        }
        if (ORDERED) {
            __syncwarp();
            if (lane == 0) {
                unsigned int run = min(groups - start, 32 * EACH);
                for (unsigned int j = 0; j < run; j++) sum += mine[j];
            }
            __syncwarp();
        }
    }
    if (!ORDERED)
        for (int width = 16; width > 0; width /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, width);
    if (lane == 0 && output < count) dst[output] = with_bias(sum, bias, col);
}

#define VARIANT(name, share, ordered)                                                                             \
    extern "C" __global__ void name(const unsigned char* w, const float* scales, const float* sums,               \
                                    const signed char* qs, float* dst, const float* bias, unsigned int kind,      \
                                    unsigned int bytes, unsigned int offset, unsigned int n, unsigned int k,      \
                                    unsigned int count) {                                                         \
        __shared__ float parts[BLOCK_WARPS * 66];                                                                 \
        q4_k_lanes<share, ordered>(w, scales, sums, qs, dst, bias, kind, bytes, offset, n, k, count, parts);      \
    }

VARIANT(q4_k_pairs, PAIR, true)
VARIANT(q4_k_groups, GROUP, true)
VARIANT(q4_k_halves_unordered, HALF_PAIR, false)
VARIANT(q4_k_pairs_unordered, PAIR, false)
VARIANT(q4_k_groups_unordered, GROUP, false)

// Reads each row's words, 16 bytes a lane at a time, and adds them up: a bound
// on every other kernel's speed. The sum is written so that no load is dropped.
extern "C" __global__ void q4_k_reading(const unsigned char* w, const float* scales, const float* sums,
                                        const signed char* qs, float* dst, const float* bias, unsigned int kind,
                                        unsigned int bytes, unsigned int offset, unsigned int n, unsigned int k,
                                        unsigned int count) {
    unsigned int lane = threadIdx.x % 32, output = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    unsigned int stride = row_bytes(kind, bytes, k), col = min(output, count - 1) % n;
    const int* words = (const int*)(w + offset + col * stride);
    int sum = 0;
    for (unsigned int at = lane * 4; at < stride / 4; at += 128)
        sum += words[at] ^ words[at + 1] ^ words[at + 2] ^ words[at + 3];
    for (int width = 16; width > 0; width /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, width);
    if (lane == 0 && output < count) dst[output] = float(sum);
}
