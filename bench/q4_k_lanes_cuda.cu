// Ways to load what a lane multiplies in one row of activations by Q4_K
// weights, timed by q4_k_lanes_cuda.cr beside the library's kernels. Compiled
// after cuda/prelude.cu and cuda/kernels.cu, and called as
// block_matmul_lanes_q4_k is, with up to MOST_WARPS warps a block.
#define MOST_WARPS 8

// Returns q4_k_scales's value from the block's first 16 bytes, loaded whole.
__device__ Scales scales_in(int4 head, unsigned int g) {
    unsigned int shift = g % 4 * 8, s = unsigned(head.y) >> shift & 0xffu, t = unsigned(head.z) >> shift & 0xffu;
    if (g < 4) {
        s &= 0x3fu;
        t &= 0x3fu;
    } else {
        unsigned int low = unsigned(head.w) >> shift & 0xffu;
        s = (low & 0x0fu) | (s >> 6) << 4;
        t = low >> 4 | (t >> 6) << 4;
    }
    unsigned int halves = unsigned(head.x);
    return Scales{half_to_float(halves & 0xffffu) * float(s), -(half_to_float(halves >> 16) * float(t))};
}

// The library's kernel, in order, but each lane loads the 16 bytes of its half
// pair, and each 16 of their activations, at once; with HEAD, the block's scales
// too. It loads DEPTH half-pairs before it computes with any, so that more
// loads are in flight.
template <bool HEAD, unsigned int DEPTH>
__device__ void q4_k_wide(const unsigned char* w, const float* scales, const float* sums, const signed char* qs,
                          float* dst, const float* bias, unsigned int kind, unsigned int bytes, unsigned int offset,
                          unsigned int n, unsigned int k, unsigned int count, float* parts) {
    unsigned int lane = threadIdx.x % 32, warp = threadIdx.x / 32, part = lane % 2;
    unsigned int output = blockIdx.x * (blockDim.x / 32) + warp, i = min(output, count - 1);
    unsigned int row = i / n, col = i % n, groups = k / 32;
    const unsigned char* weights = w + offset + col * row_bytes(kind, bytes, k);
    float* mine = parts + warp * LANE_STRIDE;
    float sum = 0.0f;
    for (unsigned int first = 0; first < groups; first += 32 * DEPTH) {
        int4 words[DEPTH], heads[DEPTH], low[DEPTH], high[DEPTH];
#pragma unroll
        for (unsigned int d = 0; d < DEPTH; d++) {
            unsigned int group = first + 32 * d + lane;
            if (group >= groups) continue;
            const int4* block = (const int4*)(weights + group / Q4_K_GROUPS * bytes);
            const int4* a = (const int4*)(qs + row * k + group / 2 * 64);
            words[d] = block[1 + group % Q4_K_GROUPS];
            if (HEAD) heads[d] = block[0];
            low[d] = a[part];
            high[d] = a[2 + part];
        }
#pragma unroll
        for (unsigned int d = 0; d < DEPTH; d++) {
            unsigned int start = first + 32 * d, group = start + lane;
            int even = 0, odd = 0;
            if (group < groups) {
                even = __dp4a(words[d].x & 0x0f0f0f0f, low[d].x, even);
                even = __dp4a(words[d].y & 0x0f0f0f0f, low[d].y, even);
                even = __dp4a(words[d].z & 0x0f0f0f0f, low[d].z, even);
                even = __dp4a(words[d].w & 0x0f0f0f0f, low[d].w, even);
                odd = __dp4a((words[d].x >> 4) & 0x0f0f0f0f, high[d].x, odd);
                odd = __dp4a((words[d].y >> 4) & 0x0f0f0f0f, high[d].y, odd);
                odd = __dp4a((words[d].z >> 4) & 0x0f0f0f0f, high[d].z, odd);
                odd = __dp4a((words[d].w >> 4) & 0x0f0f0f0f, high[d].w, odd);
            }
            int other = __shfl_xor_sync(0xffffffffu, part == 0 ? odd : even, 1);
            if (group < groups) {
                unsigned int at = row * groups + group, g = group % Q4_K_GROUPS;
                Scales by = HEAD ? scales_in(heads[d], g) : q4_k_scales(weights + group / Q4_K_GROUPS * bytes, g);
                mine[lane] = (by.scale * scales[at]) * float((part == 0 ? even : odd) + other) + by.minimum * sums[at];
            }
            __syncwarp();
            if (lane == 0 && start < groups) {
                unsigned int run = min(groups - start, 32u);
                for (unsigned int j = 0; j < run; j++) sum += mine[j];
            }
            __syncwarp();
        }
    }
    if (lane == 0 && output < count) dst[output] = with_bias(sum, bias, col);
}

#define VARIANT(name, head, depth)                                                                                \
    extern "C" __global__ void name(const unsigned char* w, const float* scales, const float* sums,               \
                                    const signed char* qs, float* dst, const float* bias, unsigned int kind,      \
                                    unsigned int bytes, unsigned int offset, unsigned int n, unsigned int k,      \
                                    unsigned int count) {                                                         \
        __shared__ float parts[MOST_WARPS * LANE_STRIDE];                                                         \
        q4_k_wide<head, depth>(w, scales, sums, qs, dst, bias, kind, bytes, offset, n, k, count, parts);          \
    }

VARIANT(q4_k_wide_values, false, 1)
VARIANT(q4_k_wide_all, true, 1)
VARIANT(q4_k_wide_two, true, 2)

// Reads each row 16 bytes a load and adds up its words. The sum is written so
// that no load is dropped.
extern "C" __global__ void q4_k_reading(const unsigned char* w, const float* scales, const float* sums,
                                        const signed char* qs, float* dst, const float* bias, unsigned int kind,
                                        unsigned int bytes, unsigned int offset, unsigned int n, unsigned int k,
                                        unsigned int count) {
    unsigned int lane = threadIdx.x % 32, output = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    unsigned int stride = row_bytes(kind, bytes, k), col = min(output, count - 1) % n;
    const int4* lines = (const int4*)(w + offset + col * stride);
    int sum = 0;
    for (unsigned int at = lane; at < stride / 16; at += 32) {
        int4 line = lines[at];
        sum += line.x ^ line.y ^ line.z ^ line.w;
    }
    for (int width = 16; width > 0; width /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, width);
    if (lane == 0 && output < count) dst[output] = float(sum);
}
