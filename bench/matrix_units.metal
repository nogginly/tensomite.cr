// Q4_0 products x · wᵀ through Metal 4's matmul2d, which runs on the M5's matrix
// units. matrix_units.cr compiles this once per variant, with these defined:
//
// - VALUE, TOTAL: the types of the operands and of their sums, `int8_t` and
//   `int`, or `half` and `float`. Both hold whole numbers, so sums are exact.
// - STEP: how many values of k each matmul2d takes, 32 or 64.
// - SCALING: 0 to only add up whole numbers; 1 to scale each block's sums and
//   add them in block order, asking matmul2d where each of a thread's sums
//   lies; 2 to do so with the places that MLX's kernels take for granted.
// - DIRECT: 1 to read x from device memory, not through threadgroup memory.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Outputs of a threadgroup, the values of k it stages at a time, the padding
// that keeps rows apart in threadgroup memory, and the rows of a SIMD group.
#define TILE 64
#define STAGE 64
#define STRIDE (STAGE + 16)
#define GROUP_ROWS 16
#define THREADS 128
// The sums each thread of a SIMD group of 32 holds: 16 x 64 / 32.
#define HELD 32

// One threadgroup of 4 SIMD groups per TILE x TILE outputs. dims is (rows, n, k),
// with rows and n multiples of TILE and k one of STAGE. It walks k by STAGE:
//
// 1. The threads copy the tile's activations and weights into threadgroup
//    memory, nibbles widened to values from -8 to 7, with the blocks' scales.
// 2. Each SIMD group multiplies its 16 rows by the 64 weight rows, STEP values
//    at a time.
kernel void matrix_units(device const uchar* w [[buffer(0)]],
                         device const float* scales [[buffer(1)]],
                         device int8_t* qs [[buffer(2)]],
                         device float* dst [[buffer(3)]],
                         constant uint3& dims [[buffer(4)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]],
                         uint simd_group [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup VALUE bs[TILE * STRIDE];
#if !DIRECT
    threadgroup VALUE as[TILE * STRIDE];
#endif
    threadgroup float b_scales[STAGE / 32 * TILE];
    uint n = dims.y, k = dims.z, blocks = k / 32;
    uint row0 = group.y * TILE, col0 = group.x * TILE, first_row = simd_group * GROUP_ROWS;

#if SCALING
    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(
        GROUP_ROWS, TILE, STEP, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
#else
    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(
        GROUP_ROWS, TILE, STEP, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
#endif
    mpp::tensor_ops::matmul2d<shape, execution_simdgroup> product;
    using a_extents = extents<int, STEP, GROUP_ROWS>;
    using b_extents = extents<int, STEP, TILE>;
#if DIRECT
    using a_tensor = tensor<device VALUE, a_extents, tensor_inline>;
#else
    using a_tensor = tensor<threadgroup VALUE, a_extents, tensor_inline>;
#endif
    using b_tensor = tensor<threadgroup VALUE, b_extents, tensor_inline>;
    auto sums = product.template get_destination_cooperative_tensor<a_tensor, b_tensor, TOTAL>();

    float total[HELD];
    ushort rows[HELD], cols[HELD];
    for (ushort i = 0; i < HELD; i++) {
        total[i] = 0.0f;
        sums[i] = 0;
        auto at = sums.get_multidimensional_index(i);
        cols[i] = at[0];
        rows[i] = at[1];
    }
    // The first of this thread's rows and columns, as MLX's kernels take them.
    uint quad = lane >> 2;
    uint near_row = (quad & 4) | ((lane >> 1) & 3), near_col = ((quad & 2) | (lane & 1)) * 4;

    for (uint start = 0; start < k; start += STAGE) {
        for (uint e = t; e < TILE * STAGE / 8; e += THREADS) {
            uint col = e / (STAGE / 8), word = e % (STAGE / 8), block = word / 4, s = word % 4;
            device const ushort* h =
                (device const ushort*)(w + ((col0 + col) * blocks + start / 32 + block) * 18 + 2 + 4 * s);
            uint pair = uint(h[0]) | uint(h[1]) << 16;
            uint low = ((pair & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
            uint high = (((pair >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
            uint to = col * STRIDE + block * 32 + 4 * s;
            for (uint i = 0; i < 4; i++) {
                bs[to + i] = VALUE(as_type<char4>(low)[i]);
                bs[to + 16 + i] = VALUE(as_type<char4>(high)[i]);
            }
        }
        for (uint e = t; e < TILE * STAGE / 32; e += THREADS) {
            uint col = e / (STAGE / 32), block = e % (STAGE / 32);
            b_scales[block * TILE + col] =
                float(*(device const half*)(w + ((col0 + col) * blocks + start / 32 + block) * 18));
        }
#if !DIRECT
        for (uint e = t; e < TILE * STAGE / 4; e += THREADS) {
            uint row = e / (STAGE / 4), s = e % (STAGE / 4);
            char4 x = as_type<char4>(((device const uint*)(qs + (row0 + row) * k + start))[s]);
            for (uint i = 0; i < 4; i++) as[row * STRIDE + 4 * s + i] = VALUE(x[i]);
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 0; step < STAGE; step += STEP) {
#if DIRECT
            a_tensor a(qs + (row0 + first_row) * k + start + step, a_extents(), array<int, 2>{1, int(k)});
#else
            a_tensor a(as + first_row * STRIDE + step, a_extents(), array<int, 2>{1, STRIDE});
#endif
            b_tensor b(bs + step, b_extents(), array<int, 2>{1, STRIDE});
            product.run(a, b, sums);
#if SCALING
            device const float* x_scales = scales + (row0 + first_row) * blocks + (start + step) / 32;
            threadgroup const float* w_scales = b_scales + step / 32 * TILE;
#endif
#if SCALING == 1
            for (ushort i = 0; i < HELD; i++) {
                float part = float(sums[i]) * w_scales[cols[i]] * x_scales[rows[i] * blocks];
                total[i] += part;
            }
#elif SCALING == 2
            float sx[2] = {x_scales[near_row * blocks], x_scales[(near_row + 8) * blocks]};
            for (ushort i = 0; i < HELD; i += 8) {
                threadgroup const float* d = w_scales + 2 * i + near_col;
                for (ushort j = 0; j < 4; j++) {
                    float near = float(sums[i + j]) * d[j] * sx[0];
                    float far = float(sums[i + 4 + j]) * d[j] * sx[1];
                    total[i + j] += near;
                    total[i + 4 + j] += far;
                }
            }
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (ushort i = 0; i < HELD; i++) {
#if SCALING == 2
        uint row = near_row + (i / 4 % 2) * 8, col = near_col + i / 8 * 16 + i % 4;
#else
        uint row = rows[i], col = cols[i];
#endif
        dst[(row0 + first_row + row) * n + col0 + col] = SCALING ? total[i] : float(sums[i]);
    }
}
