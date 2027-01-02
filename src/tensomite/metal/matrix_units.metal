// Kernels for the M5's GPU matrix units, which matmul2d reaches in Metal 4.
// Compiled apart from kernels.metal, after the headers it needs and the prelude,
// and only for GPUs that have the units.

// Outputs on each side of a threadgroup's tile, the values of k it stages at a
// time, and the bytes between rows of them in threadgroup memory, padded so
// that reads avoid bank conflicts.
#define UNIT_TILE 64u
#define UNIT_STAGE 64u
#define UNIT_STRIDE 80u
#define UNIT_THREADS 128u
// The rows of a SIMD group, and the sums each of its 32 threads holds.
#define UNIT_ROWS 16u
#define UNIT_SUMS 32u
// Unrolls a loop over a thread's sums in full. Without it, whether matmul2d's
// results are indexed by constants is left to the compiler, and the kernel may
// run at a quarter of its speed.
#define EACH_SUM _Pragma("clang loop unroll(full)")

// x · wᵀ for a block-format weight and many rows, on the matrix units: one
// threadgroup of 4 SIMD groups per UNIT_TILE x UNIT_TILE outputs. KIND is that
// of Blocks, and not Q4_K (see block_matmul_units_q4_k). It walks k by UNIT_STAGE:
//
// 1. The threads copy the tile's weights into threadgroup memory, each word
//    once, nibbles widened to bytes (less 8 for Q4_0), with their scales. The
//    units read the activations from their buffer.
// 2. Block by block, each SIMD group multiplies its 16 rows by the 64 weight
//    rows in whole numbers, and each thread scales its sums and adds them to
//    its totals.
//
// The units add in no stated order, which cannot matter for whole numbers of 32
// bits. Contributions are added in block order from zero, with
// block_contribution's expressions, so the bits are those of
// block_matmul_f32. The weights must start at an even byte offset. The units read
// UNIT_ROWS rows of activations at a time, so the buffer must go on past the last
// row to a multiple of that many; what it holds there does not matter.
template <uint KIND>
kernel void block_matmul_units(device const uchar* w [[buffer(0)]],
                               device const float* scales [[buffer(1)]],
                               device const float* sums [[buffer(2)]],
                               device const char* qs [[buffer(3)]],
                               device float* dst [[buffer(4)]],
                               device const float* bias [[buffer(5)]],
                               constant Blocks& b [[buffer(6)]],
                               constant uint3& dims [[buffer(7)]],
                               constant uint& count [[buffer(8)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint t [[thread_index_in_threadgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr uint ROW_WORDS = UNIT_STRIDE / 4, STAGE_BLOCKS = UNIT_STAGE / 32;
    // A stored block's words of quantised values, and the bytes before them.
    constexpr uint WORDS = KIND == 0 ? 8 : 4, HEAD = KIND == 2 ? 4 : 2;
    threadgroup uint bs[UNIT_TILE * ROW_WORDS];
    threadgroup float b_scales[STAGE_BLOCKS * UNIT_TILE];
    threadgroup float b_minimums[STAGE_BLOCKS * UNIT_TILE];
    uint n = dims.x, k = dims.y, m = count / n, blocks = k / 32;
    uint row0 = group.y * UNIT_TILE, col0 = group.x * UNIT_TILE;
    uint rows = min(UNIT_TILE, m - row0), cols = min(UNIT_TILE, n - col0);
    uint first_row = simd_group * UNIT_ROWS, stride = row_bytes(b, k);

    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(
        int(UNIT_ROWS), int(UNIT_TILE), 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
    using a_extents = extents<int, 32, int(UNIT_ROWS)>;
    using b_extents = extents<int, 32, int(UNIT_TILE)>;
    using a_tensor = tensor<device int8_t, a_extents, tensor_inline>;
    using b_tensor = tensor<threadgroup int8_t, b_extents, tensor_inline>;
    auto whole = multiply.template get_destination_cooperative_tensor<a_tensor, b_tensor, int>();

    // The totals of this thread's outputs, their places in the tile, and the
    // blocks before their rows of activations; rows past the last read its.
    float total[UNIT_SUMS];
    ushort at_row[UNIT_SUMS], at_col[UNIT_SUMS];
    uint x_blocks[UNIT_SUMS];
    EACH_SUM
    for (ushort i = 0; i < UNIT_SUMS; i++) {
        total[i] = 0.0f;
        auto place = whole.get_multidimensional_index(i);
        at_col[i] = place[0];
        at_row[i] = first_row + place[1];
        x_blocks[i] = (row0 + min(uint(at_row[i]), rows - 1)) * blocks;
    }
    device int8_t* mine = (device int8_t*)(qs + (row0 + first_row) * k);
    for (uint first = 0; first < blocks; first += STAGE_BLOCKS) {
        uint run = min(STAGE_BLOCKS, blocks - first);
        for (uint e = t; e < cols * STAGE_BLOCKS * WORDS; e += UNIT_THREADS) {
            uint col = e / (STAGE_BLOCKS * WORDS), c = e / WORDS % STAGE_BLOCKS, s = e % WORDS;
            if (c >= run) continue;
            device const uchar* p = w + b.offset + (col0 + col) * stride + (first + c) * b.bytes;
            device const ushort* h = (device const ushort*)(p + HEAD + 4 * s);
            uint word = uint(h[0]) | uint(h[1]) << 16, to = col * ROW_WORDS + c * 8 + s;
            if (KIND == 0) {
                bs[to] = word;
            } else {
                uint low = word & 0x0f0f0f0fu, high = (word >> 4) & 0x0f0f0f0fu;
                // Less 8 in each byte, with no borrow between bytes.
                bs[to] = KIND == 1 ? (low + 0x78787878u) ^ 0x80808080u : low;
                bs[to + 4] = KIND == 1 ? (high + 0x78787878u) ^ 0x80808080u : high;
            }
        }
        for (uint e = t; e < cols * STAGE_BLOCKS; e += UNIT_THREADS) {
            uint col = e / STAGE_BLOCKS, c = e % STAGE_BLOCKS;
            if (c >= run) continue;
            device const uchar* p = w + b.offset + (col0 + col) * stride + (first + c) * b.bytes;
            b_scales[c * UNIT_TILE + col] = block_half(p);
            if (KIND == 2) b_minimums[c * UNIT_TILE + col] = block_half(p + 2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (first_row < rows) {
            for (uint c = 0; c < run; c++) {
                a_tensor a(mine + (first + c) * 32, a_extents(), array<int, 2>{1, int(k)});
                b_tensor y((threadgroup int8_t*)(bs + c * 8), b_extents(), array<int, 2>{1, int(UNIT_STRIDE)});
                multiply.run(a, y, whole);
                EACH_SUM
                for (ushort i = 0; i < UNIT_SUMS; i++) {
                    uint x_block = x_blocks[i] + first + c;
                    float sum = float(whole[i]), sx = scales[x_block], d = b_scales[c * UNIT_TILE + at_col[i]];
                    float part;
                    if (KIND == 0) part = sum * (d * sx);
                    else if (KIND == 1) part = sum * d * sx;
                    else part = (d * sx) * sum + b_minimums[c * UNIT_TILE + at_col[i]] * sums[x_block];
                    total[i] += part;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    EACH_SUM
    for (ushort i = 0; i < UNIT_SUMS; i++) {
        if (at_row[i] < rows && at_col[i] < cols)
            dst[(row0 + at_row[i]) * n + col0 + at_col[i]] = with_bias(total[i], bias, col0 + at_col[i], dims.z);
    }
}

INSTANCE(block_matmul_units_q8_0, block_matmul_units<0>)
INSTANCE(block_matmul_units_q4_0, block_matmul_units<1>)
INSTANCE(block_matmul_units_q4_1, block_matmul_units<2>)

// block_matmul_units for Q4_K, which scales half a block of four groups at a time
// (see half_contribution). A stage is two groups, whose nibbles share 32 bytes,
// so a half takes two: each thread adds its sums times the groups' codes, whole
// numbers, over both, and then scales them. Staging a whole half instead takes
// twice the threadgroup memory and is slower.
//
// A threadgroup has any number of SIMD groups, each of which adds UNIT_ROWS rows to
// its tile, so that more rows share the unpacked weights. The units also multiply
// the minimums' codes t by the groups' sums, Σ t·Σy, in the two bytes that
// quantize_halves_q8_f32 splits each sum into, 128 · high + low: t multiplies the
// low one and 128 · t the high. All of it is whole numbers below 2^24. The units
// take depths in multiples of 16, so 8 zeros follow these 8 values.
kernel void block_matmul_units_q4_k(device const uchar* w [[buffer(0)]],
                                    device const float* scales [[buffer(1)]],
                                    device const short* sums [[buffer(2)]],
                                    device const char* qs [[buffer(3)]],
                                    device float* dst [[buffer(4)]],
                                    device const float* bias [[buffer(5)]],
                                    constant Blocks& b [[buffer(6)]],
                                    constant uint3& dims [[buffer(7)]],
                                    constant uint& count [[buffer(8)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint t [[thread_index_in_threadgroup]],
                                    uint threads [[threads_per_threadgroup]],
                                    uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr uint ROW_WORDS = UNIT_STRIDE / 4, GROUPS = UNIT_STAGE / 32;
    threadgroup uint bs[UNIT_TILE * ROW_WORDS];
    threadgroup float b_codes[GROUPS * UNIT_TILE];
    // Of half a block: its block's scales, and the codes of its groups' minimums.
    threadgroup float2 b_scales[UNIT_TILE];
    threadgroup half b_minimums[UNIT_TILE * 16];
    uint n = dims.x, k = dims.y, m = count / n, blocks = k / 32;
    uint tall = threads / 32 * UNIT_ROWS, row0 = group.y * tall, col0 = group.x * UNIT_TILE;
    uint rows = min(tall, m - row0), cols = min(UNIT_TILE, n - col0);
    uint first_row = simd_group * UNIT_ROWS, stride = row_bytes(b, k);

    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(
        int(UNIT_ROWS), int(UNIT_TILE), 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
    using a_extents = extents<int, 32, int(UNIT_ROWS)>;
    using b_extents = extents<int, 32, int(UNIT_TILE)>;
    using a_tensor = tensor<device int8_t, a_extents, tensor_inline>;
    using b_tensor = tensor<threadgroup int8_t, b_extents, tensor_inline>;
    auto product = multiply.get_destination_cooperative_tensor<a_tensor, b_tensor, int>();

    constexpr auto low_shape = mpp::tensor_ops::matmul2d_descriptor(
        int(UNIT_ROWS), int(UNIT_TILE), 16, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<low_shape, execution_simdgroup> multiply_lows;
    using low_a_extents = extents<int, 16, int(UNIT_ROWS)>;
    using low_b_extents = extents<int, 16, int(UNIT_TILE)>;
    using low_a_tensor = tensor<device int8_t, low_a_extents, tensor_inline>;
    using low_b_tensor = tensor<threadgroup half, low_b_extents, tensor_inline>;
    auto lows = multiply_lows.get_destination_cooperative_tensor<low_a_tensor, low_b_tensor, float>();

    // The totals of this thread's outputs, the whole numbers of the half so far,
    // the outputs' places in the tile, and the halves before their rows of
    // activations; rows past the last read its.
    float total[UNIT_SUMS], whole[UNIT_SUMS];
    ushort at_row[UNIT_SUMS], at_col[UNIT_SUMS];
    uint x_halves[UNIT_SUMS];
    EACH_SUM
    for (ushort i = 0; i < UNIT_SUMS; i++) {
        total[i] = 0.0f;
        whole[i] = 0.0f;
        auto place = product.get_multidimensional_index(i);
        at_col[i] = place[0];
        at_row[i] = first_row + place[1];
        x_halves[i] = (row0 + min(uint(at_row[i]), rows - 1)) * (blocks / HALF_GROUPS);
    }
    device int8_t* mine = (device int8_t*)(qs + (row0 + first_row) * k);
    device int8_t* my_sums = (device int8_t*)(sums + m * blocks + (row0 + first_row) * blocks);
    // No stage writes minimums before its first barrier.
    for (uint e = t; e < UNIT_TILE * 16; e += threads) b_minimums[e] = 0.0h;
    for (uint first = 0; first < blocks; first += GROUPS) {
        uint inside = first % HALF_GROUPS, half_at = first / HALF_GROUPS % 2;
        bool last = inside + GROUPS == HALF_GROUPS;
        for (uint e = t; e < cols * 8; e += threads) {
            uint col = e / 8, s = e % 8, to = col * ROW_WORDS + s;
            device const uchar* p = w + b.offset + (col0 + col) * stride + first / 8 * b.bytes;
            uint word = ((device const uint*)(p + 16 + first % 8 * 16))[s];
            bs[to] = word & 0x0f0f0f0fu;
            bs[to + 8] = (word >> 4) & 0x0f0f0f0fu;
        }
        for (uint col = t; col < cols; col += threads) {
            device const uchar* p = w + b.offset + (col0 + col) * stride + first / 8 * b.bytes;
            float4 codes = group_codes(p, half_at, 0);
            for (uint c = 0; c < GROUPS; c++) b_codes[c * UNIT_TILE + col] = codes[inside + c];
            if (last) {
                b_scales[col] = float2(block_half(p), block_half(p + 2));
                float4 minimums = group_codes(p, half_at, 1);
                for (uint g = 0; g < 4; g++) {
                    b_minimums[col * 16 + g * 2] = half(minimums[g]);
                    b_minimums[col * 16 + g * 2 + 1] = half(minimums[g] * 128.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (first_row < rows) {
            for (uint c = 0; c < GROUPS; c++) {
                a_tensor a(mine + (first + c) * 32, a_extents(), array<int, 2>{1, int(k)});
                b_tensor y((threadgroup int8_t*)(bs + c * 8), b_extents(), array<int, 2>{1, int(UNIT_STRIDE)});
                multiply.run(a, y, product);
                EACH_SUM
                for (ushort i = 0; i < UNIT_SUMS; i++) whole[i] += b_codes[c * UNIT_TILE + at_col[i]] * float(product[i]);
            }
            if (last) {
                low_a_tensor a(my_sums + first / HALF_GROUPS * HALF_GROUPS * 2, low_a_extents(), array<int, 2>{1, int(blocks * 2)});
                low_b_tensor y(b_minimums, low_b_extents(), array<int, 2>{1, 16});
                multiply_lows.run(a, y, lows);
                EACH_SUM
                for (ushort i = 0; i < UNIT_SUMS; i++) {
                    float2 by = b_scales[at_col[i]];
                    total[i] += half_contribution(by.x, by.y, scales[x_halves[i] + first / HALF_GROUPS], whole[i], lows[i]);
                    whole[i] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    EACH_SUM
    for (ushort i = 0; i < UNIT_SUMS; i++) {
        if (at_row[i] < rows && at_col[i] < cols)
            dst[(row0 + at_row[i]) * n + col0 + at_col[i]] = with_bias(total[i], bias, col0 + at_col[i], dims.z);
    }
}
