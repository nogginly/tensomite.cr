// block_matmul_units_q4_k with less threadgroup memory, timed by q4_k_metal.cr
// beside the library's. Compiled after matrix_units.metal.

// STAGE is how many values of k are staged at a time, 64 or 32; PAD the bytes
// that follow each row of them; and PACKED whether the codes and the activations'
// sums stay in bytes and shorts.
template <uint STAGE, uint PAD, bool PACKED>
kernel void units_small(device const uchar* w [[buffer(0)]],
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
                                    uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr uint STRIDE = STAGE + PAD, ROW_WORDS = STRIDE / 4, GROUPS = STAGE / 32;
    threadgroup uint as[UNIT_TILE * ROW_WORDS];
    threadgroup uint bs[UNIT_TILE * ROW_WORDS];
    threadgroup float b_codes[PACKED ? 1 : GROUPS * UNIT_TILE];
    // Of half a block: its block's scales, the codes of its groups' minimums, and
    // the sums of its activations.
    threadgroup float2 b_scales[UNIT_TILE];
    threadgroup float4 b_minimums[PACKED ? 1 : UNIT_TILE];
    threadgroup float4 a_sums[PACKED ? 1 : UNIT_TILE];
    // The same when PACKED: codes of a byte each, and sums of two.
    threadgroup uint b_packed[PACKED ? UNIT_TILE : 1];
    threadgroup uint b_packed_minimums[PACKED ? UNIT_TILE : 1];
    threadgroup short4 a_packed[PACKED ? UNIT_TILE : 1];
    uint n = dims.x, k = dims.y, m = count / n, blocks = k / 32;
    uint row0 = group.y * UNIT_TILE, col0 = group.x * UNIT_TILE;
    uint rows = min(UNIT_TILE, m - row0), cols = min(UNIT_TILE, n - col0);
    uint first_row = simd_group * UNIT_ROWS, stride = row_bytes(b, k);

    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(
        int(UNIT_ROWS), int(UNIT_TILE), 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
    using a_extents = extents<int, 32, int(UNIT_ROWS)>;
    using b_extents = extents<int, 32, int(UNIT_TILE)>;
    using a_tensor = tensor<threadgroup int8_t, a_extents, tensor_inline>;
    using b_tensor = tensor<threadgroup int8_t, b_extents, tensor_inline>;
    auto product = multiply.template get_destination_cooperative_tensor<a_tensor, b_tensor, int>();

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
    for (uint first = 0; first < blocks; first += GROUPS) {
        uint inside = first % HALF_GROUPS, half_at = first / HALF_GROUPS % 2;
        bool last = inside + GROUPS == HALF_GROUPS;
        for (uint e = t; e < rows * STAGE / 4; e += UNIT_THREADS) {
            uint r = e / (STAGE / 4), s = e % (STAGE / 4);
            as[r * ROW_WORDS + s] = ((device const uint*)(qs + (row0 + r) * k + first * 32))[s];
        }
        for (uint e = t; e < cols * 8; e += UNIT_THREADS) {
            uint col = e / 8, s = e % 8, to = col * ROW_WORDS + s;
            device const uchar* p = w + b.offset + (col0 + col) * stride + first / 8 * b.bytes;
            // A stage of one group reads the words it shares with its neighbour.
            uint word = ((device const uint*)(p + 16 + first % 8 / 2 * 32))[s];
            if (GROUPS == 1) {
                bs[to] = (word >> (first % 2 * 4)) & 0x0f0f0f0fu;
            } else {
                bs[to] = word & 0x0f0f0f0fu;
                bs[to + 8] = (word >> 4) & 0x0f0f0f0fu;
            }
        }
        for (uint col = t; col < cols; col += UNIT_THREADS) {
            device const uchar* p = w + b.offset + (col0 + col) * stride + first / 8 * b.bytes;
            if (PACKED) {
                if (inside == 0) b_packed[col] = packed_codes(p, half_at, 0);
            } else {
                float4 codes = group_codes(p, half_at, 0);
                for (uint c = 0; c < GROUPS; c++) b_codes[c * UNIT_TILE + col] = codes[inside + c];
            }
            if (last) {
                b_scales[col] = float2(block_half(p), block_half(p + 2));
                if (PACKED) b_packed_minimums[col] = packed_codes(p, half_at, 1);
                else b_minimums[col] = group_codes(p, half_at, 1);
            }
        }
        for (uint r = t; last && r < rows; r += UNIT_THREADS) {
            device const short* from = sums + (row0 + r) * blocks + first / HALF_GROUPS * HALF_GROUPS;
            if (PACKED) a_packed[r] = short4(from[0], from[1], from[2], from[3]);
            else a_sums[r] = float4(float(from[0]), float(from[1]), float(from[2]), float(from[3]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0; c < GROUPS && first_row < rows; c++) {
            a_tensor a((threadgroup int8_t*)(as + first_row * ROW_WORDS + c * 8), a_extents(), array<int, 2>{1, int(STRIDE)});
            b_tensor y((threadgroup int8_t*)(bs + c * 8), b_extents(), array<int, 2>{1, int(STRIDE)});
            multiply.run(a, y, product);
            EACH_SUM
            for (ushort i = 0; i < UNIT_SUMS; i++) {
                float code = PACKED ? float(b_packed[at_col[i]] >> ((inside + c) * 8) & 0xffu) : b_codes[c * UNIT_TILE + at_col[i]];
                whole[i] += code * float(product[i]);
            }
        }
        if (last && first_row < rows) {
            EACH_SUM
            for (ushort i = 0; i < UNIT_SUMS; i++) {
                float2 by = b_scales[at_col[i]];
                uint r = min(uint(at_row[i]), rows - 1);
                float low;
                if (PACKED) {
                    uint codes = b_packed_minimums[at_col[i]];
                    low = dot(float4(as_type<uchar4>(codes)), float4(a_packed[r]));
                } else {
                    low = dot(b_minimums[at_col[i]], a_sums[r]);
                }
                total[i] += half_contribution(by.x, by.y, scales[x_halves[i] + first / HALF_GROUPS], whole[i], low);
                whole[i] = 0.0f;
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

INSTANCE(units_64_packed, units_small<64, 16, true>)
INSTANCE(units_64_packed_unpadded, units_small<64, 0, true>)
INSTANCE(units_32, units_small<32, 16, false>)
INSTANCE(units_32_packed, units_small<32, 16, true>)
INSTANCE(units_32_packed_unpadded, units_small<32, 0, true>)
