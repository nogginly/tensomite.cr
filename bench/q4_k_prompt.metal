// Ways to multiply a prompt's rows by Q4_K weights on the M5's matrix units, timed
// by q4_k_prompt.cr beside the library's block_matmul_units_q4_k, whose work and
// arguments they share. Compiled after matrix_units.metal.

// The library's kernel with SIMDS SIMD groups of 16 rows to a threadgroup, not 4,
// so that each weight is unpacked once for more rows. With NEAR the threads read
// the activations' sums from their buffer, not from threadgroup memory. Without
// SCALED it leaves the scaling out.
template <uint SIMDS, bool NEAR, bool SCALED>
kernel void units_wide(device const uchar* w [[buffer(0)]],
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
    constexpr uint ROW_WORDS = UNIT_STRIDE / 4, GROUPS = UNIT_STAGE / 32;
    constexpr uint THREADS = 32 * SIMDS, TALL = UNIT_ROWS * SIMDS;
    threadgroup uint bs[UNIT_TILE * ROW_WORDS];
    threadgroup float b_codes[GROUPS * UNIT_TILE];
    // Of half a block: its block's scales, the codes of its groups' minimums, and
    // the sums of its activations.
    threadgroup float2 b_scales[UNIT_TILE];
    threadgroup float4 b_minimums[UNIT_TILE];
    threadgroup float4 a_sums[NEAR ? 1 : TALL];
    uint n = dims.x, k = dims.y, m = count / n, blocks = k / 32;
    uint row0 = group.y * TALL, col0 = group.x * UNIT_TILE;
    uint rows = min(TALL, m - row0), cols = min(UNIT_TILE, n - col0);
    uint first_row = simd_group * UNIT_ROWS, stride = row_bytes(b, k);

    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(
        int(UNIT_ROWS), int(UNIT_TILE), 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
    using a_extents = extents<int, 32, int(UNIT_ROWS)>;
    using b_extents = extents<int, 32, int(UNIT_TILE)>;
    using a_tensor = tensor<device int8_t, a_extents, tensor_inline>;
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
    device int8_t* mine = (device int8_t*)(qs + (row0 + first_row) * k);
    for (uint first = 0; first < blocks; first += GROUPS) {
        uint inside = first % HALF_GROUPS, half_at = first / HALF_GROUPS % 2;
        bool last = inside + GROUPS == HALF_GROUPS;
        for (uint e = t; e < cols * 8; e += THREADS) {
            uint col = e / 8, s = e % 8, to = col * ROW_WORDS + s;
            device const uchar* p = w + b.offset + (col0 + col) * stride + first / 8 * b.bytes;
            uint word = ((device const uint*)(p + 16 + first % 8 * 16))[s];
            bs[to] = word & 0x0f0f0f0fu;
            bs[to + 8] = (word >> 4) & 0x0f0f0f0fu;
        }
        for (uint col = t; col < cols; col += THREADS) {
            device const uchar* p = w + b.offset + (col0 + col) * stride + first / 8 * b.bytes;
            float4 codes = group_codes(p, half_at, 0);
            for (uint c = 0; c < GROUPS; c++) b_codes[c * UNIT_TILE + col] = codes[inside + c];
            if (last) {
                b_scales[col] = float2(block_half(p), block_half(p + 2));
                b_minimums[col] = group_codes(p, half_at, 1);
            }
        }
        for (uint r = t; !NEAR && last && r < rows; r += THREADS) {
            device const short* from = sums + (row0 + r) * blocks + first / HALF_GROUPS * HALF_GROUPS;
            a_sums[r] = float4(float(from[0]), float(from[1]), float(from[2]), float(from[3]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (first_row < rows) {
            for (uint c = 0; c < GROUPS; c++) {
                a_tensor a(mine + (first + c) * 32, a_extents(), array<int, 2>{1, int(k)});
                b_tensor y((threadgroup int8_t*)(bs + c * 8), b_extents(), array<int, 2>{1, int(UNIT_STRIDE)});
                multiply.run(a, y, product);
                EACH_SUM
                for (ushort i = 0; i < UNIT_SUMS; i++) whole[i] += (SCALED ? b_codes[c * UNIT_TILE + at_col[i]] : 1.0f) * float(product[i]);
            }
            if (SCALED && last) {
                EACH_SUM
                for (ushort i = 0; i < UNIT_SUMS; i++) {
                    float2 by = b_scales[at_col[i]];
                    float4 row_sums;
                    if (NEAR) {
                        device const short* from = sums + (x_halves[i] + first / HALF_GROUPS) * HALF_GROUPS;
                        row_sums = float4(float(from[0]), float(from[1]), float(from[2]), float(from[3]));
                    } else {
                        row_sums = a_sums[min(uint(at_row[i]), rows - 1)];
                    }
                    float low = dot(b_minimums[at_col[i]], row_sums);
                    total[i] += half_contribution(by.x, by.y, scales[x_halves[i] + first / HALF_GROUPS], whole[i], low);
                    whole[i] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    EACH_SUM
    for (ushort i = 0; i < UNIT_SUMS; i++) {
        if (at_row[i] < rows && at_col[i] < cols)
            dst[(row0 + at_row[i]) * n + col0 + at_col[i]] = with_bias(SCALED ? total[i] : whole[i], bias, col0 + at_col[i], dims.z);
    }
}

INSTANCE(wide_4_unscaled, units_wide<4, false, false>)
INSTANCE(wide_4_near, units_wide<4, true, true>)
INSTANCE(wide_2, units_wide<2, false, true>)
INSTANCE(wide_8, units_wide<8, false, true>)
INSTANCE(wide_8_near, units_wide<8, true, true>)
INSTANCE(wide_8_unscaled, units_wide<8, false, false>)
INSTANCE(wide_16, units_wide<16, false, true>)
INSTANCE(wide_16_near, units_wide<16, true, true>)
