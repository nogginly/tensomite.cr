// Ways to multiply a prompt's rows by Q4_K weights on the M5's matrix units, timed
// by q4_k_prompt.cr beside the library's block_matmul_units_q4_k, whose work and
// arguments they share. Compiled after matrix_units.metal.

// The library's kernel with 8 SIMD groups of 16 rows to a threadgroup, not 4, whose
// threads read the activations' sums from their buffer. It varies how the units'
// sums are scaled. CODES is how a group's sums take its scale's code:
//
// 0. Each from threadgroup memory, as it is used.
// 1. Not at all, to show what that costs.
// 2. As whole numbers, by a multiply-add of 24 bits.
// 3. Both of a stage's codes at once, held in registers over its two groups.
//
// Without HALVES it leaves out the scaling of half a block. With PAIRED it counts on
// the places that matmul2d gave each thread's sums on the M5 Pro: sums i and i + 4,
// for i without the bit 4, are of one column, and the thread has just two rows, one
// for each of such a pair. So it reads what belongs to a column 16 times, not 32,
// and what belongs to a row twice.
template <uint CODES, bool HALVES, bool PAIRED>
kernel void units_scaled(device const uchar* w [[buffer(0)]],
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
    constexpr uint SIMDS = 8, THREADS = 32 * SIMDS, TALL = UNIT_ROWS * SIMDS;
    threadgroup uint bs[UNIT_TILE * ROW_WORDS];
    threadgroup float2 b_codes[UNIT_TILE];
    threadgroup int b_whole_codes[CODES == 2 ? GROUPS * UNIT_TILE : 1];
    // Of half a block: its block's scales, and the codes of its groups' minimums.
    threadgroup float2 b_scales[UNIT_TILE];
    threadgroup float4 b_minimums[UNIT_TILE];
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
    int counted[CODES == 2 ? UNIT_SUMS : 1];
    ushort at_row[UNIT_SUMS], at_col[UNIT_SUMS];
    uint x_halves[UNIT_SUMS];
    EACH_SUM
    for (ushort i = 0; i < UNIT_SUMS; i++) {
        total[i] = 0.0f;
        whole[i] = 0.0f;
        if (CODES == 2) counted[i] = 0;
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
            b_codes[col] = float2(codes[inside], codes[inside + 1]);
            for (uint c = 0; CODES == 2 && c < GROUPS; c++) b_whole_codes[c * UNIT_TILE + col] = int(codes[inside + c]);
            if (last) {
                b_scales[col] = float2(block_half(p), block_half(p + 2));
                b_minimums[col] = group_codes(p, half_at, 1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (first_row < rows) {
            float2 held[CODES == 3 ? UNIT_SUMS : 1];
            if (CODES == 3) {
                EACH_SUM
                for (ushort i = 0; i < (PAIRED ? UNIT_SUMS / 2 : UNIT_SUMS); i++)
                    held[i] = b_codes[at_col[PAIRED ? (i & 12) * 2 + (i & 3) : i]];
            }
            for (uint c = 0; c < GROUPS; c++) {
                a_tensor a(mine + (first + c) * 32, a_extents(), array<int, 2>{1, int(k)});
                b_tensor y((threadgroup int8_t*)(bs + c * 8), b_extents(), array<int, 2>{1, int(UNIT_STRIDE)});
                multiply.run(a, y, product);
                if (PAIRED) {
                    EACH_SUM
                    for (ushort j = 0; j < UNIT_SUMS / 2; j++) {
                        ushort i = (j & 12) * 2 + (j & 3);
                        float code = CODES == 3 ? held[j][c] : CODES == 1 ? 1.0f : b_codes[at_col[i]][c];
                        whole[i] += code * float(product[i]);
                        whole[i + 4] += code * float(product[i + 4]);
                    }
                } else {
                    EACH_SUM
                    for (ushort i = 0; i < UNIT_SUMS; i++) {
                        if (CODES == 2) {
                            counted[i] = mad24(b_whole_codes[c * UNIT_TILE + at_col[i]], int(product[i]), counted[i]);
                        } else {
                            float code = CODES == 3 ? held[i][c] : CODES == 1 ? 1.0f : b_codes[at_col[i]][c];
                            whole[i] += code * float(product[i]);
                        }
                    }
                }
            }
            if (HALVES && last) {
                if (CODES == 2) {
                    EACH_SUM
                    for (ushort i = 0; i < UNIT_SUMS; i++) {
                        whole[i] = float(counted[i]);
                        counted[i] = 0;
                    }
                }
                if (PAIRED) {
                    uint near = x_halves[0] + first / HALF_GROUPS, far = x_halves[4] + first / HALF_GROUPS;
                    float near_scale = scales[near], far_scale = scales[far];
                    device const short* from = sums + near * HALF_GROUPS;
                    float4 near_sums = float4(float(from[0]), float(from[1]), float(from[2]), float(from[3]));
                    from = sums + far * HALF_GROUPS;
                    float4 far_sums = float4(float(from[0]), float(from[1]), float(from[2]), float(from[3]));
                    EACH_SUM
                    for (ushort j = 0; j < UNIT_SUMS / 2; j++) {
                        ushort i = (j & 12) * 2 + (j & 3);
                        float2 by = b_scales[at_col[i]];
                        float4 minimums = b_minimums[at_col[i]];
                        total[i] += half_contribution(by.x, by.y, near_scale, whole[i], dot(minimums, near_sums));
                        total[i + 4] += half_contribution(by.x, by.y, far_scale, whole[i + 4], dot(minimums, far_sums));
                        whole[i] = 0.0f;
                        whole[i + 4] = 0.0f;
                    }
                } else {
                    EACH_SUM
                    for (ushort i = 0; i < UNIT_SUMS; i++) {
                        float2 by = b_scales[at_col[i]];
                        device const short* from = sums + (x_halves[i] + first / HALF_GROUPS) * HALF_GROUPS;
                        float4 row_sums = float4(float(from[0]), float(from[1]), float(from[2]), float(from[3]));
                        float low = dot(b_minimums[at_col[i]], row_sums);
                        total[i] += half_contribution(by.x, by.y, scales[x_halves[i] + first / HALF_GROUPS], whole[i], low);
                        whole[i] = 0.0f;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    EACH_SUM
    for (ushort i = 0; i < UNIT_SUMS; i++) {
        if (at_row[i] < rows && at_col[i] < cols)
            dst[(row0 + at_row[i]) * n + col0 + at_col[i]] = with_bias(HALVES ? total[i] : whole[i], bias, col0 + at_col[i], dims.z);
    }
}

INSTANCE(scaled_plain, units_scaled<0, true, false>)
INSTANCE(scaled_no_codes, units_scaled<1, true, false>)
INSTANCE(scaled_no_halves, units_scaled<0, false, false>)
INSTANCE(scaled_nothing, units_scaled<1, false, false>)
INSTANCE(scaled_whole, units_scaled<2, true, false>)
INSTANCE(scaled_held, units_scaled<3, true, false>)
INSTANCE(scaled_paired, units_scaled<0, true, true>)
INSTANCE(scaled_paired_held, units_scaled<3, true, true>)
