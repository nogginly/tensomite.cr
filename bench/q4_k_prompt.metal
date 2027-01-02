// Ways to multiply a prompt's rows by Q4_K weights on the M5's matrix units, timed
// by q4_k_prompt.cr beside the library's block_matmul_units_q4_k, whose work and
// arguments they share. Compiled after matrix_units.metal.

// The library's kernel with SIMDS SIMD groups of 16 rows to a threadgroup, whose
// threads read the activations' sums from their buffer. It varies how half a block
// is scaled. LOW is how an output gets Σ t·Σy, of its minimums' codes t:
//
// 0. By a dot product of its own.
// 1. Not at all, to show what that costs.
// 2. From the units: each Σy is stored as two bytes, 128 · high + low, and the units
//    multiply these by halves holding t and 128 · t. Sums are whole and below 2^24.
//    The units take depths in multiples of 16, so 8 zeros follow. Needs UNIT_LOWS.
//
// With FLAT the half blocks' scales and minimums are held in arrays of single floats.
// With PAIRED it counts on the places that matmul2d gave each thread's sums on the
// M5 Pro: sums i and i + 4, for i without the bit 4, are of one column, and the
// thread has just two rows, one for each of such a pair. So it reads what belongs to
// a column 16 times, not 32, and what belongs to a row twice.
template <uint SIMDS, uint LOW, bool FLAT, bool PAIRED>
kernel void units_scaled(device const uchar* w [[buffer(0)]],
                                    device const float* scales [[buffer(1)]],
                                    device const short* sums [[buffer(2)]],
                                    device const char* qs [[buffer(3)]],
                                    device float* dst [[buffer(4)]],
                                    device const char* parts [[buffer(5)]],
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
    // Of half a block: its block's scales, and the codes of its groups' minimums.
    threadgroup float2 b_scales[FLAT ? 1 : UNIT_TILE];
    threadgroup float4 b_minimums[FLAT || LOW != 0 ? 1 : UNIT_TILE];
    threadgroup float b_flat[FLAT ? 6 * UNIT_TILE : 1];
    threadgroup half4 b_parts[LOW == 2 ? 4 * UNIT_TILE : 1];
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
#ifdef UNIT_LOWS
    constexpr auto low_shape = mpp::tensor_ops::matmul2d_descriptor(
        int(UNIT_ROWS), int(UNIT_TILE), 16, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<low_shape, execution_simdgroup> multiply_low;
    using low_a_extents = extents<int, 16, int(UNIT_ROWS)>;
    using low_b_extents = extents<int, 16, int(UNIT_TILE)>;
    using low_a_tensor = tensor<device int8_t, low_a_extents, tensor_inline>;
    using low_b_tensor = tensor<threadgroup half, low_b_extents, tensor_inline>;
    auto lows = multiply_low.template get_destination_cooperative_tensor<low_a_tensor, low_b_tensor, float>();
#else
    float lows[UNIT_SUMS];
#endif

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
                float2 by = float2(block_half(p), block_half(p + 2));
                float4 minimums = group_codes(p, half_at, 1);
                if (FLAT) {
                    b_flat[col] = by.x;
                    b_flat[UNIT_TILE + col] = by.y;
                    for (uint g = 0; LOW == 0 && g < 4; g++) b_flat[(2 + g) * UNIT_TILE + col] = minimums[g];
                } else {
                    b_scales[col] = by;
                    if (LOW == 0) b_minimums[col] = minimums;
                }
                if (LOW == 2) {
                    half4 t4 = half4(minimums);
                    b_parts[4 * col] = half4(t4.x, t4.x * 128.0h, t4.y, t4.y * 128.0h);
                    b_parts[4 * col + 1] = half4(t4.z, t4.z * 128.0h, t4.w, t4.w * 128.0h);
                    b_parts[4 * col + 2] = half4(0.0h, 0.0h, 0.0h, 0.0h);
                    b_parts[4 * col + 3] = half4(0.0h, 0.0h, 0.0h, 0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (first_row < rows) {
            for (uint c = 0; c < GROUPS; c++) {
                a_tensor a(mine + (first + c) * 32, a_extents(), array<int, 2>{1, int(k)});
                b_tensor y((threadgroup int8_t*)(bs + c * 8), b_extents(), array<int, 2>{1, int(UNIT_STRIDE)});
                multiply.run(a, y, product);
                if (PAIRED) {
                    EACH_SUM
                    for (ushort j = 0; j < UNIT_SUMS / 2; j++) {
                        ushort i = (j & 12) * 2 + (j & 3);
                        float code = b_codes[c * UNIT_TILE + at_col[i]];
                        whole[i] += code * float(product[i]);
                        whole[i + 4] += code * float(product[i + 4]);
                    }
                } else {
                    EACH_SUM
                    for (ushort i = 0; i < UNIT_SUMS; i++) whole[i] += b_codes[c * UNIT_TILE + at_col[i]] * float(product[i]);
                }
            }
            if (last) {
#ifdef UNIT_LOWS
                if (LOW == 2) {
                    low_a_tensor a((device int8_t*)(parts + ((row0 + first_row) * blocks + first / HALF_GROUPS * HALF_GROUPS) * 2),
                                   low_a_extents(), array<int, 2>{1, int(blocks * 2)});
                    low_b_tensor y((threadgroup half*)b_parts, low_b_extents(), array<int, 2>{1, 16});
                    multiply_low.run(a, y, lows);
                }
#endif
                uint near = x_halves[0] + first / HALF_GROUPS, far = x_halves[4] + first / HALF_GROUPS;
                float near_scale = scales[near], far_scale = scales[far];
                device const short* from = sums + near * HALF_GROUPS;
                float4 near_sums = float4(float(from[0]), float(from[1]), float(from[2]), float(from[3]));
                from = sums + far * HALF_GROUPS;
                float4 far_sums = float4(float(from[0]), float(from[1]), float(from[2]), float(from[3]));
                EACH_SUM
                for (ushort j = 0; j < (PAIRED ? UNIT_SUMS / 2 : UNIT_SUMS); j++) {
                    ushort i = PAIRED ? (j & 12) * 2 + (j & 3) : j;
                    uint col = at_col[i];
                    float2 by = FLAT ? float2(b_flat[col], b_flat[UNIT_TILE + col]) : b_scales[col];
                    float4 minimums = float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (LOW == 0 && FLAT)
                        minimums = float4(b_flat[2 * UNIT_TILE + col], b_flat[3 * UNIT_TILE + col], b_flat[4 * UNIT_TILE + col], b_flat[5 * UNIT_TILE + col]);
                    else if (LOW == 0)
                        minimums = b_minimums[col];
                    if (PAIRED) {
                        float low = LOW == 0 ? dot(minimums, near_sums) : LOW == 1 ? 0.0f : float(lows[i]);
                        total[i] += half_contribution(by.x, by.y, near_scale, whole[i], low);
                        low = LOW == 0 ? dot(minimums, far_sums) : LOW == 1 ? 0.0f : float(lows[i + 4]);
                        total[i + 4] += half_contribution(by.x, by.y, far_scale, whole[i + 4], low);
                        whole[i + 4] = 0.0f;
                    } else {
                        device const short* own = sums + (x_halves[i] + first / HALF_GROUPS) * HALF_GROUPS;
                        float4 row_sums = float4(float(own[0]), float(own[1]), float(own[2]), float(own[3]));
                        float low = LOW == 0 ? dot(minimums, row_sums) : LOW == 1 ? 0.0f : float(lows[i]);
                        total[i] += half_contribution(by.x, by.y, scales[x_halves[i] + first / HALF_GROUPS], whole[i], low);
                    }
                    whole[i] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    EACH_SUM
    for (ushort i = 0; i < UNIT_SUMS; i++) {
        if (at_row[i] < rows && at_col[i] < cols)
            dst[(row0 + at_row[i]) * n + col0 + at_col[i]] = total[i];
    }
}

INSTANCE(halves_plain, units_scaled<8, 0, false, false>)
INSTANCE(halves_paired, units_scaled<8, 0, false, true>)
INSTANCE(halves_paired_64, units_scaled<4, 0, false, true>)
INSTANCE(halves_paired_flat, units_scaled<8, 0, true, true>)
INSTANCE(halves_paired_none, units_scaled<8, 1, false, true>)
#ifdef UNIT_LOWS
INSTANCE(halves_paired_units, units_scaled<8, 2, false, true>)
INSTANCE(halves_paired_units_flat, units_scaled<8, 2, true, true>)
INSTANCE(halves_units, units_scaled<8, 2, false, false>)
#endif
