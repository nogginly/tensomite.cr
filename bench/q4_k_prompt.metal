// Ways to multiply a prompt's rows by Q4_K weights on the M5's matrix units, timed
// by q4_k_prompt.cr beside the library's block_matmul_units_q4_k, whose work and
// arguments they share. Compiled after matrix_units.metal.

// The descriptor of a product x · yᵀ of ROWS rows and UNIT_TILE columns, DEPTH deep.
#define UNITS_SHAPE(ROWS, DEPTH)                                                         \
    mpp::tensor_ops::matmul2d_descriptor(int(ROWS), int(UNIT_TILE), int(DEPTH), false, true, false, \
                                         mpp::tensor_ops::matmul2d_descriptor::mode::multiply)

// The library's kernel with parts taken out, and with its activations read in
// place or its tiles taller.
//
// WORK is what it does:
//
// 0. The whole product.
// 1. All but the scaling: it adds the groups' sums as they are.
// 2. Only the units' products and those adds, on weights staged once.
// 3. Only the staging.
//
// With DIRECT the units read the activations from the buffer, not from threadgroup
// memory. Each of the 4 SIMD groups takes ROWS rows, 16 or 32.
template <uint WORK, bool DIRECT, uint ROWS>
kernel void units_bytes(device const uchar* w [[buffer(0)]],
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
    constexpr bool SCALED = WORK == 0, MULTIPLIED = WORK != 3;
    constexpr uint ROW_WORDS = UNIT_STRIDE / 4, GROUPS = UNIT_STAGE / 32, TALL = 4 * ROWS, HELD = ROWS * UNIT_TILE / 32;
    threadgroup uint as[DIRECT ? 1 : TALL * ROW_WORDS];
    threadgroup uint bs[UNIT_TILE * ROW_WORDS];
    threadgroup float b_codes[SCALED ? GROUPS * UNIT_TILE : 1];
    threadgroup float2 b_scales[SCALED ? UNIT_TILE : 1];
    threadgroup float4 b_minimums[SCALED ? UNIT_TILE : 1];
    threadgroup float4 a_sums[SCALED ? TALL : 1];
    uint n = dims.x, k = dims.y, m = count / n, blocks = k / 32;
    uint row0 = group.y * TALL, col0 = group.x * UNIT_TILE;
    uint rows = min(TALL, m - row0), cols = min(UNIT_TILE, n - col0);
    uint first_row = simd_group * ROWS, stride = row_bytes(b, k);

    constexpr auto shape = UNITS_SHAPE(ROWS, 32);
    mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
    using a_extents = extents<int, 32, int(ROWS)>;
    using b_extents = extents<int, 32, int(UNIT_TILE)>;
    using a_tensor = tensor<threadgroup int8_t, a_extents, tensor_inline>;
    using a_direct = tensor<device int8_t, a_extents, tensor_inline>;
    using b_tensor = tensor<threadgroup int8_t, b_extents, tensor_inline>;
    auto product = multiply.template get_destination_cooperative_tensor<a_tensor, b_tensor, int>();

    float total[HELD], whole[HELD];
    ushort at_row[HELD], at_col[HELD];
    uint x_halves[HELD];
    EACH_SUM
    for (ushort i = 0; i < HELD; i++) {
        total[i] = 0.0f;
        whole[i] = 0.0f;
        auto place = product.get_multidimensional_index(i);
        at_col[i] = place[0];
        at_row[i] = first_row + place[1];
        x_halves[i] = (row0 + min(uint(at_row[i]), rows - 1)) * (blocks / HALF_GROUPS);
    }
    for (uint first = 0; first < blocks; first += GROUPS) {
        uint inside = first % HALF_GROUPS, half_at = first / HALF_GROUPS % 2;
        bool last = inside + GROUPS == HALF_GROUPS, staged = WORK != 2 || first == 0;
        for (uint e = t; !DIRECT && staged && e < rows * UNIT_STAGE / 4; e += UNIT_THREADS) {
            uint r = e / (UNIT_STAGE / 4), s = e % (UNIT_STAGE / 4);
            as[r * ROW_WORDS + s] = ((device const uint*)(qs + (row0 + r) * k + first * 32))[s];
        }
        for (uint e = t; staged && e < cols * 8; e += UNIT_THREADS) {
            uint col = e / 8, s = e % 8, to = col * ROW_WORDS + s;
            device const uchar* p = w + b.offset + (col0 + col) * stride + first / 8 * b.bytes;
            uint word = ((device const uint*)(p + 16 + first % 8 * 16))[s];
            bs[to] = word & 0x0f0f0f0fu;
            bs[to + 8] = (word >> 4) & 0x0f0f0f0fu;
        }
        for (uint col = t; SCALED && col < cols; col += UNIT_THREADS) {
            device const uchar* p = w + b.offset + (col0 + col) * stride + first / 8 * b.bytes;
            float4 codes = group_codes(p, half_at, 0);
            for (uint c = 0; c < GROUPS; c++) b_codes[c * UNIT_TILE + col] = codes[inside + c];
            if (last) {
                b_scales[col] = float2(block_half(p), block_half(p + 2));
                b_minimums[col] = group_codes(p, half_at, 1);
            }
        }
        for (uint r = t; SCALED && last && r < rows; r += UNIT_THREADS) {
            device const short* from = sums + (row0 + r) * blocks + first / HALF_GROUPS * HALF_GROUPS;
            a_sums[r] = float4(float(from[0]), float(from[1]), float(from[2]), float(from[3]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (MULTIPLIED && first_row < rows) {
            for (uint c = 0; c < GROUPS; c++) {
                b_tensor y((threadgroup int8_t*)(bs + c * 8), b_extents(), array<int, 2>{1, int(UNIT_STRIDE)});
                if (DIRECT) {
                    a_direct a((device int8_t*)(qs + (row0 + first_row) * k + (first + c) * 32), a_extents(), array<int, 2>{1, int(k)});
                    multiply.run(a, y, product);
                } else {
                    a_tensor a((threadgroup int8_t*)(as + first_row * ROW_WORDS + c * 8), a_extents(), array<int, 2>{1, int(UNIT_STRIDE)});
                    multiply.run(a, y, product);
                }
                EACH_SUM
                for (ushort i = 0; i < HELD; i++) {
                    float code = SCALED ? b_codes[c * UNIT_TILE + at_col[i]] : 1.0f;
                    whole[i] += code * float(product[i]);
                }
            }
            if (SCALED && last) {
                EACH_SUM
                for (ushort i = 0; i < HELD; i++) {
                    float2 by = b_scales[at_col[i]];
                    float low = dot(b_minimums[at_col[i]], a_sums[min(uint(at_row[i]), rows - 1)]);
                    total[i] += half_contribution(by.x, by.y, scales[x_halves[i] + first / HALF_GROUPS], whole[i], low);
                    whole[i] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    EACH_SUM
    for (ushort i = 0; i < HELD; i++) {
        // Without the units' work, something staged must still be read, or the
        // compiler may drop the staging.
        float value = SCALED ? total[i] : MULTIPLIED ? whole[i] : float(bs[at_col[i] * ROW_WORDS] + as[0]);
        if (at_row[i] < rows && at_col[i] < cols)
            dst[(row0 + at_row[i]) * n + col0 + at_col[i]] = with_bias(value, bias, col0 + at_col[i], dims.z);
    }
}

// The units apply the codes too: each weight is staged as its value times its
// group's code, at most 15 · 63 = 945, which a half holds exactly. Products with
// bytes add up in floats, and stay below 2^24 over half a block, so they are exact
// in any order, and one product takes a whole stage of STAGE values, 64 or 128.
// Without SCALED it leaves out the scaling of halves, to show what that costs.
template <uint STAGE, bool DIRECT, uint ROWS, bool SCALED>
kernel void units_halves(device const uchar* w [[buffer(0)]],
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
    constexpr uint STRIDE = STAGE + 16, GROUPS = STAGE / 32, TALL = 4 * ROWS, HELD = ROWS * UNIT_TILE / 32;
    threadgroup uint as[DIRECT ? 1 : TALL * STRIDE / 4];
    threadgroup half4 bs[UNIT_TILE * STRIDE / 4];
    threadgroup float2 b_scales[UNIT_TILE];
    threadgroup float4 b_minimums[UNIT_TILE];
    threadgroup float4 a_sums[TALL];
    uint n = dims.x, k = dims.y, m = count / n, blocks = k / 32;
    uint row0 = group.y * TALL, col0 = group.x * UNIT_TILE;
    uint rows = min(TALL, m - row0), cols = min(UNIT_TILE, n - col0);
    uint first_row = simd_group * ROWS, stride = row_bytes(b, k);

    constexpr auto shape = UNITS_SHAPE(ROWS, STAGE);
    mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
    using a_extents = extents<int, int(STAGE), int(ROWS)>;
    using b_extents = extents<int, int(STAGE), int(UNIT_TILE)>;
    using a_tensor = tensor<threadgroup int8_t, a_extents, tensor_inline>;
    using a_direct = tensor<device int8_t, a_extents, tensor_inline>;
    using b_tensor = tensor<threadgroup half, b_extents, tensor_inline>;
    auto product = multiply.template get_destination_cooperative_tensor<a_tensor, b_tensor, float>();

    float total[HELD], whole[HELD];
    ushort at_row[HELD], at_col[HELD];
    uint x_halves[HELD];
    EACH_SUM
    for (ushort i = 0; i < HELD; i++) {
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
        for (uint e = t; !DIRECT && e < rows * STAGE / 4; e += UNIT_THREADS) {
            uint r = e / (STAGE / 4), s = e % (STAGE / 4);
            as[r * (STRIDE / 4) + s] = ((device const uint*)(qs + (row0 + r) * k + first * 32))[s];
        }
        // Each thread takes half of a pair of groups of a column: four words, each
        // with four values of both.
        for (uint e = t; e < cols * GROUPS; e += UNIT_THREADS) {
            uint col = e / GROUPS, pair = e % GROUPS / 2, from = e % 2 * 4;
            device const uchar* p = w + b.offset + (col0 + col) * stride + first / 8 * b.bytes;
            device const uint* words = (device const uint*)(p + 16 + (first % 8 + pair * 2) * 16);
            uint codes = packed_codes(p, half_at, 0) >> ((inside + pair * 2) * 8);
            half even = half(codes & 0xffu), odd = half(codes >> 8 & 0xffu);
            uint to = col * (STRIDE / 4) + pair * 16 + from;
            for (uint s = 0; s < 4; s++) {
                uint word = words[from + s];
                bs[to + s] = half4(as_type<uchar4>(word & 0x0f0f0f0fu)) * even;
                bs[to + 8 + s] = half4(as_type<uchar4>((word >> 4) & 0x0f0f0f0fu)) * odd;
            }
        }
        for (uint col = t; SCALED && last && col < cols; col += UNIT_THREADS) {
            device const uchar* p = w + b.offset + (col0 + col) * stride + first / 8 * b.bytes;
            b_scales[col] = float2(block_half(p), block_half(p + 2));
            b_minimums[col] = group_codes(p, half_at, 1);
        }
        for (uint r = t; SCALED && last && r < rows; r += UNIT_THREADS) {
            device const short* from = sums + (row0 + r) * blocks + first / HALF_GROUPS * HALF_GROUPS;
            a_sums[r] = float4(float(from[0]), float(from[1]), float(from[2]), float(from[3]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (first_row < rows) {
            b_tensor y((threadgroup half*)bs, b_extents(), array<int, 2>{1, int(STRIDE)});
            if (DIRECT) {
                a_direct a((device int8_t*)(qs + (row0 + first_row) * k + first * 32), a_extents(), array<int, 2>{1, int(k)});
                multiply.run(a, y, product);
            } else {
                a_tensor a((threadgroup int8_t*)(as + first_row * (STRIDE / 4)), a_extents(), array<int, 2>{1, int(STRIDE)});
                multiply.run(a, y, product);
            }
            EACH_SUM
            for (ushort i = 0; i < HELD; i++) whole[i] += product[i];
            if (SCALED && last) {
                EACH_SUM
                for (ushort i = 0; i < HELD; i++) {
                    float2 by = b_scales[at_col[i]];
                    float low = dot(b_minimums[at_col[i]], a_sums[min(uint(at_row[i]), rows - 1)]);
                    total[i] += half_contribution(by.x, by.y, scales[x_halves[i] + first / HALF_GROUPS], whole[i], low);
                    whole[i] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    EACH_SUM
    for (ushort i = 0; i < HELD; i++) {
        if (at_row[i] < rows && at_col[i] < cols)
            dst[(row0 + at_row[i]) * n + col0 + at_col[i]] = with_bias(SCALED ? total[i] : whole[i], bias, col0 + at_col[i], dims.z);
    }
}

#if PROBE_HALVES
INSTANCE(halves_64, units_halves<64, false, 16, true>)
INSTANCE(halves_64_direct, units_halves<64, true, 16, true>)
INSTANCE(halves_64_direct_tall, units_halves<64, true, 32, true>)
INSTANCE(halves_128_direct, units_halves<128, true, 16, true>)
INSTANCE(halves_64_unscaled, units_halves<64, false, 16, false>)
#else
INSTANCE(bytes_staged, units_bytes<0, false, 16>)
INSTANCE(bytes_unscaled, units_bytes<1, false, 16>)
INSTANCE(bytes_units, units_bytes<2, false, 16>)
INSTANCE(bytes_staging, units_bytes<3, false, 16>)
INSTANCE(bytes_direct, units_bytes<0, true, 16>)
INSTANCE(bytes_tall, units_bytes<0, false, 32>)
INSTANCE(bytes_direct_tall, units_bytes<0, true, 32>)
#endif
