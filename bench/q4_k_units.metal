// Ways to multiply a prompt's rows by Q4_K weights on the M5's matrix units, with
// one activation scale to 128 values, timed by q4_k_metal.cr beside the library's
// kernel, whose work and arguments they share. Compiled after matrix_units.metal.

// STAGE values of k are staged at a time, 64 or 128; a half block's sums are
// carried over its stages. CODES says how a group's sums take its scale's code:
//
// 0. Each thread multiplies them, reading the code from a flat array.
// 1. The same, with the loop over a stage's groups unrolled.
// 2. The weights take it as they are staged, so that the units do the work and a
//    stage is one product, not one to a group. A code of 6 bits times 4 bits does
//    not fit a byte, but each half of the code does: 7 · 15 = 105. So there are
//    two products, by the low 3 bits and the high, the second counting 8 times.
template <uint STAGE, uint CODES>
kernel void units_whole(device const uchar* w [[buffer(0)]],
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
    constexpr bool SPLIT = CODES == 2;
    constexpr uint STRIDE = STAGE + 16, ROW_WORDS = STRIDE / 4, GROUPS = STAGE / 32, DEPTH = SPLIT ? STAGE : 32;
    threadgroup uint as[UNIT_TILE * ROW_WORDS];
    threadgroup uint bs[(SPLIT ? 2 : 1) * UNIT_TILE * ROW_WORDS];
    threadgroup float b_codes[SPLIT ? 1 : GROUPS * UNIT_TILE];
    // Of a half block: its block's scales, the codes of its groups' minimums, and
    // the sums of its activations.
    threadgroup float2 b_scales[UNIT_TILE];
    threadgroup float4 b_minimums[UNIT_TILE];
    threadgroup float4 a_sums[UNIT_TILE];
    uint n = dims.x, k = dims.y, m = count / n, blocks = k / 32;
    uint row0 = group.y * UNIT_TILE, col0 = group.x * UNIT_TILE;
    uint rows = min(UNIT_TILE, m - row0), cols = min(UNIT_TILE, n - col0);
    uint first_row = simd_group * UNIT_ROWS, stride = row_bytes(b, k);

    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(
        int(UNIT_ROWS), int(UNIT_TILE), int(DEPTH), false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
    using a_extents = extents<int, int(DEPTH), int(UNIT_ROWS)>;
    using b_extents = extents<int, int(DEPTH), int(UNIT_TILE)>;
    using a_tensor = tensor<threadgroup int8_t, a_extents, tensor_inline>;
    using b_tensor = tensor<threadgroup int8_t, b_extents, tensor_inline>;
    auto product = multiply.template get_destination_cooperative_tensor<a_tensor, b_tensor, int>();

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
        uint half_at = first / HALF_GROUPS % 2, inside = first % HALF_GROUPS;
        bool last = inside + GROUPS == HALF_GROUPS;
        for (uint e = t; e < rows * STAGE / 4; e += UNIT_THREADS) {
            uint r = e / (STAGE / 4), s = e % (STAGE / 4);
            as[r * ROW_WORDS + s] = ((device const uint*)(qs + (row0 + r) * k + first * 32))[s];
        }
        // Each word of weights holds four values of two groups.
        for (uint e = t; e < cols * STAGE / 8; e += UNIT_THREADS) {
            uint col = e / (STAGE / 8), word_at = e % (STAGE / 8), pair = word_at / 8, s = word_at % 8;
            device const uchar* p = w + b.offset + (col0 + col) * stride + first / 8 * b.bytes;
            uint word = ((device const uint*)(p + 16 + (first % 8 + pair * 2) * 16))[s];
            uint low = word & 0x0f0f0f0fu, high = (word >> 4) & 0x0f0f0f0fu;
            uint to = col * ROW_WORDS + pair * 16 + s;
            if (SPLIT) {
                device const uint* head = (device const uint*)p;
                uint codes = half_at == 0 ? head[1] & 0x3f3f3f3fu : (head[3] & 0x0f0f0f0fu) | ((head[1] >> 2) & 0x30303030u);
                codes >>= (inside + pair * 2) * 8;
                uint next = UNIT_TILE * ROW_WORDS;
                bs[to] = low * (codes & 7u);
                bs[to + 8] = high * (codes >> 8 & 7u);
                bs[next + to] = low * (codes >> 3 & 7u);
                bs[next + to + 8] = high * (codes >> 11 & 7u);
            } else {
                bs[to] = low;
                bs[to + 8] = high;
            }
        }
        for (uint col = t; col < cols; col += UNIT_THREADS) {
            device const uchar* p = w + b.offset + (col0 + col) * stride + first / 8 * b.bytes;
            if (!SPLIT) {
                float4 codes = group_codes(p, half_at, 0);
                for (uint c = 0; c < GROUPS; c++) b_codes[c * UNIT_TILE + col] = codes[inside + c];
            }
            if (last) {
                b_scales[col] = float2(block_half(p), block_half(p + 2));
                b_minimums[col] = group_codes(p, half_at, 1);
            }
        }
        for (uint r = t; last && r < rows; r += UNIT_THREADS) {
            device const short* from = (device const short*)sums + (row0 + r) * blocks + first / HALF_GROUPS * HALF_GROUPS;
            a_sums[r] = float4(float(from[0]), float(from[1]), float(from[2]), float(from[3]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (first_row < rows) {
            threadgroup int8_t* mine = (threadgroup int8_t*)(as + first_row * ROW_WORDS);
            threadgroup int8_t* theirs = (threadgroup int8_t*)bs;
            if (SPLIT) {
                a_tensor a(mine, a_extents(), array<int, 2>{1, int(STRIDE)});
                b_tensor y(theirs, b_extents(), array<int, 2>{1, int(STRIDE)});
                multiply.run(a, y, product);
                EACH_SUM
                for (ushort i = 0; i < UNIT_SUMS; i++) whole[i] += float(product[i]);
                b_tensor z(theirs + UNIT_TILE * STRIDE, b_extents(), array<int, 2>{1, int(STRIDE)});
                multiply.run(a, z, product);
                EACH_SUM
                for (ushort i = 0; i < UNIT_SUMS; i++) whole[i] += 8.0f * float(product[i]);
            } else if (CODES == 1) {
                EACH_SUM
                for (uint c = 0; c < GROUPS; c++) {
                    a_tensor a(mine + c * 32, a_extents(), array<int, 2>{1, int(STRIDE)});
                    b_tensor y(theirs + c * 32, b_extents(), array<int, 2>{1, int(STRIDE)});
                    multiply.run(a, y, product);
                    EACH_SUM
                    for (ushort i = 0; i < UNIT_SUMS; i++) whole[i] += b_codes[c * UNIT_TILE + at_col[i]] * float(product[i]);
                }
            } else {
                for (uint c = 0; c < GROUPS; c++) {
                    a_tensor a(mine + c * 32, a_extents(), array<int, 2>{1, int(STRIDE)});
                    b_tensor y(theirs + c * 32, b_extents(), array<int, 2>{1, int(STRIDE)});
                    multiply.run(a, y, product);
                    EACH_SUM
                    for (ushort i = 0; i < UNIT_SUMS; i++) whole[i] += b_codes[c * UNIT_TILE + at_col[i]] * float(product[i]);
                }
            }
            if (last) {
                EACH_SUM
                for (ushort i = 0; i < UNIT_SUMS; i++) {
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
    for (ushort i = 0; i < UNIT_SUMS; i++) {
        if (at_row[i] < rows && at_col[i] < cols)
            dst[(row0 + at_row[i]) * n + col0 + at_col[i]] = with_bias(total[i], bias, col0 + at_col[i], dims.z);
    }
}

INSTANCE(units_flat_128, units_whole<128, 0>)
INSTANCE(units_flat_64, units_whole<64, 0>)
INSTANCE(units_flat_64_unrolled, units_whole<64, 1>)
INSTANCE(units_split_64, units_whole<64, 2>)
INSTANCE(units_split_128, units_whole<128, 2>)
