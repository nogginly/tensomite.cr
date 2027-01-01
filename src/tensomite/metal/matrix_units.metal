// Kernels for the M5's GPU matrix units, which matmul2d reaches in Metal 4.
// Compiled apart from kernels.metal, after the headers it needs and the prelude,
// and only for GPUs that have the units.

// Outputs on each side of a threadgroup's tile.
#define UNIT_TILE 64u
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
// of Blocks. It walks k by a stage of 64 values, or for Q4_K of half a block:
//
// 1. The threads copy the tile's activations and weights into threadgroup
//    memory, each word once, nibbles widened to bytes (less 8 for Q4_0), with
//    the weights' scales.
// 2. Block by block, each SIMD group multiplies its 16 rows by the 64 weight
//    rows in whole numbers, and each thread scales its sums and adds them to
//    its totals. For Q4_K, it adds the sums of a stage's four groups, times their
//    codes, as whole numbers first, and then the half's contribution.
//
// The units add in no stated order, which cannot matter for whole numbers of 32
// bits. Contributions are added in block order from zero, with
// block_contribution's expressions, so the bits are those of
// block_matmul_f32. The weights must start at an even byte offset.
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
    constexpr bool PAIRED = KIND == Q4_K;
    // The values of k of a stage, and the bytes between rows of them in threadgroup
    // memory, padded so that reads avoid bank conflicts.
    constexpr uint STAGE = PAIRED ? 128 : 64, STRIDE = STAGE + 16;
    constexpr uint ROW_WORDS = STRIDE / 4, STAGE_BLOCKS = STAGE / 32;
    // A stored block's words of quantised values, and the bytes before them. Each
    // pair of Q4_K's groups shares eight words.
    constexpr uint WORDS = KIND == 0 ? 8 : 4, HEAD = KIND == 2 ? 4 : 2;
    threadgroup uint as[UNIT_TILE * ROW_WORDS];
    threadgroup uint bs[UNIT_TILE * ROW_WORDS];
    threadgroup float b_scales[STAGE_BLOCKS * UNIT_TILE];
    threadgroup float b_minimums[STAGE_BLOCKS * UNIT_TILE];
    // For Q4_K, the codes of a stage's groups, those of the scales and then the
    // minimums, and the sums of its activations.
    threadgroup float4 b_codes[PAIRED ? 2 * UNIT_TILE : 1];
    threadgroup float4 a_sums[PAIRED ? UNIT_TILE : 1];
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
    for (uint first = 0; first < blocks; first += STAGE_BLOCKS) {
        uint run = min(STAGE_BLOCKS, blocks - first);
        for (uint e = t; e < rows * STAGE / 4; e += UNIT_THREADS) {
            uint r = e / (STAGE / 4), s = e % (STAGE / 4);
            if (s < run * 8) as[r * ROW_WORDS + s] = ((device const uint*)(qs + (row0 + r) * k + first * 32))[s];
        }
        for (uint e = t; e < cols * STAGE_BLOCKS * WORDS; e += UNIT_THREADS) {
            uint col = e / (STAGE_BLOCKS * WORDS), c = e / WORDS % STAGE_BLOCKS, s = e % WORDS;
            if (PAIRED) {
                s = e % 8;
                c = c / 2 * 2;
            }
            if (c >= run) continue;
            device const uchar* row = w + b.offset + (col0 + col) * stride;
            device const ushort* h = (device const ushort*)(
                PAIRED ? row + first / 8 * b.bytes + 16 + (first + c) % 8 * 16 + 4 * s : row + (first + c) * b.bytes + HEAD + 4 * s);
            uint word = uint(h[0]) | uint(h[1]) << 16, to = col * ROW_WORDS + c * 8 + s;
            if (KIND == 0) {
                bs[to] = word;
            } else {
                uint low = word & 0x0f0f0f0fu, high = (word >> 4) & 0x0f0f0f0fu;
                // Less 8 in each byte, with no borrow between bytes.
                bs[to] = KIND == 1 ? (low + 0x78787878u) ^ 0x80808080u : low;
                bs[to + (PAIRED ? 8 : 4)] = KIND == 1 ? (high + 0x78787878u) ^ 0x80808080u : high;
            }
        }
        for (uint e = t; e < cols * STAGE_BLOCKS; e += UNIT_THREADS) {
            uint col = e / STAGE_BLOCKS, c = e % STAGE_BLOCKS;
            if (c >= run) continue;
            device const uchar* row = w + b.offset + (col0 + col) * stride;
            if (PAIRED) {
                device const uchar* p = row + first / 8 * b.bytes;
                if (c < 2) b_codes[c * UNIT_TILE + col] = group_codes(p, first / HALF_GROUPS % 2, c);
                if (c == 2) b_scales[col] = block_half(p);
                if (c == 3) b_minimums[col] = block_half(p + 2);
                continue;
            }
            device const uchar* p = row + (first + c) * b.bytes;
            b_scales[c * UNIT_TILE + col] = block_half(p);
            if (KIND == 2) b_minimums[c * UNIT_TILE + col] = block_half(p + 2);
        }
        for (uint r = t; PAIRED && r < rows; r += UNIT_THREADS) {
            device const short* from = (device const short*)sums + (row0 + r) * blocks + first;
            a_sums[r] = float4(float(from[0]), float(from[1]), float(from[2]), float(from[3]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float halves[PAIRED ? UNIT_SUMS : 1];
        for (uint c = 0; c < run && first_row < rows; c++) {
            a_tensor a((threadgroup int8_t*)(as + first_row * ROW_WORDS + c * 8), a_extents(), array<int, 2>{1, int(STRIDE)});
            b_tensor y((threadgroup int8_t*)(bs + c * 8), b_extents(), array<int, 2>{1, int(STRIDE)});
            multiply.run(a, y, whole);
            if (PAIRED) {
                EACH_SUM
                for (ushort i = 0; i < UNIT_SUMS; i++) {
                    float part = b_codes[at_col[i]][c] * float(whole[i]);
                    halves[i] = c == 0 ? part : halves[i] + part;
                }
                continue;
            }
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
        if (PAIRED && first_row < rows) {
            EACH_SUM
            for (ushort i = 0; i < UNIT_SUMS; i++) {
                uint r = min(uint(at_row[i]), rows - 1);
                float low = dot(b_codes[UNIT_TILE + at_col[i]], a_sums[r]);
                total[i] += half_contribution(b_scales[at_col[i]], b_minimums[at_col[i]],
                                              scales[(x_blocks[i] + first) / HALF_GROUPS], halves[i], low);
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
INSTANCE(block_matmul_units_q4_k, block_matmul_units<Q4_K>)
