// The library's lanes kernel for Q4_K with one activation scale to 32 values.
// block_matmul_lanes_f32 for Q4_K, whose pairs of groups share 32 bytes, one
// group's values in the low halves and the next one's in the high. Lane l takes
// the half-pairs l, l + 32 and so on, 16 bytes each:
//
// 1. It reads them as 16-bit words and masks each word's four values in place,
//    multiplies them by their activations, and sums by place in the word. A
//    sum is a multiple of its place's power of two, below 2^24 times it, so it
//    is exact in F32, and so is taking the power out.
// 2. Neighbouring lanes hold a pair's two halves: they swap sums, so that the
//    even lane has the even group's whole sum and the odd lane the odd one's.
// 3. The groups' contributions are added in order.
//
// The weights must start at a multiple of 4 bytes.
kernel void lanes_before(device const uchar* w [[buffer(0)]],
                                    device const float* scales [[buffer(1)]],
                                    device const float* sums [[buffer(2)]],
                                    device const char* qs [[buffer(3)]],
                                    device float* dst [[buffer(4)]],
                                    device const float* bias [[buffer(5)]],
                                    constant Blocks& b [[buffer(6)]],
                                    constant uint3& dims [[buffer(7)]],
                                    constant uint& count [[buffer(8)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint groups [[simdgroups_per_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    uint output = group * groups + simd;
    uint i = output < count ? output : count - 1;
    uint n = dims.x, k = dims.y, blocks = k / 32;
    uint row = i / n, col = i % n, part = lane % 2;
    device const uchar* weights = w + b.offset + col * row_bytes(b, k);
    float sum = 0.0f;
    for (uint start = 0; start < blocks; start += 32) {
        uint block = start + lane;
        device const uchar* p = weights + block / 8 * b.bytes;
        float even = 0.0f, odd = 0.0f;
        if (block < blocks) {
            device const ushort* words = (device const ushort*)(p + 16 + block % 8 * 16);
            device const char* qb = qs + row * k + block / 2 * 64 + part * 16;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint j = 0; j < 8; j++) {
                uint word = words[j];
                s0 += float(word & 0x000fu) * float(qb[2 * j]);
                s1 += float(word & 0x00f0u) * float(qb[2 * j + 32]);
                s2 += float(word & 0x0f00u) * float(qb[2 * j + 1]);
                s3 += float(word & 0xf000u) * float(qb[2 * j + 33]);
            }
            even = s0 + s2 / 256.0f;
            odd = s1 / 16.0f + s3 / 4096.0f;
        }
        float other = simd_shuffle(part == 0 ? odd : even, ushort(lane ^ 1));
        float mine = 0.0f;
        if (block < blocks) {
            uint at = row * blocks + block;
            Scales by = group_scales(p, block % 8);
            mine = (by.scale * scales[at]) * ((part == 0 ? even : odd) + other) + by.minimum * sums[at];
        }
        uint run = min(blocks - start, 32u);
        for (uint j = 0; j < 32; j++) {
            float value = simd_shuffle(mine, ushort(j));
            if (j < run) sum += value;
        }
    }
    if (output < count && lane == 0) dst[output] = with_bias(sum, bias, col, dims.z);
}
