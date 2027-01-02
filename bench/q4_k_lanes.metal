// Ways to multiply one row of activations, with one scale to 128 values, by Q4_K
// weights, timed by q4_k_metal.cr beside the library's lanes kernel, whose work
// and arguments they share. Compiled after kernels.metal.

// As block_matmul_lanes_q4_k, but each lane takes only the codes it needs, by
// shifts. SHARE says how the four lanes of a half block add their whole numbers:
//
// 0. By two shuffles of each, as the library does.
// 1. By two shuffles of the pair of them as a float2.
// 2. By quad_sum, which needs lanes 4i to 4i + 3 to be a quad group.
// 3. Each lane reads the other three's, and only adds in the first.
template <uint SHARE>
kernel void lanes_whole(device const uchar* w [[buffer(0)]],
                        device const float* scales [[buffer(1)]],
                        device const short* sums [[buffer(2)]],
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
    uint row = i / n, col = i % n, place = lane % HALF_GROUPS;
    device const uchar* weights = w + b.offset + col * row_bytes(b, k);
    float sum = 0.0f;
    for (uint start = 0; start < blocks; start += 32) {
        uint block = start + lane;
        float2 both = float2(0.0f, 0.0f);
        float d = 0.0f, dm = 0.0f;
        if (block < blocks) {
            device const uchar* p = weights + block / 8 * b.bytes;
            device const ushort* words = (device const ushort*)(p + 16 + block % 8 * 16);
            device const char* qb = qs + row * k + block / 2 * 64 + lane % 2 * 16;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint j = 0; j < 8; j++) {
                uint word = words[j];
                s0 += float(word & 0x000fu) * float(qb[2 * j]);
                s1 += float(word & 0x00f0u) * float(qb[2 * j + 32]);
                s2 += float(word & 0x0f00u) * float(qb[2 * j + 1]);
                s3 += float(word & 0xf000u) * float(qb[2 * j + 33]);
            }
            device const uint* head = (device const uint*)p;
            uint halves = head[0], s = head[1], t = head[2], rest = head[3];
            if (block % 8 < HALF_GROUPS) {
                s &= 0x3f3f3f3fu;
                t &= 0x3f3f3f3fu;
            } else {
                s = (rest & 0x0f0f0f0fu) | ((s >> 2) & 0x30303030u);
                t = ((rest >> 4) & 0x0f0f0f0fu) | ((t >> 2) & 0x30303030u);
            }
            s >>= place / 2 * 16;
            both.x = float(s & 0xffu) * (s0 + s2 / 256.0f) + float(s >> 8 & 0xffu) * (s1 / 16.0f + s3 / 4096.0f);
            both.y = float(t >> place * 8 & 0xffu) * float(sums[row * blocks + block]);
            d = float(as_type<half>(ushort(halves & 0xffff)));
            dm = float(as_type<half>(ushort(halves >> 16)));
        }
        if (SHARE == 0) {
            both.x += simd_shuffle(both.x, ushort(lane ^ 2));
            both.y += simd_shuffle(both.y, ushort(lane ^ 2));
            both.x += simd_shuffle(both.x, ushort(lane ^ 1));
            both.y += simd_shuffle(both.y, ushort(lane ^ 1));
        } else if (SHARE == 1) {
            both += simd_shuffle(both, ushort(lane ^ 2));
            both += simd_shuffle(both, ushort(lane ^ 1));
        } else if (SHARE == 2) {
            both = quad_sum(both);
        } else {
            float2 one = simd_shuffle(both, ushort(lane ^ 1));
            float2 two = simd_shuffle(both, ushort(lane ^ 2));
            float2 three = simd_shuffle(both, ushort(lane ^ 3));
            both += one + two + three;
        }
        float mine = 0.0f;
        if (block < blocks) mine = half_contribution(d, dm, scales[(row * blocks + block) / HALF_GROUPS], both.x, both.y);
        uint run = min(blocks - start, 32u);
        for (uint j = 0; j < 32; j += HALF_GROUPS) {
            float value = simd_shuffle(mine, ushort(j));
            if (j < run) sum += value;
        }
    }
    if (output < count && lane == 0) dst[output] = with_bias(sum, bias, col, dims.z);
}

INSTANCE(lanes_shifts, lanes_whole<0>)
INSTANCE(lanes_pairs, lanes_whole<1>)
INSTANCE(lanes_quads, lanes_whole<2>)
INSTANCE(lanes_others, lanes_whole<3>)
