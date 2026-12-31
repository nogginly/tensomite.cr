// Ways to multiply one row of activations by Q4_K weights, timed by
// q4_k_lanes.cr beside the library's kernel. Compiled after metal/prelude.metal
// and metal/kernels.metal, and bound as its lanes kernels are.

// The products of 16 bytes of a pair of groups with their activations: the sum
// over the low nibbles, for the even group, and over the high, for the odd.
struct Halves {
    float low;
    float high;
};

// Returns them for the bytes at p and the activations at qb and, for the odd
// group, 32 further on. READ is how: 0 a byte at a time in integers, 1 by
// 16-bit words with the nibbles masked in place, 2 by 32-bit words as float4
// dots. All give the same whole numbers.
template <uint READ>
static Halves half_products(device const uchar* p, device const char* qb) {
    Halves out;
    if (READ == 0) {
        int low = 0, high = 0;
        for (uint j = 0; j < 16; j++) {
            uint both = p[j];
            low += int(both & 0x0f) * int(qb[j]);
            high += int(both >> 4) * int(qb[j + 32]);
        }
        out.low = float(low);
        out.high = float(high);
    } else if (READ == 1) {
        device const ushort* words = (device const ushort*)p;
        float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
        for (uint i = 0; i < 8; i++) {
            uint word = words[i];
            a += float(word & 0x000fu) * float(qb[2 * i]);
            b += float(word & 0x0f00u) * float(qb[2 * i + 1]);
            c += float(word & 0x00f0u) * float(qb[2 * i + 32]);
            d += float(word & 0xf000u) * float(qb[2 * i + 33]);
        }
        out.low = a + 0.00390625f * b;
        out.high = 0.0625f * c + 0.000244140625f * d;
    } else {
        device const uint* words = (device const uint*)p;
        device const uint* ys = (device const uint*)qb;
        out.low = 0.0f;
        out.high = 0.0f;
        for (uint i = 0; i < 4; i++) {
            uint word = words[i];
            out.low += dot(float4(as_type<char4>(word & 0x0f0f0f0fu)), float4(as_type<char4>(ys[i])));
            out.high += dot(float4(as_type<char4>((word >> 4) & 0x0f0f0f0fu)), float4(as_type<char4>(ys[i + 8])));
        }
    }
    return out;
}

// One output a SIMD group, lane l taking half-pairs l, l + 32 and so on: 16
// bytes that hold 16 values of each group of a pair. Neighbouring lanes hold a
// pair's halves and swap sums, so that each has a whole group's. With ORDERED
// the groups' contributions are then added in order, as the library's kernels
// add them; without, each lane adds its own and simd_sum the lanes'.
template <uint READ, bool ORDERED>
kernel void q4_k_halves(device const uchar* w [[buffer(0)]],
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
        Halves half_sums;
        half_sums.low = 0.0f;
        half_sums.high = 0.0f;
        device const uchar* p = weights + block / 8 * b.bytes;
        if (block < blocks)
            half_sums = half_products<READ>(p + 16 + block % 8 * 16, qs + row * k + block / 2 * 64 + part * 16);
        float other = simd_shuffle(part == 0 ? half_sums.high : half_sums.low, ushort(lane ^ 1));
        float mine = 0.0f;
        if (block < blocks) {
            uint at = row * blocks + block;
            Scales by = group_scales(p, block % 8);
            mine = (by.scale * scales[at]) * ((part == 0 ? half_sums.low : half_sums.high) + other) + by.minimum * sums[at];
        }
        if (ORDERED) {
            uint run = min(blocks - start, 32u);
            for (uint j = 0; j < 32; j++) {
                float value = simd_shuffle(mine, ushort(j));
                if (j < run) sum += value;
            }
        } else {
            sum += mine;
        }
    }
    if (!ORDERED) sum = simd_sum(sum);
    if (output < count && lane == 0) dst[output] = with_bias(sum, bias, col, dims.z);
}

INSTANCE(q4_k_halves_bytes, q4_k_halves<0, true>)
INSTANCE(q4_k_halves_masks, q4_k_halves<1, true>)
INSTANCE(q4_k_halves_dots, q4_k_halves<2, true>)
INSTANCE(q4_k_halves_bytes_unordered, q4_k_halves<0, false>)
INSTANCE(q4_k_halves_masks_unordered, q4_k_halves<1, false>)
INSTANCE(q4_k_halves_dots_unordered, q4_k_halves<2, false>)

// As q4_k_halves without order, but on the activations as floats, at buffer 5,
// never quantised, and with OUTPUTS consecutive outputs a SIMD group sharing
// each read of them. It shows what quantised activations cost.
template <uint OUTPUTS>
kernel void q4_k_floats(device const uchar* w [[buffer(0)]],
                        device float* dst [[buffer(4)]],
                        device const float* xs [[buffer(5)]],
                        constant Blocks& b [[buffer(6)]],
                        constant uint3& dims [[buffer(7)]],
                        constant uint& count [[buffer(8)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint groups [[simdgroups_per_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint k = dims.y, blocks = k / 32, stride = row_bytes(b, k);
    uint first = (group * groups + simd) * OUTPUTS;
    float total[OUTPUTS];
    for (uint r = 0; r < OUTPUTS; r++) total[r] = 0.0f;
    for (uint block = lane; block < blocks; block += 32) {
        device const float* x = xs + block / 2 * 64 + block % 2 * 16;
        float even[16], odd[16], even_sum = 0.0f, odd_sum = 0.0f;
        for (uint j = 0; j < 16; j++) {
            even[j] = x[j];
            odd[j] = x[j + 32];
            even_sum += even[j];
            odd_sum += odd[j];
        }
        for (uint r = 0; r < OUTPUTS; r++) {
            device const uchar* p = w + b.offset + min(first + r, count - 1) * stride + block / 8 * b.bytes;
            device const ushort* words = (device const ushort*)(p + 16 + block % 8 * 16);
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            for (uint i = 0; i < 8; i++) {
                uint word = words[i];
                c0 += float(word & 0x000fu) * even[2 * i];
                c1 += float(word & 0x0f00u) * even[2 * i + 1];
                c2 += float(word & 0x00f0u) * odd[2 * i];
                c3 += float(word & 0xf000u) * odd[2 * i + 1];
            }
            uint g = block % 8 / 2 * 2;
            Scales e = group_scales(p, g), o = group_scales(p, g + 1);
            total[r] += e.scale * (c0 + 0.00390625f * c1) + e.minimum * even_sum +
                        o.scale * (0.0625f * c2 + 0.000244140625f * c3) + o.minimum * odd_sum;
        }
    }
    for (uint r = 0; r < OUTPUTS; r++) {
        float sum = simd_sum(total[r]);
        if (lane == 0 && first + r < count) dst[first + r] = sum;
    }
}

INSTANCE(q4_k_floats_1, q4_k_floats<1>)
INSTANCE(q4_k_floats_2, q4_k_floats<2>)
