// What the kernels that read block-format weights share, compiled by NVRTC after
// prelude.cu, and before kernels.cu or matrix_units.cu.

// Block formats, as ggml stores them. In Q8_0, Q4_0 and Q4_1, per block of 32
// values, an F16 scale d (and for Q4_1 an F16 minimum m), then the quantised
// values. In Q4_K, per block of 256, eight groups of 32 (q4_k_scales): 16 bytes
// of scales, then 32 for each two groups, the even one's values in the low
// halves of the bytes and the odd one's in the high. Each kernel computes what
// the host's `Quant` computes, operation for operation.

__device__ float block_half(const unsigned char* p) {
    return half_to_float(unsigned(p[0]) | unsigned(p[1]) << 8);
}

// The groups of 32 values in a Q4_K block, and in half of one.
#define Q4_K 3
#define Q4_K_GROUPS 8
#define HALF_GROUPS 4

// Returns the bytes of a row of k values in blocks of `kind` and `bytes`.
__device__ unsigned int row_bytes(unsigned int kind, unsigned int bytes, unsigned int k) {
    return k / (kind == Q4_K ? 32 * Q4_K_GROUPS : 32) * bytes;
}

struct Scales {
    float scale;
    float minimum;
};

// Returns those of group g of the Q4_K block at p: the block's own two, F16s in
// its first word, times the group's 6-bit codes. The codes of groups 0 to 3 are
// the low bits of bytes 4 to 7 and 8 to 11; those of 4 to 7 are two bits from
// the top of those bytes above a nibble of bytes 12 to 15.
__device__ Scales q4_k_scales(const unsigned char* p, unsigned int g) {
    unsigned int at = g % 4, s = p[4 + at], t = p[8 + at];
    if (g < 4) {
        s &= 0x3fu;
        t &= 0x3fu;
    } else {
        unsigned int low = p[12 + at];
        s = (low & 0x0fu) | (s >> 6) << 4;
        t = low >> 4 | (t >> 6) << 4;
    }
    return Scales{block_half(p) * float(s), -(block_half(p + 2) * float(t))};
}

// Returns the 4 bytes at p, which is 2-byte aligned, as one little-endian word.
__device__ int word_at(const unsigned char* p) {
    const unsigned short* h = (const unsigned short*)p;
    return int(unsigned(h[0]) | unsigned(h[1]) << 16);
}

// Returns the 6-bit codes of the four groups of half a Q4_K block at p, which is
// 4-byte aligned, a byte each, the first group's lowest: those of the scales, or
// with `minimums` 1 the minimums. `half` is 0 or 1. See q4_k_scales.
__device__ int q4_k_codes(const unsigned char* p, unsigned int half, unsigned int minimums) {
    const int* words = (const int*)p;
    int top = words[1 + minimums];
    if (half == 0) return top & 0x3f3f3f3f;
    return ((words[3] >> (4 * minimums)) & 0x0f0f0f0f) | ((top >> 2) & 0x30303030);
}

// Returns the contribution of half a Q4_K block to an output. For its four
// groups' codes s and t, whole is Σ s·Σq·y and low is Σ t·Σy, which are whole
// numbers below 2^24, so that the order of their additions does not matter and
// they are exact as floats. d and dm are the block's scales and sx the
// activations', which 128 values share.
__device__ float half_contribution(float d, float dm, float sx, int whole, int low) {
    return sx * (d * float(whole) - dm * float(low));
}
