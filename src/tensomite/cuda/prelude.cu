// What every CUDA kernel source starts with: the view struct and offset_of,
// which reads a source through its view exactly as View#offset_of does, so any
// view the host kernels accept works on the GPU too; and element and store,
// which read float, bf16 and f16 elements as floats and round floats to them.

#define MAX_DIMS 8

// A view as the host describes it: offset, then shape and strides per dimension.
struct View {
    int ndim;
    int offset;
    int shape[MAX_DIMS];
    int strides[MAX_DIMS];
    int dense;  // 1 when the strides are row-major: element i is at offset + i
};

// A view is a kernel argument, and indexing an argument by a value known only at
// run time makes the compiler copy it to each thread's local memory first. So
// these helpers loop over every possible dimension, which unrolls into indices
// known when compiling, and skip the dimensions the view does not have.

// Returns the storage position of logical element `flat` of `v`, peeling indices
// off from the last dimension, or directly when the view is dense.
__device__ int offset_of(const View& v, int flat) {
    if (v.dense) return v.offset + flat;
    int pos = v.offset;
#pragma unroll
    for (int d = MAX_DIMS - 1; d >= 0; d--) {
        if (d < v.ndim) {
            int dim = v.shape[d];
            pos += (flat % dim) * v.strides[d];
            flat /= dim;
        }
    }
    return pos;
}

// Returns the stride of dimension `d` of `v`, or 0 when it has none.
__device__ int stride_of(const View& v, int d) {
    int stride = 0;
#pragma unroll
    for (int i = 0; i < MAX_DIMS; i++) {
        if (i == d) stride = v.strides[i];
    }
    return stride;
}

// Returns the step between the positions of consecutive elements along the last
// dimension.
__device__ int run_stride(const View& v) {
    return stride_of(v, v.ndim - 1);
}

__device__ unsigned int thread_index() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}

// 16-bit floats, converted by hand as the host's `BF16` and `F16` convert
// them, so that NVRTC needs no header and the stand-in driver runs the same
// code. bf16 and f16 hold the bits; element() reads any operand as a float.

__device__ float bits_to_float(unsigned int bits) {
    union { unsigned int u; float f; } value;
    value.u = bits;
    return value.f;
}

__device__ unsigned int float_to_bits(float x) {
    union { float f; unsigned int u; } value;
    value.f = x;
    return value.u;
}

// Returns the half with bits `h` as a float, exactly.
__device__ float half_to_float(unsigned int h) {
    unsigned int sign = (h & 0x8000u) << 16, exponent = (h >> 10) & 0x1fu, fraction = h & 0x3ffu;
    if (exponent == 0) {
        float magnitude = float(fraction) * 5.9604645e-8f;
        return sign ? -magnitude : magnitude;
    }
    if (exponent == 31) return bits_to_float(sign | 0x7f800000u | (fraction << 13));
    return bits_to_float(sign | ((exponent + 112) << 23) | (fraction << 13));
}

// Returns x rounded to the nearest half, ties to even, as a float.
__device__ float round_to_half(float x) {
    unsigned int word = float_to_bits(x);
    unsigned int sign = (word >> 16) & 0x8000u, magnitude = word & 0x7fffffffu, h;
    if (magnitude >= 0x7f800000u) h = sign | (magnitude > 0x7f800000u ? 0x7e00u : 0x7c00u);
    else if (magnitude >= 0x477ff000u) h = sign | 0x7c00u;
    else if (magnitude < 0x38800000u) h = sign | (unsigned int)rintf(bits_to_float(magnitude) * 16777216.0f);
    else h = sign | ((magnitude - 0x38000000u + 0xfffu + ((magnitude >> 13) & 1u)) >> 13);
    return half_to_float(h);
}

struct bf16 { unsigned short bits; };
struct f16 { unsigned short bits; };

__device__ float element(const float* p, int i) { return p[i]; }
__device__ float element(const bf16* p, int i) { return bits_to_float(unsigned(p[i].bits) << 16); }
// Reads a half with the hardware conversion under NVRTC, which is exact.
__device__ float element(const f16* p, int i) {
#ifdef __CUDACC_RTC__
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(p[i].bits));
    return x;
#else
    return half_to_float(p[i].bits);
#endif
}

// Returns x rounded to the nearest bfloat16, ties to even; a NaN stays a NaN.
__device__ bf16 to_bf16(float x) {
    unsigned int word = float_to_bits(x);
    bf16 out;
    if ((word & 0x7fffffffu) > 0x7f800000u) out.bits = (unsigned short)((word >> 16) | 0x40u);
    else out.bits = (unsigned short)((word + 0x7fffu + ((word >> 16) & 1u)) >> 16);
    return out;
}

// Returns x rounded to the nearest half, ties to even.
__device__ f16 to_f16(float x) {
    unsigned int word = float_to_bits(x);
    unsigned int sign = (word >> 16) & 0x8000u, magnitude = word & 0x7fffffffu;
    f16 out;
    if (magnitude >= 0x7f800000u) out.bits = (unsigned short)(sign | (magnitude > 0x7f800000u ? 0x7e00u : 0x7c00u));
    else if (magnitude >= 0x477ff000u) out.bits = (unsigned short)(sign | 0x7c00u);
    else if (magnitude < 0x38800000u) out.bits = (unsigned short)(sign | (unsigned int)rintf(bits_to_float(magnitude) * 16777216.0f));
    else out.bits = (unsigned short)(sign | ((magnitude - 0x38000000u + 0xfffu + ((magnitude >> 13) & 1u)) >> 13));
    return out;
}

__device__ void store(float* p, int i, float x) { p[i] = x; }
__device__ void store(bf16* p, int i, float x) { p[i] = to_bf16(x); }
__device__ void store(f16* p, int i, float x) { p[i] = to_f16(x); }

// Returns an output in column *col* of a matrix product, *out*, plus its bias,
// bias[col], when the product has one (bias is not null).
template <typename T>
__device__ float with_bias(float out, const T* bias, unsigned int col) {
    return bias ? out + element(bias, int(col)) : out;
}
