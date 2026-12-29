// What every Metal kernel source starts with: the view struct and offset_of,
// which reads a source through its view exactly as View#offset_of does, so any
// view the host kernels accept works on the GPU too.
#include <metal_stdlib>
using namespace metal;

#define MAX_DIMS 8

// A view as the host describes it: offset, then shape and strides per dimension.
struct View {
    int ndim;
    int offset;
    int shape[MAX_DIMS];
    int strides[MAX_DIMS];
    int dense;  // 1 when the strides are row-major: element i is at offset + i
};

// Returns the storage position of logical element `flat` of `v`, peeling indices
// off from the last dimension, or directly when the view is dense.
static int offset_of(constant View& v, int flat) {
    if (v.dense) return v.offset + flat;
    int pos = v.offset;
    for (int d = v.ndim - 1; d >= 0; d--) {
        int dim = v.shape[d];
        pos += (flat % dim) * v.strides[d];
        flat /= dim;
    }
    return pos;
}

// Returns the step between the positions of consecutive elements along the last
// dimension.
static int run_stride(constant View& v) {
    return v.ndim > 0 ? v.strides[v.ndim - 1] : 0;
}

// 16-bit floats, held as their bits: a bfloat16 is the top half of a float, and
// an F16 is an IEEE half.
struct bf16 { ushort bits; };
struct f16 { ushort bits; };

// Returns element i of p as a float, exactly.
static float element(device const float* p, int i) { return p[i]; }
static float element(device const bf16* p, int i) { return as_type<float>(uint(p[i].bits) << 16); }
static float element(device const f16* p, int i) { return float(as_type<half>(p[i].bits)); }

// Returns x rounded to the nearest bfloat16, ties to even; a NaN stays a NaN.
static bf16 to_bf16(float x) {
    uint word = as_type<uint>(x);
    bf16 out;
    if ((word & 0x7fffffffu) > 0x7f800000u) out.bits = ushort((word >> 16) | 0x40u);
    else out.bits = ushort((word + 0x7fffu + ((word >> 16) & 1u)) >> 16);
    return out;
}

// Returns x rounded to the nearest half, ties to even; a NaN becomes the quiet
// NaN of its sign, as on the host.
static f16 to_f16(float x) {
    uint word = as_type<uint>(x);
    uint sign = (word >> 16) & 0x8000u, magnitude = word & 0x7fffffffu;
    f16 out;
    if (magnitude >= 0x7f800000u) out.bits = ushort(sign | (magnitude > 0x7f800000u ? 0x7e00u : 0x7c00u));
    else if (magnitude >= 0x477ff000u) out.bits = ushort(sign | 0x7c00u);
    else if (magnitude < 0x38800000u) out.bits = ushort(sign | uint(rint(as_type<float>(magnitude) * 16777216.0f)));
    else out.bits = ushort(sign | ((magnitude - 0x38000000u + 0xfffu + ((magnitude >> 13) & 1u)) >> 13));
    return out;
}

// Writes x, rounded to p's type, as element i of p.
static void store(device float* p, uint i, float x) { p[i] = x; }
static void store(device bf16* p, uint i, float x) { p[i] = to_bf16(x); }
static void store(device f16* p, uint i, float x) { p[i] = to_f16(x); }

// Returns an output in column *col* of a matrix product, *out*, plus its bias,
// bias[col], when *biased*.
template <typename T>
static float with_bias(float out, device const T* bias, uint col, uint biased) {
    return biased ? out + element(bias, int(col)) : out;
}

// Returns the half at p, little-endian, as a float, exactly.
static float block_half(device const uchar* p) {
    return float(as_type<half>(ushort(ushort(p[0]) | ushort(p[1]) << 8)));
}

// The layout of a block-format tensor: its kind (0 Q8_0, 1 Q4_0, 2 Q4_1), the
// bytes of one block, and the byte offset of its first row in the buffer.
struct Blocks {
    uint kind;
    uint bytes;
    uint offset;
};

// Instantiates the kernel template `instance` under the name `name`.
#define INSTANCE(name, ...)                                                    \
    typedef decltype(__VA_ARGS__) name##_t;                                    \
    template [[host_name(#name)]] kernel name##_t __VA_ARGS__;

// Instantiates the kernel template `kernel`, over its element type, as
// name_f32, name_bf16 and name_f16.
#define FLOAT_INSTANCES(name, kernel)                                          \
    INSTANCE(name##_f32, kernel<float>)                                        \
    INSTANCE(name##_bf16, kernel<bf16>)                                        \
    INSTANCE(name##_f16, kernel<f16>)
