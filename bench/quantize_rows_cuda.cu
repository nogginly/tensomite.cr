// Ways to quantise activations to Q8_0, timed by quantize_rows_cuda.cr. Compiled
// after cuda/prelude.cu, blocks.cu and kernels.cu. Each takes dense rows from a
// multiple of 16 bytes, and gives quantize_rows_q8_f32's bits.

#define ARGUMENTS                                                                                                     \
    const float *x, float *scales, float *sums, signed char *qs, View vx, unsigned int blocks

// Four rounded values of x as the bytes of a word, with their sum added to total.
__device__ int pack(float4 x, float id, int& total) {
    int a = int(roundf(x.x * id)), b = int(roundf(x.y * id)), c = int(roundf(x.z * id)), d = int(roundf(x.w * id));
    total += a + b + c + d;
    return (a & 0xff) | (b & 0xff) << 8 | (c & 0xff) << 16 | (d & 0xff) << 24;
}

__device__ float larger(float4 x, float amax) {
    return fmaxf(fmaxf(fmaxf(fmaxf(amax, fabsf(x.x)), fabsf(x.y)), fabsf(x.z)), fabsf(x.w));
}

// One thread per 32 values, reading and writing 16 bytes at a time.
extern "C" __global__ void quantize_wide(ARGUMENTS) {
    unsigned int i = thread_index();
    if (i >= blocks) return;
    const float4* from = (const float4*)x + i * 8;
    float4 values[8];
    float amax = 0.0f;
#pragma unroll
    for (unsigned int j = 0; j < 8; j++) {
        values[j] = from[j];
        amax = larger(values[j], amax);
    }
    float d = amax / 127.0f, id = d == 0.0f ? 0.0f : 1.0f / d;
    int words[8], total = 0;
#pragma unroll
    for (unsigned int j = 0; j < 8; j++) words[j] = pack(values[j], id, total);
    int4* to = (int4*)qs + i * 2;
    to[0] = int4{words[0], words[1], words[2], words[3]};
    to[1] = int4{words[4], words[5], words[6], words[7]};
    scales[i] = round_to_half(d);
    sums[i] = round_to_half(float(total) * d);
}

// quantize_wide, but writing a byte at a time, as the library does.
extern "C" __global__ void quantize_wide_reads(ARGUMENTS) {
    unsigned int i = thread_index();
    if (i >= blocks) return;
    const float4* from = (const float4*)x + i * 8;
    float4 values[8];
    float amax = 0.0f;
#pragma unroll
    for (unsigned int j = 0; j < 8; j++) {
        values[j] = from[j];
        amax = larger(values[j], amax);
    }
    float d = amax / 127.0f, id = d == 0.0f ? 0.0f : 1.0f / d;
    int total = 0;
#pragma unroll
    for (unsigned int j = 0; j < 8; j++) {
        int word = pack(values[j], id, total);
#pragma unroll
        for (unsigned int b = 0; b < 4; b++) qs[i * 32 + j * 4 + b] = (signed char)(word >> (8 * b));
    }
    scales[i] = round_to_half(d);
    sums[i] = round_to_half(float(total) * d);
}

// Eight threads per 32 values, each reading 16 bytes, so that a warp reads and
// writes neighbouring bytes; they share the largest and the sum by shuffles.
extern "C" __global__ void quantize_shared(ARGUMENTS) {
    unsigned int t = thread_index(), i = t / 8;
    float4 values = i < blocks ? ((const float4*)x)[t] : float4{0.0f, 0.0f, 0.0f, 0.0f};
    float amax = larger(values, 0.0f);
#pragma unroll
    for (int mask = 4; mask > 0; mask /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    float d = amax / 127.0f, id = d == 0.0f ? 0.0f : 1.0f / d;
    int total = 0, word = pack(values, id, total);
#pragma unroll
    for (int mask = 4; mask > 0; mask /= 2) total += __shfl_xor_sync(0xffffffffu, total, mask);
    if (i >= blocks) return;
    ((int*)qs)[t] = word;
    if (t % 8 == 0) {
        scales[i] = round_to_half(d);
        sums[i] = round_to_half(float(total) * d);
    }
}

// Only quantize_wide's reads: no more than the largest value is kept.
extern "C" __global__ void quantize_reads_only(ARGUMENTS) {
    unsigned int i = thread_index();
    if (i >= blocks) return;
    const float4* from = (const float4*)x + i * 8;
    float amax = 0.0f;
#pragma unroll
    for (unsigned int j = 0; j < 8; j++) amax = larger(from[j], amax);
    scales[i] = amax;
}
