// Hand-written kernels for the CUDA device, compiled by NVRTC after prelude.cu
// with fused multiply-adds off, so +, -, * and comparisons give the same bits as
// the host kernels. Each is a port of the Metal kernel of the same name.

// Elementwise kernels, one thread per element, reading each operand as a float
// and rounding the float result once to the output's type. Each is defined for
// float, bf16 and f16 elements, as name_f32, name_bf16 and name_f16.
#define FOR_FLOATS(M, name) M(name, f32, float) M(name, bf16, bf16) M(name, f16, f16)

#define BINARY_KERNEL(name, kind, T)                                                \
    extern "C" __global__ void name##_##kind(const T* a, const T* b, T* dst,        \
                                             View va, View vb, unsigned int n) {    \
        name##_of(a, b, dst, va, vb, n);                                            \
    }

#define BINARY(name, expr)                                                          \
    template <typename T>                                                           \
    __device__ void name##_of(const T* a, const T* b, T* dst, const View& va,       \
                              const View& vb, unsigned int n) {                     \
        unsigned int i = thread_index();                                            \
        if (i >= n) return;                                                         \
        float x = element(a, offset_of(va, i));                                     \
        float y = element(b, offset_of(vb, i));                                     \
        store(dst, i, (expr));                                                      \
    }                                                                               \
    FOR_FLOATS(BINARY_KERNEL, name)

#define UNARY_KERNEL(name, kind, T)                                                 \
    extern "C" __global__ void name##_##kind(const T* a, T* dst, View va, unsigned int n) { \
        name##_of(a, dst, va, n);                                                   \
    }

#define UNARY(name, expr)                                                           \
    template <typename T>                                                           \
    __device__ void name##_of(const T* a, T* dst, const View& va, unsigned int n) { \
        unsigned int i = thread_index();                                            \
        if (i >= n) return;                                                         \
        float x = element(a, offset_of(va, i));                                     \
        store(dst, i, (expr));                                                      \
    }                                                                               \
    FOR_FLOATS(UNARY_KERNEL, name)

BINARY(add, x + y)
BINARY(sub, x - y)
BINARY(mul, x * y)
BINARY(div, x / y)
BINARY(maximum, x > y ? x : y)
BINARY(greater_equal, x >= y ? 1.0f : 0.0f)

UNARY(exp, expf(x))
UNARY(log, logf(x))
UNARY(tanh, tanhf(x))
UNARY(sqrt, sqrtf(x))
UNARY(copy, x)

// Convert: element i of src, through its view, as the destination's type.
template <typename S, typename D>
__device__ void convert(const S* src, D* dst, const View& v, unsigned int n) {
    unsigned int i = thread_index();
    if (i >= n) return;
    store(dst, i, element(src, offset_of(v, i)));
}

extern "C" __global__ void convert_f32_bf16(const float* src, bf16* dst, View v, unsigned int n) { convert(src, dst, v, n); }
extern "C" __global__ void convert_f32_f16(const float* src, f16* dst, View v, unsigned int n) { convert(src, dst, v, n); }
extern "C" __global__ void convert_bf16_f32(const bf16* src, float* dst, View v, unsigned int n) { convert(src, dst, v, n); }
extern "C" __global__ void convert_f16_f32(const f16* src, float* dst, View v, unsigned int n) { convert(src, dst, v, n); }
extern "C" __global__ void convert_bf16_f16(const bf16* src, f16* dst, View v, unsigned int n) { convert(src, dst, v, n); }
extern "C" __global__ void convert_f16_bf16(const f16* src, bf16* dst, View v, unsigned int n) { convert(src, dst, v, n); }

// The hash dropout masks are drawn from: two rounds of lowbias32 in wrapping
// 32-bit arithmetic, as Tensomite.dropout_hash computes it on the host.
__device__ unsigned int lowbias32(unsigned int x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// Dropout: logical element i of a is kept, times scale, when its hash under
// (seed, stream) is at least threshold, and zeroed otherwise.
extern "C" __global__ void dropout_f32(const float* a, float* dst, View va, unsigned int n,
                                       unsigned int seed, unsigned int stream, unsigned int threshold, float scale) {
    unsigned int i = thread_index();
    if (i >= n) return;
    float x = a[offset_of(va, i)];
    bool kept = lowbias32(lowbias32(i + seed) ^ stream) >= threshold;
    dst[i] = kept ? x * scale : 0.0f;
}

// Copies source element i into output position offset_of(vd, i): Copy into a
// region of the output, as Cat does for each source.
extern "C" __global__ void copy_into_f32(const float* src, float* dst, View vs, View vd, unsigned int n) {
    unsigned int i = thread_index();
    if (i >= n) return;
    dst[offset_of(vd, i)] = src[offset_of(vs, i)];
}

// copy_into_f32 for 16-bit elements, moved as their bits.
extern "C" __global__ void copy_into_u16(const unsigned short* src, unsigned short* dst, View vs, View vd, unsigned int n) {
    unsigned int i = thread_index();
    if (i >= n) return;
    dst[offset_of(vd, i)] = src[offset_of(vs, i)];
}

// WriteRows: element i of src, [tokens, heads, width], into dst, [rows, heads,
// capacity, width], at its token's row and position, slot / capacity and slot
// % capacity.
extern "C" __global__ void write_rows_f32(const float* src, const int* slots, float* dst, View vs, View vslots,
                                          unsigned int heads, unsigned int capacity, unsigned int width, unsigned int n) {
    unsigned int i = thread_index();
    if (i >= n) return;
    unsigned int token = i / (heads * width), head = (i / width) % heads, column = i % width;
    unsigned int slot = (unsigned int)slots[offset_of(vslots, token)];
    unsigned int row = slot / capacity, position = slot % capacity;
    dst[((row * heads + head) * capacity + position) * width + column] = src[offset_of(vs, i)];
}

// write_rows_f32 for 16-bit elements, moved as their bits.
extern "C" __global__ void write_rows_u16(const unsigned short* src, const int* slots, unsigned short* dst, View vs, View vslots,
                                          unsigned int heads, unsigned int capacity, unsigned int width, unsigned int n) {
    unsigned int i = thread_index();
    if (i >= n) return;
    unsigned int token = i / (heads * width), head = (i / width) % heads, column = i % width;
    unsigned int slot = (unsigned int)slots[offset_of(vslots, token)];
    unsigned int row = slot / capacity, position = slot % capacity;
    dst[((row * heads + head) * capacity + position) * width + column] = src[offset_of(vs, i)];
}

// Reductions fold each output's run of `run` consecutive logical indices of `v`,
// in chunks of REDUCE_CHUNK at fixed offsets, as the Metal kernels do: each
// thread of an output's block folds whole chunks in index order, and the first
// thread folds the chunk results in chunk order. A run of one chunk or less is
// folded by one thread per output, the same arithmetic as a single chunk. A sum
// of more than SPAN_CHUNKS chunks is cut into spans of SPAN_CHUNKS at fixed
// offsets, each folded so by a block of its own, and fold_spans_f32 then folds
// the span results in span order.
#define REDUCE_THREADS 256
#define REDUCE_CHUNK 16
#define SPAN_CHUNKS 256
#define NORM_THREADS 512
#define ATTENTION_THREADS 512
#define ATTENTION_POSITIONS 4096
// Block-format products on lanes: BLOCK_WARPS warps a block, each computing at
// most LANE_OUTPUTS outputs, whose contributions it keeps LANE_STRIDE floats
// apart, so that the lanes adding them read different banks of shared memory.
#define BLOCK_WARPS 4
#define LANE_OUTPUTS 8
#define LANE_STRIDE 33

// Returns the position of element s of the run that starts at logical index base.
__device__ int run_position(const View& v, int start, unsigned int walk, unsigned int base, unsigned int s) {
    return walk ? start + int(s) * run_stride(v) : offset_of(v, base + s);
}

extern "C" __global__ void sum_short_f32(const float* a, float* dst, View v, unsigned int run,
                                         unsigned int count, unsigned int walk) {
    unsigned int row = thread_index();
    if (row >= count) return;
    int start = offset_of(v, row * run);
    float acc = 0.0f;
    for (unsigned int j = 0; j < run; j++) acc = acc + a[run_position(v, start, walk, row * run, j)];
    dst[row] = 0.0f + acc;
}

extern "C" __global__ void max_short_f32(const float* a, float* dst, View v, unsigned int run,
                                         unsigned int count, unsigned int walk) {
    unsigned int row = thread_index();
    if (row >= count) return;
    int start = offset_of(v, row * run);
    float acc = a[start];
    for (unsigned int j = 1; j < run; j++) {
        float x = a[run_position(v, start, walk, row * run, j)];
        acc = x > acc ? x : acc;
    }
    dst[row] = acc;
}

// Block b folds span b % spans of row b / spans into dst[b]: the row's result
// when spans is 1, otherwise a span result for fold_spans_f32.
extern "C" __global__ void sum_f32(const float* a, float* dst, View v, unsigned int run, unsigned int walk,
                                   unsigned int spans) {
    __shared__ float partial[REDUCE_THREADS];
    unsigned int row = blockIdx.x / spans, span = blockIdx.x % spans, t = threadIdx.x, threads = blockDim.x;
    unsigned int base = row * run;
    int start = offset_of(v, base);
    unsigned int chunks = (run + REDUCE_CHUNK - 1) / REDUCE_CHUNK;
    unsigned int lo = span * SPAN_CHUNKS, hi = min(chunks, lo + SPAN_CHUNKS);
    float total = 0.0f;
    for (unsigned int first = lo; first < hi; first += threads) {
        unsigned int c = first + t;
        float acc = 0.0f;
        if (c < hi) {
            unsigned int stop = min(run, (c + 1) * REDUCE_CHUNK);
            for (unsigned int s = c * REDUCE_CHUNK; s < stop; s++) acc = acc + a[run_position(v, start, walk, base, s)];
        }
        partial[t] = acc;
        __syncthreads();
        if (t == 0) {
            unsigned int n = min(threads, hi - first);
            for (unsigned int k = 0; k < n; k++) total = total + partial[k];
        }
        __syncthreads();
    }
    if (t == 0) dst[blockIdx.x] = total;
}

// Folds each row's `spans` span results, in span order, from 0: one thread per row.
extern "C" __global__ void fold_spans_f32(const float* partial, float* dst, unsigned int spans, unsigned int rows) {
    unsigned int row = thread_index();
    if (row >= rows) return;
    float total = 0.0f;
    for (unsigned int s = 0; s < spans; s++) total = total + partial[row * spans + s];
    dst[row] = total;
}

extern "C" __global__ void max_f32(const float* a, float* dst, View v, unsigned int run, unsigned int walk) {
    __shared__ float partial[REDUCE_THREADS];
    unsigned int row = blockIdx.x, t = threadIdx.x, threads = blockDim.x;
    unsigned int base = row * run;
    int start = offset_of(v, base);
    unsigned int chunks = (run + REDUCE_CHUNK - 1) / REDUCE_CHUNK;
    float total = a[start];
    for (unsigned int first = 0; first < chunks; first += threads) {
        unsigned int c = first + t;
        if (c < chunks) {
            unsigned int stop = min(run, (c + 1) * REDUCE_CHUNK);
            float acc = a[run_position(v, start, walk, base, c * REDUCE_CHUNK)];
            for (unsigned int s = c * REDUCE_CHUNK + 1; s < stop; s++) {
                float x = a[run_position(v, start, walk, base, s)];
                acc = x > acc ? x : acc;
            }
            partial[t] = acc;
        }
        __syncthreads();
        if (t == 0) {
            unsigned int n = min(threads, chunks - first);
            for (unsigned int k = 0; k < n; k++) total = partial[k] > total ? partial[k] : total;
        }
        __syncthreads();
    }
    if (t == 0) dst[row] = total;
}

// Records the first out-of-range index: errors[0] counts reports, and only the
// first reporter writes the id and the row count.
__device__ void report(int* errors, int id, int rows) {
    if (atomicAdd(&errors[0], 1) == 0) {
        errors[1] = id;
        errors[2] = rows;
    }
}

// Output element i is column i % width of table row ids[i / width].
extern "C" __global__ void gather_f32(const float* table, const int* ids, float* dst, int* errors,
                                      View vt, View vi, unsigned int width, int rows, unsigned int n) {
    unsigned int i = thread_index();
    if (i >= n) return;
    int id = ids[offset_of(vi, i / width)];
    if (id < 0 || id >= rows) {
        report(errors, id, rows);
        dst[i] = 0.0f;
        return;
    }
    dst[i] = table[offset_of(vt, id * width + i % width)];
}

// gather_f32 for 16-bit elements, moved as their bits.
extern "C" __global__ void gather_u16(const unsigned short* table, const int* ids, unsigned short* dst, int* errors,
                                      View vt, View vi, unsigned int width, int rows, unsigned int n) {
    unsigned int i = thread_index();
    if (i >= n) return;
    int id = ids[offset_of(vi, i / width)];
    if (id < 0 || id >= rows) {
        report(errors, id, rows);
        dst[i] = 0;
        return;
    }
    dst[i] = table[offset_of(vt, id * width + i % width)];
}

// Output element r is table[r, ids[r]], or 0 where ignoring and ids[r] is ignore.
extern "C" __global__ void pick_f32(const float* table, const int* ids, float* dst, int* errors,
                                    View vt, View vi, int columns, int ignoring, int ignore, unsigned int n) {
    unsigned int r = thread_index();
    if (r >= n) return;
    int id = ids[offset_of(vi, r)];
    if (ignoring && id == ignore) {
        dst[r] = 0.0f;
        return;
    }
    if (id < 0 || id >= columns) {
        report(errors, id, columns);
        dst[r] = 0.0f;
        return;
    }
    dst[r] = table[offset_of(vt, r * columns + id)];
}

// Output element i, column c of row r, is 0 + src[r] where c is ids[r], and 0
// elsewhere or where ignoring and ids[r] is ignore. Column 0 reports an id
// out of range.
extern "C" __global__ void place_f32(const float* src, const int* ids, float* dst, int* errors,
                                     View vs, View vi, int columns, int ignoring, int ignore, unsigned int n) {
    unsigned int i = thread_index();
    if (i >= n) return;
    unsigned int r = i / columns, c = i % columns;
    int id = ids[offset_of(vi, r)];
    bool bad = !(ignoring && id == ignore) && (id < 0 || id >= columns);
    if (bad && c == 0) report(errors, id, columns);
    dst[i] = !bad && (int)c == id && !(ignoring && id == ignore) ? 0.0f + src[offset_of(vs, r)] : 0.0f;
}

// Zeroes dst, one thread per element.
extern "C" __global__ void fill_zero_f32(float* dst, unsigned int n) {
    unsigned int i = thread_index();
    if (i < n) dst[i] = 0.0f;
}

// Thread j owns output column j, zeroed by fill_zero_f32: it adds source rows
// into the rows their ids select, in index order, as the host does.
extern "C" __global__ void scatter_add_f32(const float* src, const int* ids, float* dst, int* errors,
                                           View vs, View vi, unsigned int width, int rows, unsigned int n) {
    unsigned int j = thread_index();
    if (j >= width) return;
    for (unsigned int i = 0; i < n; i++) {
        int id = ids[offset_of(vi, i)];
        if (id < 0 || id >= rows) {
            report(errors, id, rows);
            continue;
        }
        dst[id * width + j] += src[offset_of(vs, i * width + j)];
    }
}

// ScatterAdd into one column, one thread per id. The thread holding an id's
// first occurrence adds the source rows of every occurrence, in index order,
// from zero, as the host does; rows no id selects keep the zeros fill_zero_f32
// wrote. Of the ids out of range, only the first is reported.
extern "C" __global__ void scatter_add_column_f32(const float* src, const int* ids, float* dst, int* errors,
                                                  View vs, View vi, unsigned int width, int rows, unsigned int n) {
    unsigned int i = thread_index();
    if (i >= n) return;
    int id = ids[offset_of(vi, i)];
    bool bad = id < 0 || id >= rows;
    for (unsigned int k = 0; k < i; k++) {
        int other = ids[offset_of(vi, k)];
        if (bad ? (other < 0 || other >= rows) : other == id) return;
    }
    if (bad) {
        report(errors, id, rows);
        return;
    }
    float acc = 0.0f;
    for (unsigned int k = i; k < n; k++) {
        if (ids[offset_of(vi, k)] == id) acc = acc + src[offset_of(vs, k)];
    }
    dst[id] = acc;
}

// How to invert a view: the strides, sizes and row-major strides of its
// dimensions with a nonzero stride and more than one index, by decreasing
// stride, then the sizes and row-major strides of the rest (stride 0 or one
// index), in order. The row-major strides turn indices into a logical element.
struct Inverse {
    int nstrided;
    int stride[MAX_DIMS];
    int size[MAX_DIMS];
    int step[MAX_DIMS];
    int nrepeated;
    int repeated_size[MAX_DIMS];
    int repeated_step[MAX_DIMS];
};

// Returns the logical element whose repeated indices are all zero, among those
// view vv reads from output position p, or -1 when it reads none: step 1 of
// unview_f32.
__device__ int unview_base(const View& vv, const Inverse& inv, unsigned int p) {
    int rem = int(p) - vv.offset;
    bool hit = rem >= 0;
    int flat = 0;
#pragma unroll
    for (int k = 0; k < MAX_DIMS; k++) {
        if (k < inv.nstrided && hit) {
            int at = rem / inv.stride[k];
            rem -= at * inv.stride[k];
            hit = at < inv.size[k];
            flat += at * inv.step[k];
        }
    }
    return hit && rem == 0 ? flat : -1;
}

// Returns how far repeated element f lies from the first in logical order: f
// taken apart over the repeated dimensions, last fastest, times their
// row-major strides.
__device__ int repeated_offset(const Inverse& inv, unsigned int f) {
    int offset = 0;
#pragma unroll
    for (int k = MAX_DIMS - 1; k >= 0; k--) {
        if (k < inv.nrepeated) {
            unsigned int size = inv.repeated_size[k];
            offset += int(f % size) * inv.repeated_step[k];
            f /= size;
        }
    }
    return offset;
}

// Output position p is the sum of the source elements that view vv reads from
// p, in logical order, as the host's index-order accumulation adds them.
//
// 1. Decomposes p - offset over the strided dimensions, largest stride first,
//    into the logical element whose repeated indices are all zero. If nothing
//    remains and every index is in range, the view reads p.
// 2. Walks the repeated dimensions in row-major order, last fastest, stepping
//    the logical element by their row-major strides; each combination is one
//    element that reads p.
//
// Loops run over every possible dimension, so that they unroll and index the
// arguments only by constants (see offset_of).
extern "C" __global__ void unview_f32(const float* src, float* dst, View vs, View vv, Inverse inv, unsigned int n) {
    unsigned int p = thread_index();
    if (p >= n) return;
    int flat = unview_base(vv, inv, p);
    float acc = 0.0f;
    if (flat >= 0) {
        if (inv.nrepeated == 0) {
            acc = src[offset_of(vs, flat)];
        } else if (inv.nrepeated == 1) {
            int count = inv.repeated_size[0], step = inv.repeated_step[0];
            for (int f = 0; f < count; f++) acc += src[offset_of(vs, flat + f * step)];
        } else {
            int at[MAX_DIMS];
            int total = 1;
#pragma unroll
            for (int k = 0; k < MAX_DIMS; k++) {
                at[k] = 0;
                if (k < inv.nrepeated) total *= inv.repeated_size[k];
            }
            for (int f = 0; f < total; f++) {
                acc += src[offset_of(vs, flat)];
#pragma unroll
                for (int k = MAX_DIMS - 1; k >= 0; k--) {
                    if (k < inv.nrepeated) {
                        flat += inv.repeated_step[k];
                        if (++at[k] < inv.repeated_size[k]) break;
                        flat -= at[k] * inv.repeated_step[k];
                        at[k] = 0;
                    }
                }
            }
        }
    }
    dst[p] = acc;
}

// Unview when each position gathers `count` elements, more than REDUCE_CHUNK,
// folded as sum_f32 folds a run, so the result has the bits of a Sum of the
// same elements: each chunk of REDUCE_CHUNK summed alone in logical order, the
// chunk results of each span of SPAN_CHUNKS folded in chunk order, and, with
// more than one span, the span results folded by fold_spans_f32. Block b holds
// blockDim.x output positions across, those of group b / spans, adjacent
// positions in adjacent threads so that their reads coalesce, by blockDim.y
// threads down, each folding whole chunks of span b % spans of its position;
// the first row folds each round's chunk results in order, into out[p] with
// one span and out[p * spans + span] with more.
extern "C" __global__ void unview_chunks_f32(const float* src, float* out, View vs, View vv, Inverse inv,
                                             unsigned int count, unsigned int n, unsigned int spans) {
    __shared__ float partial[REDUCE_THREADS];
    unsigned int x = threadIdx.x, y = threadIdx.y, across = blockDim.x, down = blockDim.y;
    unsigned int group = blockIdx.x / spans, span = blockIdx.x % spans;
    unsigned int p = group * across + x;
    int flat = p < n ? unview_base(vv, inv, p) : -1;
    unsigned int chunks = (count + REDUCE_CHUNK - 1) / REDUCE_CHUNK;
    unsigned int lo = span * SPAN_CHUNKS, hi = min(chunks, lo + SPAN_CHUNKS);
    float total = 0.0f;
    for (unsigned int first = lo; first < hi; first += down) {
        unsigned int c = first + y;
        float acc = 0.0f;
        if (flat >= 0 && c < hi) {
            unsigned int stop = min(count, (c + 1) * REDUCE_CHUNK);
            for (unsigned int f = c * REDUCE_CHUNK; f < stop; f++) acc = acc + src[offset_of(vs, flat + repeated_offset(inv, f))];
        }
        partial[y * across + x] = acc;
        __syncthreads();
        if (y == 0) {
            unsigned int rows = min(down, hi - first);
            for (unsigned int k = 0; k < rows; k++) total = total + partial[k * across + x];
        }
        __syncthreads();
    }
    if (y == 0 && p < n) out[p * spans + span] = flat >= 0 ? total : 0.0f;
}

// Output element i of a batched matrix product, [..., m, k] by [..., k, n], as a
// dot product over k in index order, as the host does. dims holds m, k and n.
//
// Each batch matrix's start comes from offset_of once; rows, columns and k then
// step by the views' last two strides. The product and the sum are separate
// statements, and NVRTC runs with fused multiply-adds off, so each rounds.
//
// Operands of type T, float or a 16-bit float, are read as floats, and the
// result is rounded once to dst's type D: the _f32, _bf16 and _f16 kernels
// below write their operands' type, and _bf16_f32 and _f16_f32 write floats.
template <typename T, typename D>
__device__ void matmul_serial(const T* a, const T* b, D* dst, const View& va, const View& vb,
                              const T* bias, unsigned int m, unsigned int k, unsigned int n,
                              unsigned int total) {
    unsigned int i = thread_index();
    if (i >= total) return;
    unsigned int col = i % n;
    unsigned int row = (i / n) % m;
    unsigned int batch = i / (m * n);
    int pa = offset_of(va, batch * m * k) + int(row) * stride_of(va, va.ndim - 2);
    int pb = offset_of(vb, batch * k * n) + int(col) * stride_of(vb, vb.ndim - 1);
    int sa = stride_of(va, va.ndim - 1);
    int sb = stride_of(vb, vb.ndim - 2);
    float acc = 0.0f;
    for (unsigned int s = 0; s < k; s++) {
        float product = element(a, pa + int(s) * sa) * element(b, pb + int(s) * sb);
        acc = acc + product;
    }
    store(dst, i, with_bias(acc, bias, col));
}

#define MATMUL_SERIAL(name, T, D)                                                                      \
    extern "C" __global__ void name(const T* a, const T* b, D* dst, View va, View vb, const T* bias,   \
                                    unsigned int m, unsigned int k, unsigned int n, unsigned int total) { \
        matmul_serial(a, b, dst, va, vb, bias, m, k, n, total);                                        \
    }

MATMUL_SERIAL(matmul_f32, float, float)
MATMUL_SERIAL(matmul_bf16, bf16, bf16)
MATMUL_SERIAL(matmul_bf16_f32, bf16, float)
MATMUL_SERIAL(matmul_f16, f16, f16)
MATMUL_SERIAL(matmul_f16_f32, f16, float)

// Split-K matrix products, for when one thread per output leaves the GPU idle, as
// in a matrix-vector product.
//
// A block owns COLS adjacent output columns of one output row, with SLICES
// threads per column. k is cut into chunks of CHUNK elements at fixed offsets, so
// a chunk boundary never depends on k, m or n. Each thread sums whole chunks in
// index order, and adjacent threads read adjacent columns of b.
#define COLS 32
#define SLICES 8
#define CHUNK 64

// Returns the sum of chunk c of the dot product for one output, in index order.
template <typename T>
__device__ float chunk_sum(const T* a, const T* b, int pa, int pb, int sa, int sb,
                           unsigned int k, unsigned int c) {
    float acc = 0.0f;
    unsigned int stop = min(k, (c + 1) * CHUNK);
    for (unsigned int s = c * CHUNK; s < stop; s++) {
        float product = element(a, pa + int(s) * sa) * element(b, pb + int(s) * sb);
        acc = acc + product;
    }
    return acc;
}

// Deterministic: in each pass the SLICES threads of a column compute SLICES
// consecutive chunks, and the first thread adds them to the column's total in
// chunk order. The total is therefore ((c0 + c1) + c2) + ..., whatever the
// block size; extra chunks past k add exact zeros.
template <typename T, typename D>
__device__ void matmul_split(const T* a, const T* b, D* dst, const View& va, const View& vb,
                             const T* bias, unsigned int m, unsigned int k, unsigned int n) {
    __shared__ float partial[SLICES][COLS];
    unsigned int lane = threadIdx.x, slice = threadIdx.y;
    unsigned int col = blockIdx.x * COLS + lane;
    unsigned int out_row = blockIdx.y;
    unsigned int batch = out_row / m, row = out_row % m;
    bool live = col < n;
    int pa = offset_of(va, batch * m * k) + int(row) * stride_of(va, va.ndim - 2);
    int pb = live ? offset_of(vb, batch * k * n) + int(col) * stride_of(vb, vb.ndim - 1) : 0;
    int sa = stride_of(va, va.ndim - 1);
    int sb = stride_of(vb, vb.ndim - 2);
    unsigned int chunks = (k + CHUNK - 1) / CHUNK;
    float total = 0.0f;
    for (unsigned int first = 0; first < chunks; first += SLICES) {
        unsigned int c = first + slice;
        partial[slice][lane] = live && c < chunks ? chunk_sum(a, b, pa, pb, sa, sb, k, c) : 0.0f;
        __syncthreads();
        if (slice == 0) {
            for (unsigned int t = 0; t < SLICES; t++) total = total + partial[t][lane];
        }
        __syncthreads();
    }
    if (slice == 0 && live) store(dst, out_row * n + col, with_bias(total, bias, col));
}

#define MATMUL_SPLIT(name, T, D)                                                                       \
    extern "C" __global__ void name(const T* a, const T* b, D* dst, View va, View vb, const T* bias,   \
                                    unsigned int m, unsigned int k, unsigned int n) {                  \
        matmul_split(a, b, dst, va, vb, bias, m, k, n);                                                \
    }

MATMUL_SPLIT(matmul_split_f32, float, float)
MATMUL_SPLIT(matmul_split_bf16, bf16, bf16)
MATMUL_SPLIT(matmul_split_bf16_f32, bf16, float)
MATMUL_SPLIT(matmul_split_f16, f16, f16)
MATMUL_SPLIT(matmul_split_f16_f32, f16, float)

// Two-pass matrix products, for products of few rows, as in decoding one token,
// where split-K has too few blocks and reads a transposed b across its rows.
//
// The first pass launches a block per DECODE_COLS adjacent output columns, chunk
// of CHUNK elements of k, and DECODE_ROWS rows of each batch matrix. The block
// copies its chunk of b into shared memory along whichever axis is contiguous,
// and its rows' chunk of a, then each thread sums its column's chunk in index
// order for each row, writing the sums to scratch, [batch][chunk][row][column].
// The second pass adds each output's chunk sums in chunk order from zero.
//
// Bit-identical to matmul_split_f32: the same chunk sums, added in the same
// order, with the exact zero split-K adds when the chunks are not a multiple of
// SLICES (see matmul_tiled).
#define DECODE_COLS 128u
#define DECODE_ROWS 16u

template <typename T>
__device__ void matmul_chunks(const T* a, const T* b, float* scratch, const View& va, const View& vb,
                              unsigned int m, unsigned int k, unsigned int n) {
    __shared__ float as[DECODE_ROWS * CHUNK];
    __shared__ float bs[CHUNK * (DECODE_COLS + 1)];
    unsigned int t = threadIdx.x, col0 = blockIdx.x * DECODE_COLS, c = blockIdx.y;
    unsigned int groups = (m + DECODE_ROWS - 1) / DECODE_ROWS;
    unsigned int batch = blockIdx.z / groups, row0 = blockIdx.z % groups * DECODE_ROWS;
    unsigned int rows = min(DECODE_ROWS, m - row0);
    unsigned int k0 = c * CHUNK, width = min(k - k0, unsigned(CHUNK));
    int pa = offset_of(va, batch * m * k);
    int pb = offset_of(vb, batch * k * n);
    int ra = stride_of(va, va.ndim - 2), sa = stride_of(va, va.ndim - 1);
    int sb = stride_of(vb, vb.ndim - 2), cb = stride_of(vb, vb.ndim - 1);
    for (unsigned int e = t; e < rows * CHUNK; e += DECODE_COLS) {
        unsigned int r = e / CHUNK, s = e % CHUNK;
        as[e] = s < width ? element(a, pa + int(row0 + r) * ra + int(k0 + s) * sa) : 0.0f;
    }
    for (unsigned int e = t; e < CHUNK * DECODE_COLS; e += DECODE_COLS) {
        unsigned int s = cb == 1 ? e / DECODE_COLS : e % CHUNK;
        unsigned int col = cb == 1 ? e % DECODE_COLS : e / CHUNK;
        bool inside = col0 + col < n && s < width;
        bs[s * (DECODE_COLS + 1) + col] = inside ? element(b, pb + int(k0 + s) * sb + int(col0 + col) * cb) : 0.0f;
    }
    __syncthreads();
    unsigned int col = col0 + t;
    if (col >= n) return;
    unsigned int chunks = (k + CHUNK - 1) / CHUNK;
    for (unsigned int r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (unsigned int s = 0; s < width; s++) {
            float product = as[r * CHUNK + s] * bs[s * (DECODE_COLS + 1) + t];
            acc = acc + product;
        }
        scratch[((batch * chunks + c) * m + row0 + r) * n + col] = acc;
    }
}

#define MATMUL_CHUNKS(name, T)                                                                         \
    extern "C" __global__ void name(const T* a, const T* b, float* scratch, View va, View vb,          \
                                    unsigned int m, unsigned int k, unsigned int n) {                  \
        matmul_chunks(a, b, scratch, va, vb, m, k, n);                                                 \
    }

MATMUL_CHUNKS(matmul_chunks_f32, float)
MATMUL_CHUNKS(matmul_chunks_bf16, bf16)
MATMUL_CHUNKS(matmul_chunks_f16, f16)

template <typename T, typename D>
__device__ void matmul_chunk_sums(const float* scratch, D* dst, const T* bias,
                                  unsigned int m, unsigned int k, unsigned int n, unsigned int total) {
    unsigned int i = thread_index();
    if (i >= total) return;
    unsigned int col = i % n, row = (i / n) % m, batch = i / (m * n);
    unsigned int chunks = (k + CHUNK - 1) / CHUNK;
    float sum = 0.0f;
    for (unsigned int c = 0; c < chunks; c++) sum = sum + scratch[((batch * chunks + c) * m + row) * n + col];
    float out = chunks % SLICES != 0 ? sum + 0.0f : sum;
    store(dst, i, with_bias(out, bias, col));
}

#define CHUNK_SUMS(name, T, D)                                                                         \
    extern "C" __global__ void name(const float* scratch, D* dst, const T* bias, unsigned int m,       \
                                    unsigned int k, unsigned int n, unsigned int total) {              \
        matmul_chunk_sums(scratch, dst, bias, m, k, n, total);                                         \
    }

CHUNK_SUMS(matmul_chunk_sums_f32, float, float)
CHUNK_SUMS(matmul_chunk_sums_bf16, bf16, bf16)
CHUNK_SUMS(matmul_chunk_sums_bf16_f32, bf16, float)
CHUNK_SUMS(matmul_chunk_sums_f16, f16, f16)
CHUNK_SUMS(matmul_chunk_sums_f16_f32, f16, float)

// Tiled matrix products, for when there are enough rows to share operands.
//
// A block owns a BM x BN block of outputs of one batch matrix, and each of its
// (BM / TM) x (BN / TN) threads a TM x TN patch, whose rows and columns are
// strided by the thread grid so that neighbouring threads read neighbouring
// memory. k is walked in tiles of BK, which divides CHUNK: the threads first copy
// a BM x BK tile of a and a BK x BN tile of b into shared memory, each element
// once, then every thread reads its operands from there.
//
// Bit-identical to matmul_split_f32, so the two can be chosen by speed alone:
// each output sums every chunk of CHUNK in index order from zero, and adds the
// chunk sums to its total in chunk order, never reading past k; it then adds the
// exact zero split-K adds for chunks past k when their number is not a multiple
// of SLICES, which turns a total of -0 into +0 as split-K does.
template <typename T, typename D, unsigned int BM, unsigned int BN, unsigned int BK, unsigned int TM, unsigned int TN>
__device__ void matmul_tiled(const T* a, const T* b, D* dst, const View& va, const View& vb,
                             const T* bias, unsigned int m, unsigned int k, unsigned int n) {
    constexpr unsigned int TX = BN / TN, TY = BM / TM, THREADS = TX * TY;
    // a's tile is stored k-major and b's row-major, each row padded by one, so
    // that the reads of the inner loop and most stores avoid bank conflicts.
    __shared__ float as[BK * (BM + 1)];
    __shared__ float bs[BK * (BN + 1)];
    unsigned int batch = blockIdx.z, row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    unsigned int t = threadIdx.y * TX + threadIdx.x;
    int pa = offset_of(va, batch * m * k);
    int pb = offset_of(vb, batch * k * n);
    int ra = stride_of(va, va.ndim - 2), sa = stride_of(va, va.ndim - 1);
    int sb = stride_of(vb, vb.ndim - 2), cb = stride_of(vb, vb.ndim - 1);
    float total[TM][TN];
    float partial[TM][TN];
    for (unsigned int i = 0; i < TM; i++) {
        for (unsigned int j = 0; j < TN; j++) {
            total[i][j] = 0.0f;
            partial[i][j] = 0.0f;
        }
    }
    for (unsigned int k0 = 0; k0 < k; k0 += BK) {
        unsigned int width = min(BK, k - k0);
        // Copies the tiles, walking whichever index is contiguous in memory
        // fastest across threads, and zero outside the matrices.
        for (unsigned int e = t; e < BM * BK; e += THREADS) {
            unsigned int r = sa == 1 ? e / BK : e % BM;
            unsigned int s = sa == 1 ? e % BK : e / BM;
            bool inside = row0 + r < m && s < width;
            as[s * (BM + 1) + r] = inside ? element(a, pa + int(row0 + r) * ra + int(k0 + s) * sa) : 0.0f;
        }
        for (unsigned int e = t; e < BK * BN; e += THREADS) {
            unsigned int s = cb == 1 ? e / BN : e % BK;
            unsigned int c = cb == 1 ? e % BN : e / BK;
            bool inside = col0 + c < n && s < width;
            bs[s * (BN + 1) + c] = inside ? element(b, pb + int(k0 + s) * sb + int(col0 + c) * cb) : 0.0f;
        }
        __syncthreads();
        for (unsigned int s = 0; s < width; s++) {
            float x[TM], y[TN];
            for (unsigned int i = 0; i < TM; i++) x[i] = as[s * (BM + 1) + threadIdx.y + i * TY];
            for (unsigned int j = 0; j < TN; j++) y[j] = bs[s * (BN + 1) + threadIdx.x + j * TX];
            for (unsigned int i = 0; i < TM; i++) {
                for (unsigned int j = 0; j < TN; j++) {
                    float product = x[i] * y[j];
                    partial[i][j] = partial[i][j] + product;
                }
            }
        }
        if ((k0 + BK) % CHUNK == 0 || k0 + BK >= k) {
            for (unsigned int i = 0; i < TM; i++) {
                for (unsigned int j = 0; j < TN; j++) {
                    total[i][j] = total[i][j] + partial[i][j];
                    partial[i][j] = 0.0f;
                }
            }
        }
        __syncthreads();
    }
    unsigned int chunks = (k + CHUNK - 1) / CHUNK;
    bool padded = chunks % SLICES != 0;
    // Unrolled, so that the patch stays in registers when rounding to a 16-bit
    // dst makes the loop body long.
#pragma unroll
    for (unsigned int i = 0; i < TM; i++) {
        unsigned int row = row0 + threadIdx.y + i * TY;
#pragma unroll
        for (unsigned int j = 0; j < TN; j++) {
            unsigned int col = col0 + threadIdx.x + j * TX;
            if (row < m && col < n) {
                unsigned int out = (batch * m + row) * n + col;
                float value = padded ? total[i][j] + 0.0f : total[i][j];
                store(dst, out, with_bias(value, bias, col));
            }
        }
    }
}

#define TILED(name, T, D, BM, BN, BK)                                                   \
    extern "C" __global__ void name(const T* a, const T* b, D* dst, View va, View vb,      \
                                    const T* bias, unsigned int m, unsigned int k, unsigned int n) { \
        matmul_tiled<T, D, BM, BN, BK, 4, 4>(a, b, dst, va, vb, bias, m, k, n);             \
    }

TILED(matmul_tiled_32x32_f32, float, float, 32, 32, 64)
TILED(matmul_tiled_64x64_f32, float, float, 64, 64, 32)
TILED(matmul_tiled_32x64_f32, float, float, 32, 64, 32)
TILED(matmul_tiled_32x32_bf16, bf16, bf16, 32, 32, 64)
TILED(matmul_tiled_64x64_bf16, bf16, bf16, 64, 64, 32)
TILED(matmul_tiled_32x64_bf16, bf16, bf16, 32, 64, 32)
TILED(matmul_tiled_32x32_bf16_f32, bf16, float, 32, 32, 64)
TILED(matmul_tiled_64x64_bf16_f32, bf16, float, 64, 64, 32)
TILED(matmul_tiled_32x64_bf16_f32, bf16, float, 32, 64, 32)
TILED(matmul_tiled_32x32_f16, f16, f16, 32, 32, 64)
TILED(matmul_tiled_64x64_f16, f16, f16, 64, 64, 32)
TILED(matmul_tiled_32x64_f16, f16, f16, 32, 64, 32)
TILED(matmul_tiled_32x32_f16_f32, f16, float, 32, 32, 64)
TILED(matmul_tiled_64x64_f16_f32, f16, float, 64, 64, 32)
TILED(matmul_tiled_32x64_f16_f32, f16, float, 32, 64, 32)

// Tiled products in two passes, for when there are too few blocks of outputs to
// fill the GPU, as in a weight's gradient, [m, k]·[k, n] with long k and small m
// and n.
//
// The first pass gives each block a BM x BN block of outputs of one batch
// matrix, as matmul_tiled does, and a run of `run` chunks of CHUNK along k. It
// sums each chunk as matmul_tiled does and writes the chunk sums to scratch,
// [batch][chunk][row][column]. The second pass, matmul_chunk_sums_f32, adds each
// output's chunk sums in chunk order from zero.
//
// Bit-identical to matmul_tiled, and so to matmul_split_f32: the same chunk
// sums, added in the same order, with the same exact zero add at the end.
template <typename T, unsigned int BM, unsigned int BN, unsigned int BK, unsigned int TM, unsigned int TN>
__device__ void matmul_tiled_chunks(const T* a, const T* b, float* scratch, const View& va, const View& vb,
                                    unsigned int m, unsigned int k, unsigned int n, unsigned int run) {
    constexpr unsigned int TX = BN / TN, TY = BM / TM, THREADS = TX * TY;
    __shared__ float as[BK * (BM + 1)];
    __shared__ float bs[BK * (BN + 1)];
    unsigned int chunks = (k + CHUNK - 1) / CHUNK, runs = (chunks + run - 1) / run;
    unsigned int batch = blockIdx.z / runs, first = blockIdx.z % runs * run;
    unsigned int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    unsigned int t = threadIdx.y * TX + threadIdx.x;
    int pa = offset_of(va, batch * m * k);
    int pb = offset_of(vb, batch * k * n);
    int ra = stride_of(va, va.ndim - 2), sa = stride_of(va, va.ndim - 1);
    int sb = stride_of(vb, vb.ndim - 2), cb = stride_of(vb, vb.ndim - 1);
    float partial[TM][TN];
    for (unsigned int i = 0; i < TM; i++) {
        for (unsigned int j = 0; j < TN; j++) partial[i][j] = 0.0f;
    }
    unsigned int stop = min(k, (first + run) * CHUNK);
    for (unsigned int k0 = first * CHUNK; k0 < stop; k0 += BK) {
        unsigned int width = min(BK, k - k0);
        for (unsigned int e = t; e < BM * BK; e += THREADS) {
            unsigned int r = sa == 1 ? e / BK : e % BM;
            unsigned int s = sa == 1 ? e % BK : e / BM;
            bool inside = row0 + r < m && s < width;
            as[s * (BM + 1) + r] = inside ? element(a, pa + int(row0 + r) * ra + int(k0 + s) * sa) : 0.0f;
        }
        for (unsigned int e = t; e < BK * BN; e += THREADS) {
            unsigned int s = cb == 1 ? e / BN : e % BK;
            unsigned int c = cb == 1 ? e % BN : e / BK;
            bool inside = col0 + c < n && s < width;
            bs[s * (BN + 1) + c] = inside ? element(b, pb + int(k0 + s) * sb + int(col0 + c) * cb) : 0.0f;
        }
        __syncthreads();
        for (unsigned int s = 0; s < width; s++) {
            float x[TM], y[TN];
            for (unsigned int i = 0; i < TM; i++) x[i] = as[s * (BM + 1) + threadIdx.y + i * TY];
            for (unsigned int j = 0; j < TN; j++) y[j] = bs[s * (BN + 1) + threadIdx.x + j * TX];
            for (unsigned int i = 0; i < TM; i++) {
                for (unsigned int j = 0; j < TN; j++) {
                    float product = x[i] * y[j];
                    partial[i][j] = partial[i][j] + product;
                }
            }
        }
        if ((k0 + BK) % CHUNK == 0 || k0 + BK >= k) {
            unsigned int c = k0 / CHUNK;
            for (unsigned int i = 0; i < TM; i++) {
                unsigned int row = row0 + threadIdx.y + i * TY;
                for (unsigned int j = 0; j < TN; j++) {
                    unsigned int col = col0 + threadIdx.x + j * TX;
                    if (row < m && col < n) scratch[((batch * chunks + c) * m + row) * n + col] = partial[i][j];
                    partial[i][j] = 0.0f;
                }
            }
        }
        __syncthreads();
    }
}

#define TILED_CHUNKS(name, T)                                                                          \
    extern "C" __global__ void name(const T* a, const T* b, float* scratch, View va, View vb,          \
                                    unsigned int m, unsigned int k, unsigned int n, unsigned int run) { \
        matmul_tiled_chunks<T, 64, 64, 32, 4, 4>(a, b, scratch, va, vb, m, k, n, run);                 \
    }

TILED_CHUNKS(matmul_tiled_chunks_64x64_f32, float)
TILED_CHUNKS(matmul_tiled_chunks_64x64_bf16, bf16)
TILED_CHUNKS(matmul_tiled_chunks_64x64_f16, f16)

// Fused row ops: one block per row along the last axis. Each pass folds the
// row's chunks of REDUCE_CHUNK at fixed offsets, a thread per chunk, and the
// first thread folds the chunk results in chunk order, as the reductions above
// do, so a row padded with -inf (softmax) keeps its bits. Each thread then
// rewrites only the chunks it wrote itself. A row lies along the last dimension,
// so its elements are found from its start by the last stride.
//
// Returns the maximum of row `base` of `n` elements of `a` through `v`.
template <typename T>
__device__ float row_max(const T* a, const View& v, unsigned int base, unsigned int n,
                         float* partial, float* shared, unsigned int t, unsigned int threads) {
    unsigned int chunks = (n + REDUCE_CHUNK - 1) / REDUCE_CHUNK;
    int start = offset_of(v, base);
    int stride = run_stride(v);
    float top = element(a, start);
    for (unsigned int first = 0; first < chunks; first += threads) {
        unsigned int c = first + t;
        if (c < chunks) {
            unsigned int stop = min(n, (c + 1) * REDUCE_CHUNK);
            float acc = element(a, start + int(c * REDUCE_CHUNK) * stride);
            for (unsigned int s = c * REDUCE_CHUNK + 1; s < stop; s++) {
                float x = element(a, start + int(s) * stride);
                acc = x > acc ? x : acc;
            }
            partial[t] = acc;
        }
        __syncthreads();
        if (t == 0) {
            unsigned int m = min(threads, chunks - first);
            for (unsigned int k = 0; k < m; k++) top = partial[k] > top ? partial[k] : top;
        }
        __syncthreads();
    }
    if (t == 0) *shared = top;
    __syncthreads();
    return *shared;
}

// Returns the sum of the partial sums each thread puts in `partial` for the
// chunks it owns, one pass of `threads` chunks at a time, in the order a Sum
// folds them: the chunks of each span of SPAN_CHUNKS in chunk order, then the
// span results in span order, so a row op's sums have a Sum's bits.
#define ROW_SUM(total, chunk_sum)                                                    \
    {                                                                                \
        unsigned int chunks = (n + REDUCE_CHUNK - 1) / REDUCE_CHUNK;                 \
        total = 0.0f;                                                                \
        float span_total = 0.0f;                                                     \
        for (unsigned int first = 0; first < chunks; first += threads) {             \
            unsigned int c = first + t;                                              \
            float acc = 0.0f;                                                        \
            if (c < chunks) {                                                        \
                unsigned int stop = min(n, (c + 1) * REDUCE_CHUNK);                  \
                for (unsigned int s = c * REDUCE_CHUNK; s < stop; s++) { chunk_sum } \
            }                                                                        \
            partial[t] = acc;                                                        \
            __syncthreads();                                                         \
            if (t == 0) {                                                            \
                unsigned int m = min(threads, chunks - first);                       \
                for (unsigned int k = 0; k < m; k++) {                               \
                    span_total = span_total + partial[k];                            \
                    unsigned int done = first + k + 1;                               \
                    if (done % SPAN_CHUNKS == 0 || done == chunks) {                 \
                        total = total + span_total;                                  \
                        span_total = 0.0f;                                           \
                    }                                                                \
                }                                                                    \
            }                                                                        \
            __syncthreads();                                                         \
        }                                                                            \
        if (t == 0) shared = total;                                                  \
        __syncthreads();                                                             \
        total = shared;                                                              \
    }

// Visits every element of the row, thread t taking elements t, t + threads and
// so on, so that a warp reads and writes neighbouring elements together. Each
// element's result depends only on its own inputs and the row's totals, so the
// order changes no bits. It follows a ROW_SUM, whose last barrier makes every
// thread's writes to the row visible to the others.
#define OWN_ELEMENTS(body) \
    for (unsigned int s = t; s < n; s += threads) { body }

// The forward row ops below read and write float, bf16 or f16 elements, as
// name_f32, name_bf16 and name_f16, and compute in float. Each element of a
// row is recomputed from the source after the row's totals, rather than kept
// in dst, so that its float value is rounded to dst's type only once.
template <typename T>
__device__ void softmax_rows(const T* a, T* dst, const View& v, unsigned int n) {
    __shared__ float partial[REDUCE_THREADS];
    __shared__ float shared;
    unsigned int row = blockIdx.x, t = threadIdx.x, threads = blockDim.x;
    unsigned int base = row * n;
    int start = offset_of(v, base);
    int stride = run_stride(v);
    float top = row_max(a, v, base, n, partial, &shared, t, threads);
    float total;
    ROW_SUM(total, float e = expf(element(a, start + int(s) * stride) - top); acc = acc + e;)
    OWN_ELEMENTS(float e = expf(element(a, start + int(s) * stride) - top); store(dst, base + s, e / total);)
}

#define SOFTMAX_KERNEL(name, kind, T)                                                    \
    extern "C" __global__ void name##_##kind(const T* a, T* dst, View v, unsigned int n) { \
        name##_rows(a, dst, v, n);                                                       \
    }

FOR_FLOATS(SOFTMAX_KERNEL, softmax)

// Returns element `s` of a row of `x · scale + mask`, from the row's starts and
// strides in `a` and `m`: the scale when `flags` has bit 1, the mask when it has
// bit 2, each operation its own statement, rounded as its own op would round it.
template <typename T>
__device__ float scaled_at(const T* a, int start, int stride, const T* m, int mstart, int mstride,
                           unsigned int s, float scale, unsigned int flags) {
    float x = element(a, start + int(s) * stride);
    if (flags & 1u) x = x * scale;
    if (flags & 2u) {
        float y = element(m, mstart + int(s) * mstride);
        x = x + y;
    }
    return x;
}

// Softmax of `x · scale + mask`, per row: the maximum, folded as row_max folds
// it; then the exponentials and their sum; then the division.
template <typename T>
__device__ void softmax_scaled_rows(const T* a, const T* m, T* dst, const View& v, const View& vm,
                                    unsigned int n, float scale, unsigned int flags) {
    __shared__ float partial[REDUCE_THREADS];
    __shared__ float shared;
    unsigned int row = blockIdx.x, t = threadIdx.x, threads = blockDim.x;
    unsigned int base = row * n;
    int start = offset_of(v, base), stride = run_stride(v);
    int mstart = offset_of(vm, base), mstride = run_stride(vm);
    unsigned int chunks = (n + REDUCE_CHUNK - 1) / REDUCE_CHUNK;
    float top = scaled_at(a, start, stride, m, mstart, mstride, 0, scale, flags);
    for (unsigned int first = 0; first < chunks; first += threads) {
        unsigned int c = first + t;
        if (c < chunks) {
            unsigned int stop = min(n, (c + 1) * REDUCE_CHUNK);
            float acc = scaled_at(a, start, stride, m, mstart, mstride, c * REDUCE_CHUNK, scale, flags);
            for (unsigned int s = c * REDUCE_CHUNK + 1; s < stop; s++) {
                float x = scaled_at(a, start, stride, m, mstart, mstride, s, scale, flags);
                acc = x > acc ? x : acc;
            }
            partial[t] = acc;
        }
        __syncthreads();
        if (t == 0) {
            unsigned int k_end = min(threads, chunks - first);
            for (unsigned int k = 0; k < k_end; k++) top = partial[k] > top ? partial[k] : top;
        }
        __syncthreads();
    }
    if (t == 0) shared = top;
    __syncthreads();
    top = shared;
    __syncthreads();
    float total;
    ROW_SUM(total, float e = expf(scaled_at(a, start, stride, m, mstart, mstride, s, scale, flags) - top); acc = acc + e;)
    OWN_ELEMENTS(float e = expf(scaled_at(a, start, stride, m, mstart, mstride, s, scale, flags) - top); store(dst, base + s, e / total);)
}

#define SOFTMAX_SCALED_KERNEL(name, kind, T)                                                       \
    extern "C" __global__ void name##_##kind(const T* a, const T* m, T* dst, View v, View vm,     \
                                             unsigned int n, float scale, unsigned int flags) {   \
        name##_rows(a, m, dst, v, vm, n, scale, flags);                                            \
    }

FOR_FLOATS(SOFTMAX_SCALED_KERNEL, softmax_scaled)

// The gradient of a softmax's input, per row: the sum of g · y, in chunk order
// as sum_f32 adds; then y · (g - sum), times the scale when `flags` has bit 1.
extern "C" __global__ void softmax_grad_f32(const float* g, const float* y, float* dst, View vg, View vy,
                                            unsigned int n, float scale, unsigned int flags) {
    __shared__ float partial[REDUCE_THREADS];
    __shared__ float shared;
    unsigned int row = blockIdx.x, t = threadIdx.x, threads = blockDim.x;
    unsigned int base = row * n;
    int gstart = offset_of(vg, base), gstride = run_stride(vg);
    int ystart = offset_of(vy, base), ystride = run_stride(vy);
    float total;
    ROW_SUM(total, float p = g[gstart + int(s) * gstride] * y[ystart + int(s) * ystride]; acc = acc + p;)
    OWN_ELEMENTS(
        float d = g[gstart + int(s) * gstride] - total;
        float o = y[ystart + int(s) * ystride] * d;
        if (flags & 1u) o = o * scale;
        dst[base + s] = o;)
}

// The gradient of a log-softmax's input, per row: the sum of g, in chunk order
// as sum_f32 adds; then g - exp(y) · sum. `scale` and `flags` are unused, so
// it launches as softmax_grad_f32 does.
extern "C" __global__ void log_softmax_grad_f32(const float* g, const float* y, float* dst, View vg, View vy,
                                                unsigned int n, float scale, unsigned int flags) {
    __shared__ float partial[REDUCE_THREADS];
    __shared__ float shared;
    unsigned int row = blockIdx.x, t = threadIdx.x, threads = blockDim.x;
    unsigned int base = row * n;
    int gstart = offset_of(vg, base), gstride = run_stride(vg);
    int ystart = offset_of(vy, base), ystride = run_stride(vy);
    float total;
    ROW_SUM(total, acc = acc + g[gstart + int(s) * gstride];)
    OWN_ELEMENTS(
        float e = expf(y[ystart + int(s) * ystride]);
        float p = e * total;
        dst[base + s] = g[gstart + int(s) * gstride] - p;)
}

template <typename T>
__device__ void log_softmax_rows(const T* a, T* dst, const View& v, unsigned int n) {
    __shared__ float partial[REDUCE_THREADS];
    __shared__ float shared;
    unsigned int row = blockIdx.x, t = threadIdx.x, threads = blockDim.x;
    unsigned int base = row * n;
    int start = offset_of(v, base);
    int stride = run_stride(v);
    float top = row_max(a, v, base, n, partial, &shared, t, threads);
    float total;
    ROW_SUM(total, float shifted = element(a, start + int(s) * stride) - top; acc = acc + expf(shifted);)
    float log_total = logf(total);
    OWN_ELEMENTS(float shifted = element(a, start + int(s) * stride) - top; store(dst, base + s, shifted - log_total);)
}

FOR_FLOATS(SOFTMAX_KERNEL, log_softmax)

// Cross-entropy of each row of `n` scores against its class, a block per row:
// -((x[id] - max) - log(sum)), with the maximum and the sum of exp(x - max)
// folded as log_softmax_rows folds them, so it is log_softmax's entry negated,
// bit for bit; -0 for an ignored row. A class out of range is reported.
extern "C" __global__ void cross_entropy_f32(const float* a, const int* ids, float* dst, int* errors, View v,
                                             View vi, unsigned int n, int ignoring, int ignore) {
    __shared__ float partial[REDUCE_THREADS];
    __shared__ float shared;
    unsigned int row = blockIdx.x, t = threadIdx.x, threads = blockDim.x;
    int id = ids[offset_of(vi, row)];
    if (ignoring && id == ignore) {
        if (t == 0) dst[row] = -0.0f;
        return;
    }
    if (id < 0 || id >= int(n)) {
        if (t == 0) {
            report(errors, id, int(n));
            dst[row] = 0.0f;
        }
        return;
    }
    unsigned int base = row * n;
    int start = offset_of(v, base), stride = run_stride(v);
    float top = row_max(a, v, base, n, partial, &shared, t, threads);
    float total;
    ROW_SUM(total, float shifted = a[start + int(s) * stride] - top; acc = acc + expf(shifted);)
    if (t == 0) {
        float log_total = logf(total);
        float shifted = a[start + id * stride] - top;
        float y = shifted - log_total;
        dst[row] = -y;
    }
}

// The gradient of cross_entropy_f32's scores, a block per row: what
// log_softmax_grad_f32 writes for the row place_f32 makes of -g, 0 + -g at the
// class and 0 elsewhere, summed as it sums g, with y recomputed as
// log_softmax_rows computes it. An ignored row, or one whose class is out of
// range, is zero.
extern "C" __global__ void cross_entropy_grad_f32(const float* g, const float* a, const int* ids, float* dst, int* errors,
                                                  View vg, View v, View vi, unsigned int n, int ignoring, int ignore) {
    __shared__ float partial[REDUCE_THREADS];
    __shared__ float shared;
    unsigned int row = blockIdx.x, t = threadIdx.x, threads = blockDim.x;
    unsigned int base = row * n;
    int id = ids[offset_of(vi, row)];
    bool ignored = ignoring && id == ignore;
    if (ignored || id < 0 || id >= int(n)) {
        if (!ignored && t == 0) report(errors, id, int(n));
        OWN_ELEMENTS(dst[base + s] = 0.0f;)
        return;
    }
    int start = offset_of(v, base), stride = run_stride(v);
    float top = row_max(a, v, base, n, partial, &shared, t, threads);
    float total;
    ROW_SUM(total, float shifted = a[start + int(s) * stride] - top; acc = acc + expf(shifted);)
    float log_total = logf(total);
    float placed = 0.0f + -g[offset_of(vg, row)];
    float gsum;
    ROW_SUM(gsum, acc = acc + (int(s) == id ? placed : 0.0f);)
    OWN_ELEMENTS(
        float shifted = a[start + int(s) * stride] - top;
        float y = shifted - log_total;
        float e = expf(y);
        float p = e * gsum;
        dst[base + s] = (int(s) == id ? placed : 0.0f) - p;)
}

// Layer norm's gradients, per row, with the bits of the composite of primitives:
// mean = Σx / n, centred = x - mean, σ = sqrt(Σcentred² / n + epsilon) and
// x̂ = centred / σ, each sum in chunk order as sum_f32 adds. When `with_g` is 0,
// the row of x̂; otherwise, with ĝ = g · w, ((ĝ - Σĝ / n) - x̂ · Σ(ĝ · x̂) / n) / σ.
extern "C" __global__ void layernorm_grad_f32(const float* g, const float* x, const float* w, float* dst,
                                              View vg, View vx, View vw, unsigned int n, float epsilon,
                                              unsigned int with_g) {
    __shared__ float partial[REDUCE_THREADS];
    __shared__ float shared;
    unsigned int row = blockIdx.x, t = threadIdx.x, threads = blockDim.x;
    unsigned int base = row * n;
    int xstart = offset_of(vx, base), xstride = run_stride(vx);
    int gstart = offset_of(vg, base), gstride = run_stride(vg);
    int wstart = offset_of(vw, base), wstride = run_stride(vw);
    float count = float(n);
    float total;
    ROW_SUM(total, acc = acc + x[xstart + int(s) * xstride];)
    float mean = total / count;
    float squares;
    ROW_SUM(squares, float c = x[xstart + int(s) * xstride] - mean; float p = c * c; acc = acc + p;)
    float variance = squares / count;
    float shifted = variance + epsilon;
    float std = sqrtf(shifted);
    if (!with_g) {
        OWN_ELEMENTS(float c = x[xstart + int(s) * xstride] - mean; dst[base + s] = c / std;)
        return;
    }
    float scaled_total;
    ROW_SUM(scaled_total, float sc = g[gstart + int(s) * gstride] * w[wstart + int(s) * wstride]; acc = acc + sc;)
    float scaled_mean = scaled_total / count;
    float product_total;
    ROW_SUM(product_total,
            float c = x[xstart + int(s) * xstride] - mean; float xh = c / std;
            float sc = g[gstart + int(s) * gstride] * w[wstart + int(s) * wstride];
            float p = sc * xh; acc = acc + p;)
    float product_mean = product_total / count;
    OWN_ELEMENTS(
        float c = x[xstart + int(s) * xstride] - mean; float xh = c / std;
        float sc = g[gstart + int(s) * gstride] * w[wstart + int(s) * wstride];
        float t1 = sc - scaled_mean; float t2 = xh * product_mean; float t3 = t1 - t2;
        dst[base + s] = t3 / std;)
}

template <typename T>
__device__ void layernorm_rows(const T* a, const T* w, const T* b, T* dst, const View& v, const View& vw,
                               const View& vb, unsigned int n, float epsilon) {
    __shared__ float partial[REDUCE_THREADS];
    __shared__ float shared;
    unsigned int row = blockIdx.x, t = threadIdx.x, threads = blockDim.x;
    unsigned int base = row * n;
    int start = offset_of(v, base);
    int stride = run_stride(v);
    int wstart = offset_of(vw, base);
    int bstart = offset_of(vb, base);
    float count = float(n);
    float total;
    ROW_SUM(total, acc = acc + element(a, start + int(s) * stride);)
    float mean = total / count;
    float squares;
    ROW_SUM(squares, float centred = element(a, start + int(s) * stride) - mean; float sq = centred * centred; acc = acc + sq;)
    float variance = squares / count;
    float deviation = sqrtf(variance + epsilon);
    OWN_ELEMENTS(
        float centred = element(a, start + int(s) * stride) - mean;
        float scaled = centred / deviation;
        float weighted = scaled * element(w, wstart + int(s) * run_stride(vw));
        store(dst, base + s, weighted + element(b, bstart + int(s) * run_stride(vb)));)
}

#define LAYERNORM_KERNEL(name, kind, T)                                                             \
    extern "C" __global__ void name##_##kind(const T* a, const T* w, const T* b, T* dst, View v,   \
                                             View vw, View vb, unsigned int n, float epsilon) {    \
        name##_rows(a, w, b, dst, v, vw, vb, n, epsilon);                                           \
    }

FOR_FLOATS(LAYERNORM_KERNEL, layernorm)

// Root-mean-square normalisation of each row: one block per row of a power of
// two threads, at most NORM_THREADS. Thread t adds the squares of elements t,
// t + threads and so on, so that a warp reads neighbouring elements together;
// the threads' sums are then added in a tree, each element divided by
// √(Σx²/n + ε) and scaled by the weight.
template <typename T>
__device__ void rmsnorm_rows(const T* a, const T* w, T* dst, const View& v, const View& vw,
                             unsigned int n, float epsilon, unsigned int weighted) {
    __shared__ float partial[NORM_THREADS];
    unsigned int row = blockIdx.x, t = threadIdx.x, threads = blockDim.x;
    unsigned int base = row * n;
    int start = offset_of(v, base);
    int stride = run_stride(v);
    int wstart = offset_of(vw, base);
    int wstride = run_stride(vw);
    float acc = 0.0f;
    for (unsigned int s = t; s < n; s += threads) {
        float x = element(a, start + int(s) * stride);
        float sq = x * x;
        acc = acc + sq;
    }
    partial[t] = acc;
    __syncthreads();
    for (unsigned int width = threads / 2; width > 0; width /= 2) {
        if (t < width) partial[t] = partial[t] + partial[t + width];
        __syncthreads();
    }
    float root = sqrtf(partial[0] / float(n) + epsilon);
    for (unsigned int s = t; s < n; s += threads) {
        float scaled = element(a, start + int(s) * stride) / root;
        store(dst, base + s, weighted ? scaled * element(w, wstart + int(s) * wstride) : scaled);
    }
}

#define RMSNORM_KERNEL(name, kind, T)                                                              \
    extern "C" __global__ void name##_##kind(const T* a, const T* w, T* dst, View v, View vw,     \
                                             unsigned int n, float epsilon, unsigned int weighted) { \
        name##_rows(a, w, dst, v, vw, n, epsilon, weighted);                                       \
    }

FOR_FLOATS(RMSNORM_KERNEL, rmsnorm)

// -infinity, as a causal mask holds it for the positions a query may not see.
#define NEGATIVE_INFINITY __int_as_float((int)0xff800000u)

// One query row of attention, as attention_f32 describes, by the block that
// calls it: the query at pq, stride sq; the keys from pk, a position apart by
// tk and a column by sk; the values likewise from pv by tv and sv. masked is
// 0 for no mask, 1 to add m at pm, a position apart by sm, and 2 to add 0 up
// to position limit and -infinity after it, the values a causal mask holds.
// Writes the row's out_width outputs from dst[at].
template <typename T>
__device__ void attend_query(const T* q, const T* k, const T* v, const T* m, T* dst,
                                    float* scores, float* partial, float* sums, int pq, int sq, int pk, int tk, int sk,
                                    int pv, int tv, int sv, int pm, int sm, unsigned int masked, int limit,
                                    unsigned int positions, unsigned int width, unsigned int out_width, float scale,
                                    unsigned int at, unsigned int t, unsigned int threads) {
    float top = -3.402823466e38f;
    for (unsigned int p = t; p < positions; p += threads) {
        int row = pk + int(p) * tk;
        float dot = 0.0f;
        for (unsigned int c = 0; c * CHUNK < width; c++) {
            float acc = 0.0f;
            unsigned int stop = min(width, (c + 1) * CHUNK);
            for (unsigned int d = c * CHUNK; d < stop; d++) {
                float product = element(q, pq + int(d) * sq) * element(k, row + int(d) * sk);
                acc = acc + product;
            }
            dot = dot + acc;
        }
        float x = dot * scale;
        if (masked == 1) x = x + element(m, pm + int(p) * sm);
        else if (masked == 2) x = x + (int(p) <= limit ? 0.0f : NEGATIVE_INFINITY);
        scores[p] = x;
        top = x > top ? x : top;
    }
    partial[t] = top;
    __syncthreads();
    for (unsigned int half_count = threads / 2; half_count > 0; half_count /= 2) {
        if (t < half_count) partial[t] = partial[t + half_count] > partial[t] ? partial[t + half_count] : partial[t];
        __syncthreads();
    }
    top = partial[0];
    __syncthreads();
    unsigned int chunks = (positions + REDUCE_CHUNK - 1) / REDUCE_CHUNK;
    for (unsigned int c = t; c < chunks; c += threads) {
        float acc = 0.0f;
        unsigned int stop = min(positions, (c + 1) * REDUCE_CHUNK);
        for (unsigned int p = c * REDUCE_CHUNK; p < stop; p++) {
            float e = expf(scores[p] - top);
            scores[p] = e;
            acc = acc + e;
        }
        sums[c] = acc;
    }
    __syncthreads();
    if (t == 0) {
        float total = 0.0f;
        for (unsigned int c = 0; c < chunks; c++) total = total + sums[c];
        partial[0] = total;
    }
    __syncthreads();
    float total = partial[0];
    __syncthreads();
    for (unsigned int p = t; p < positions; p += threads) scores[p] = scores[p] / total;
    __syncthreads();
    unsigned int lanes = threads / out_width, col = t % out_width, slot = t / out_width;
    unsigned int spans = (positions + CHUNK - 1) / CHUNK;
    float out = 0.0f;
    for (unsigned int first = 0; first < spans; first += lanes) {
        unsigned int c = first + slot;
        float acc = 0.0f;
        if (slot < lanes && c < spans) {
            unsigned int stop = min(positions, (c + 1) * CHUNK);
            for (unsigned int p = c * CHUNK; p < stop; p++) {
                float product = scores[p] * element(v, pv + int(p) * tv + int(col) * sv);
                acc = acc + product;
            }
        }
        partial[t] = acc;
        __syncthreads();
        if (slot == 0) {
            for (unsigned int j = 0; j < lanes && first + j < spans; j++) out = out + partial[j * out_width + col];
        }
        __syncthreads();
    }
    if (slot == 0) store(dst, at + col, out);
}

// Attention for a few query rows: one block per query row of a head, of
// at most ATTENTION_THREADS threads, adding in the orders the composite's kernels add
// in, so that it has their bits. Thread t scores positions t, t + threads and
// so on, `q · k · scale + mask`, the dot product in chunks of CHUNK as the
// matmul kernels sum, into shared memory. The block finds the scores' maximum;
// threads take the exponentials in chunks of REDUCE_CHUNK, which one thread
// adds in chunk order, as the softmax kernels do; each score becomes its
// exponential over the sum. Then the threads take the output columns, each
// `threads / out_width` threads to a column taking a chunk of CHUNK positions
// at a time, and the column's first thread adds the chunks' sums of
// `weight · v` in chunk order. q is `[items, width]` and k and v `[heads,
// positions, width]` through their views, items = heads × rows; each head's
// keys and values are found once and stepped through by their views' strides.
// At most ATTENTION_POSITIONS positions and ATTENTION_THREADS output columns.
template <typename T>
__device__ void attention_rows(const T* q, const T* k, const T* v, const T* m, T* dst, const View& vq,
                               const View& vk, const View& vv, const View& vm, unsigned int rows,
                               unsigned int positions, unsigned int width, unsigned int out_width,
                               float scale, unsigned int masked) {
    __shared__ float scores[ATTENTION_POSITIONS];
    __shared__ float partial[ATTENTION_THREADS];
    __shared__ float sums[ATTENTION_POSITIONS / REDUCE_CHUNK];
    unsigned int item = blockIdx.x, head = item / rows, t = threadIdx.x, threads = blockDim.x;
    int pq = offset_of(vq, int(item * width)), sq = run_stride(vq);
    int sk = run_stride(vk), sv = run_stride(vv), sm = masked ? run_stride(vm) : 0;
    int pm = masked ? offset_of(vm, int(item * positions)) : 0;
    int pk = offset_of(vk, int(head * positions * width)), tk = stride_of(vk, vk.ndim - 2);
    int pv = offset_of(vv, int(head * positions * out_width)), tv = stride_of(vv, vv.ndim - 2);
    attend_query(q, k, v, m, dst, scores, partial, sums, pq, sq, pk, tk, sk, pv, tv, sv, pm, sm, masked ? 1 : 0, 0,
                 positions, width, out_width, scale, item * out_width, t, threads);
}

#define ATTENTION_KERNEL(name, kind, T)                                                                  \
    extern "C" __global__ void name##_##kind(const T* q, const T* k, const T* v, const T* m, T* dst,     \
                                             View vq, View vk, View vv, View vm, unsigned int rows,      \
                                             unsigned int positions, unsigned int width,                 \
                                             unsigned int out_width, float scale, unsigned int masked) { \
        name##_rows(q, k, v, m, dst, vq, vk, vv, vm, rows, positions, width, out_width, scale, masked);  \
    }

FOR_FLOATS(ATTENTION_KERNEL, attention)

// Attention for the new positions of many sequences packed together, each
// attending to its own row of a shared cache: one block per query of a head,
// computed as attention_f32 computes it, so with its bits. q is `[tokens,
// heads, width]`, k and v `[rows, kv_heads, capacity, width]`, and token t's
// entries of table, t * 3 on, are its row, the last position it may see and
// the positions its row holds. dst is `[tokens, heads, out_width]`.
template <typename T>
__device__ void attention_ragged_rows(const T* q, const T* k, const T* v, const int* table, T* dst,
                                      const View& vq, const View& vk, const View& vv, const View& vt,
                                      unsigned int heads, unsigned int kv_heads, unsigned int capacity,
                                      unsigned int width, unsigned int out_width, float scale) {
    __shared__ float scores[ATTENTION_POSITIONS];
    __shared__ float partial[ATTENTION_THREADS];
    __shared__ float sums[ATTENTION_POSITIONS / REDUCE_CHUNK];
    unsigned int item = blockIdx.x, t = threadIdx.x, threads = blockDim.x;
    unsigned int token = item / heads, head = item % heads, kv_head = head / (heads / kv_heads);
    int row = table[offset_of(vt, int(token * 3))], limit = table[offset_of(vt, int(token * 3 + 1))];
    unsigned int positions = (unsigned int)table[offset_of(vt, int(token * 3 + 2))];
    int pq = offset_of(vq, int(item * width)), sq = run_stride(vq);
    int pk = offset_of(vk, int(((unsigned int)row * kv_heads + kv_head) * capacity * width)), tk = stride_of(vk, vk.ndim - 2);
    int pv = offset_of(vv, int(((unsigned int)row * kv_heads + kv_head) * capacity * out_width)), tv = stride_of(vv, vv.ndim - 2);
    attend_query(q, k, v, q, dst, scores, partial, sums, pq, sq, pk, tk, run_stride(vk), pv, tv, run_stride(vv), 0, 0, 2,
                 limit, positions, width, out_width, scale, item * out_width, t, threads);
}

#define ATTENTION_RAGGED_KERNEL(name, kind, T)                                                           \
    extern "C" __global__ void name##_##kind(const T* q, const T* k, const T* v, const int* table,       \
                                             T* dst, View vq, View vk, View vv, View vt,                  \
                                             unsigned int heads, unsigned int kv_heads,                  \
                                             unsigned int capacity, unsigned int width,                  \
                                             unsigned int out_width, float scale) {                      \
        name##_rows(q, k, v, table, dst, vq, vk, vv, vt, heads, kv_heads, capacity, width, out_width, scale); \
    }

FOR_FLOATS(ATTENTION_RAGGED_KERNEL, attention_ragged)

// Rotary embeddings: one thread per element, `x · cos + rotate_half(x) · sin`,
// where rotate_half(x) at a column of the first half is the element half a
// row on, times -1, and at one of the second half the element half a row back.
template <typename T>
__device__ void rope_of(const T* a, const T* c, const T* sn, T* dst, const View& va, const View& vc,
                        const View& vs, unsigned int n, unsigned int count) {
    unsigned int i = thread_index();
    if (i >= count) return;
    unsigned int col = i % n, middle = n / 2;
    float partner = element(a, offset_of(va, col < middle ? i + middle : i - middle));
    float rotated = col < middle ? partner * -1.0f : partner;
    float first = element(a, offset_of(va, i)) * element(c, offset_of(vc, i));
    float second = rotated * element(sn, offset_of(vs, i));
    store(dst, i, first + second);
}

#define ROPE_KERNEL(name, kind, T)                                                                 \
    extern "C" __global__ void name##_##kind(const T* a, const T* c, const T* sn, T* dst, View va, \
                                             View vc, View vs, unsigned int n, unsigned int count) { \
        name##_of(a, c, sn, dst, va, vc, vs, n, count);                                            \
    }

FOR_FLOATS(ROPE_KERNEL, rope)

// Band attention (see Op::BandStats): queries attend to the keys of their
// bands, adding in the orders the composite's kernels add in, so with their
// bits. A block takes BAND_ROWS query rows of one batch matrix, or BAND_KEYS
// keys for the key and value gradients, and sweeps the keys (or rows) of its
// rows' bands in tiles of BAND_KEYS, a REDUCE_CHUNK each, held in shared
// memory with each row padded to BAND_PAD floats. Every score is the matmul's
// dot product in chunks of CHUNK, times the scale, plus 0, as the masked
// softmax rounds it. Products over keys or rows add each CHUNK alone and the
// chunks' sums in order, as the matmul kernels do; sums over a row add each
// REDUCE_CHUNK alone and the chunks' sums in spans of SPAN_CHUNKS, as
// ROW_SUM does. Keys outside a band would add only zeros, so tiles outside
// every band of a block are skipped. Widths are at most BAND_WIDTH.
#define BAND_ROWS 32
#define BAND_KEYS 16
#define BAND_WIDTH 128
#define BAND_PAD (BAND_WIDTH + 1)
#define BAND_SCORES (BAND_KEYS + 1)
#define BAND_THREADS 256

// A batch matrix of a source, `[count, width]`: element (i, d) is at
// base + i * row + d * col.
struct BandMatrix {
    int base, row, col;
};

__device__ BandMatrix band_matrix(const View& v, unsigned int batch, unsigned int count, unsigned int width) {
    BandMatrix m;
    m.base = offset_of(v, int(batch * count * width));
    m.row = stride_of(v, v.ndim - 2);
    m.col = stride_of(v, v.ndim - 1);
    return m;
}

// Copies rows start to start + count of m into tile, zero from row limit on.
__device__ void band_load(float* tile, const float* src, BandMatrix m, unsigned int start, unsigned int count,
                          unsigned int limit, unsigned int width, unsigned int t) {
    for (unsigned int s = t; s < count * width; s += BAND_THREADS) {
        unsigned int i = s / width, d = s % width;
        tile[i * BAND_PAD + d] = start + i < limit ? src[m.base + int(start + i) * m.row + int(d) * m.col] : 0.0f;
    }
}

// Writes the first and last key each of count rows from r0 sees, as
// AttentionBand#keys finds them, and an empty band past the last row.
__device__ void band_rows(int* firsts, int* lasts, unsigned int r0, unsigned int count, unsigned int rows,
                          unsigned int positions, unsigned int length, int window, unsigned int t) {
    if (t >= count) return;
    unsigned int row = r0 + t;
    if (row >= rows) {
        firsts[t] = 1;
        lasts[t] = 0;
        return;
    }
    int last = int(positions - length + row % length);
    lasts[t] = last;
    firsts[t] = window < 0 ? 0 : max(0, last - window);
}

__device__ bool band_sees(const int* firsts, const int* lasts, unsigned int i, int key) {
    return firsts[i] <= key && key <= lasts[i];
}

// The dot product of two rows, in chunks of CHUNK as the matmul kernels add.
__device__ float band_dot(const float* x, const float* y, unsigned int width) {
    float dot = 0.0f;
    for (unsigned int c = 0; c * CHUNK < width; c++) {
        float acc = 0.0f;
        unsigned int stop = min(width, (c + 1) * CHUNK);
        for (unsigned int d = c * CHUNK; d < stop; d++) {
            float product = x[d] * y[d];
            acc = acc + product;
        }
        dot = dot + acc;
    }
    return dot;
}

// Scores count rows of qs against the BAND_KEYS keys of ks.
__device__ void band_scores(const float* qs, const float* ks, float* scores, unsigned int count, unsigned int width,
                            float scale, unsigned int t) {
    for (unsigned int s = t; s < count * BAND_KEYS; s += BAND_THREADS) {
        unsigned int i = s / BAND_KEYS, j = s % BAND_KEYS;
        float x = band_dot(qs + i * BAND_PAD, ks + j * BAND_PAD, width) * scale;
        scores[i * BAND_SCORES + j] = x + 0.0f;
    }
}

// Turns scores into softmax weights, exp(x - top) / total, and those of
// keys a row does not see into 0.
__device__ void band_weights(float* scores, const float* tops, const float* totals, const int* firsts,
                             const int* lasts, unsigned int count, int k0, unsigned int t) {
    for (unsigned int s = t; s < count * BAND_KEYS; s += BAND_THREADS) {
        unsigned int i = s / BAND_KEYS, j = s % BAND_KEYS;
        float e = expf(scores[i * BAND_SCORES + j] - tops[i]);
        scores[i * BAND_SCORES + j] = band_sees(firsts, lasts, i, k0 + int(j)) ? e / totals[i] : 0.0f;
    }
}

// Replaces each weight in ws with its share of its row's Σ (g · v) · w: the
// dot product of the row's queries' gradient in gs with the key's values in
// vs, as softmax_grad_f32's input is added, times the weight; 0 for keys the
// row does not see. Each thread rewrites the weights band_weights gave it.
__device__ void band_row_products(float* ws, const float* gs, const float* vs, const int* firsts, const int* lasts,
                                  unsigned int count, int k0, unsigned int out_width, unsigned int t) {
    for (unsigned int s = t; s < count * BAND_KEYS; s += BAND_THREADS) {
        unsigned int i = s / BAND_KEYS, j = s % BAND_KEYS;
        float dw = band_dot(gs + i * BAND_PAD, vs + j * BAND_PAD, out_width);
        float p = dw * ws[i * BAND_SCORES + j];
        ws[i * BAND_SCORES + j] = band_sees(firsts, lasts, i, k0 + int(j)) ? p : 0.0f;
    }
}

// The first and last key any of count rows sees.
__device__ void band_extent(const int* firsts, const int* lasts, unsigned int count, int* lo, int* hi) {
    *lo = 0x7fffffff;
    *hi = -1;
    for (unsigned int i = 0; i < count; i++) {
        if (firsts[i] > lasts[i]) continue;
        *lo = min(*lo, firsts[i]);
        *hi = max(*hi, lasts[i]);
    }
}

// Reads each row's maximum and total from the stats, `[..., rows, 2]`.
__device__ void band_read_stats(float* tops, float* totals, const float* stats, View vs, unsigned int batch,
                                unsigned int r0, unsigned int rows, unsigned int t) {
    if (t >= BAND_ROWS) return;
    unsigned int row = min(r0 + t, rows - 1);
    tops[t] = stats[offset_of(vs, int(2 * (batch * rows + row)))];
    totals[t] = stats[offset_of(vs, int(2 * (batch * rows + row) + 1))];
}

// Adds a REDUCE_CHUNK's sum to a row's running total as ROW_SUM does, closing
// a span after every SPAN_CHUNKS chunks.
__device__ void band_fold(float* total, float* span_total, float chunk, int k0) {
    *span_total = *span_total + chunk;
    if ((unsigned int)(k0 / REDUCE_CHUNK + 1) % SPAN_CHUNKS == 0) {
        *total = *total + *span_total;
        *span_total = 0.0f;
    }
}

// Every band kernel takes the same arguments: the sources q, k, v, the stats,
// g and the rows' sums, as many as its op has (the rest stand in as q), their
// views, and the sizes.

// The common start of the kernels over query rows: the block's batch and
// first row, its rows' queries in qs and their bands.
#define BAND_QUERY_BLOCK                                                       \
    unsigned int t = threadIdx.x, tiles = (rows + BAND_ROWS - 1) / BAND_ROWS;  \
    unsigned int batch = blockIdx.x / tiles, r0 = blockIdx.x % tiles * BAND_ROWS; \
    BandMatrix mq = band_matrix(vq, batch, rows, width);                       \
    BandMatrix mk = band_matrix(vk, batch, positions, width);                  \
    band_load(qs, q, mq, r0, BAND_ROWS, rows, width, t);                       \
    band_rows(firsts, lasts, r0, BAND_ROWS, rows, positions, length, window, t);

// Each query row's maximum score over its band and the sum of exp(x - max),
// `[..., rows, 2]`: one sweep for the maximum, one for the sum. Thread t < BAND_ROWS
// keeps row t's.
extern "C" __global__ void band_stats_f32(const float* q, const float* k, const float* v, const float* stats,
                                  const float* g, const float* sums, float* dst, View vq, View vk, View vv, View vs,
                                  View vg, View vd, unsigned int rows, unsigned int positions, unsigned int width,
                                  unsigned int out_width, unsigned int length, int window, float scale) {
    __shared__ float qs[BAND_ROWS * BAND_PAD];
    __shared__ float ks[BAND_KEYS * BAND_PAD];
    __shared__ float scores[BAND_ROWS * BAND_SCORES];
    __shared__ int firsts[BAND_ROWS], lasts[BAND_ROWS];
    BAND_QUERY_BLOCK
    __syncthreads();
    int lo, hi;
    band_extent(firsts, lasts, BAND_ROWS, &lo, &hi);
    float top = NEGATIVE_INFINITY, total = 0.0f, span_total = 0.0f;
    for (unsigned int sweep = 0; sweep < 2; sweep++) {
        for (int k0 = lo / BAND_KEYS * BAND_KEYS; k0 <= hi; k0 += BAND_KEYS) {
            band_load(ks, k, mk, k0, BAND_KEYS, positions, width, t);
            __syncthreads();
            band_scores(qs, ks, scores, BAND_ROWS, width, scale, t);
            __syncthreads();
            if (t < BAND_ROWS) {
                float acc = 0.0f;
                for (unsigned int j = 0; j < BAND_KEYS; j++) {
                    if (!band_sees(firsts, lasts, t, k0 + int(j))) continue;
                    float x = scores[t * BAND_SCORES + j];
                    if (sweep == 0) {
                        top = x > top ? x : top;
                    } else {
                        float e = expf(x - top);
                        acc = acc + e;
                    }
                }
                if (sweep == 1) band_fold(&total, &span_total, acc, k0);
            }
            __syncthreads();
        }
    }
    if (t < BAND_ROWS && r0 + t < rows) {
        total = total + span_total;
        dst[2 * (batch * rows + r0 + t)] = top;
        dst[2 * (batch * rows + r0 + t) + 1] = total;
    }
}

// Band attention's output: per key tile, the weights, then each output's
// share of `Σ w · v`, kept per chunk of CHUNK keys and added to the output's
// total in chunk order. Thread t takes row t / 8 and columns t % 8, t % 8 + 8
// and so on.
extern "C" __global__ void band_attention_f32(const float* q, const float* k, const float* v, const float* stats,
                                  const float* g, const float* sums, float* dst, View vq, View vk, View vv, View vs,
                                  View vg, View vd, unsigned int rows, unsigned int positions, unsigned int width,
                                  unsigned int out_width, unsigned int length, int window, float scale) {
    __shared__ float qs[BAND_ROWS * BAND_PAD];
    __shared__ float kvs[BAND_KEYS * BAND_PAD];
    __shared__ float ws[BAND_ROWS * BAND_SCORES];
    __shared__ float tops[BAND_ROWS], totals[BAND_ROWS];
    __shared__ int firsts[BAND_ROWS], lasts[BAND_ROWS];
    BAND_QUERY_BLOCK
    BandMatrix mv = band_matrix(vv, batch, positions, out_width);
    band_read_stats(tops, totals, stats, vs, batch, r0, rows, t);
    __syncthreads();
    int lo, hi;
    band_extent(firsts, lasts, BAND_ROWS, &lo, &hi);
    unsigned int i = t / 8, lane = t % 8;
    float out[BAND_WIDTH / 8], part[BAND_WIDTH / 8];
    for (unsigned int u = 0; u < BAND_WIDTH / 8; u++) out[u] = part[u] = 0.0f;
    for (int c0 = lo / CHUNK * CHUNK; c0 <= hi; c0 += CHUNK) {
        for (int k0 = c0; k0 < c0 + CHUNK; k0 += BAND_KEYS) {
            if (k0 > hi || k0 + BAND_KEYS <= lo) continue;
            band_load(kvs, k, mk, k0, BAND_KEYS, positions, width, t);
            __syncthreads();
            band_scores(qs, kvs, ws, BAND_ROWS, width, scale, t);
            __syncthreads();
            band_weights(ws, tops, totals, firsts, lasts, BAND_ROWS, k0, t);
            band_load(kvs, v, mv, k0, BAND_KEYS, positions, out_width, t);
            __syncthreads();
            for (unsigned int u = 0; u < BAND_WIDTH / 8; u++) {
                unsigned int col = lane + 8 * u;
                if (col >= out_width) break;
                float acc = part[u];
                for (unsigned int j = 0; j < BAND_KEYS; j++) {
                    float product = ws[i * BAND_SCORES + j] * kvs[j * BAND_PAD + col];
                    acc = acc + product;
                }
                part[u] = acc;
            }
            __syncthreads();
        }
        for (unsigned int u = 0; u < BAND_WIDTH / 8; u++) {
            out[u] = out[u] + part[u];
            part[u] = 0.0f;
        }
    }
    if (r0 + i >= rows) return;
    for (unsigned int u = 0; u < BAND_WIDTH / 8; u++) {
        unsigned int col = lane + 8 * u;
        if (col < out_width) dst[(batch * rows + r0 + i) * out_width + col] = out[u];
    }
}

// FlashAttention-2's forward pass (Op::FlashAttention): one sweep of the
// rows' bands in key tiles. Per tile, thread t < BAND_ROWS raises row t's
// running maximum to the tile's, every thread turns a share of the scores
// into exp(x - max), thread t adds row t's in key order to its running sum,
// scaled by exp(old - new) when the maximum rose, and each output is scaled
// so too before it adds the tile's `Σ p · v`. Writes `[..., rows, out_width
// + 2]`: the output divided by the sum, then the maximum and the sum. Thread
// t takes row t / 8 and columns t % 8, t % 8 + 8 and so on.
extern "C" __global__ void flash_attention_f32(const float* q, const float* k, const float* v, const float* stats,
                                  const float* g, const float* sums, float* dst, View vq, View vk, View vv, View vs,
                                  View vg, View vd, unsigned int rows, unsigned int positions, unsigned int width,
                                  unsigned int out_width, unsigned int length, int window, float scale) {
    __shared__ float qs[BAND_ROWS * BAND_PAD];
    __shared__ float kvs[BAND_KEYS * BAND_PAD];
    __shared__ float ps[BAND_ROWS * BAND_SCORES];
    __shared__ float tops[BAND_ROWS], totals[BAND_ROWS], factors[BAND_ROWS];
    __shared__ int firsts[BAND_ROWS], lasts[BAND_ROWS];
    BAND_QUERY_BLOCK
    BandMatrix mv = band_matrix(vv, batch, positions, out_width);
    if (t < BAND_ROWS) {
        tops[t] = NEGATIVE_INFINITY;
        totals[t] = 0.0f;
    }
    __syncthreads();
    int lo, hi;
    band_extent(firsts, lasts, BAND_ROWS, &lo, &hi);
    unsigned int i = t / 8, lane = t % 8;
    float out[BAND_WIDTH / 8];
    for (unsigned int u = 0; u < BAND_WIDTH / 8; u++) out[u] = 0.0f;
    for (int k0 = lo / BAND_KEYS * BAND_KEYS; k0 <= hi; k0 += BAND_KEYS) {
        band_load(kvs, k, mk, k0, BAND_KEYS, positions, width, t);
        __syncthreads();
        band_scores(qs, kvs, ps, BAND_ROWS, width, scale, t);
        __syncthreads();
        if (t < BAND_ROWS) {
            float top = tops[t];
            for (unsigned int j = 0; j < BAND_KEYS; j++) {
                float x = ps[t * BAND_SCORES + j];
                if (band_sees(firsts, lasts, t, k0 + int(j)) && x > top) top = x;
            }
            factors[t] = top > tops[t] ? expf(tops[t] - top) : 1.0f;
            tops[t] = top;
        }
        __syncthreads();
        for (unsigned int s = t; s < BAND_ROWS * BAND_KEYS; s += BAND_THREADS) {
            unsigned int r = s / BAND_KEYS, j = s % BAND_KEYS;
            float e = expf(ps[r * BAND_SCORES + j] - tops[r]);
            ps[r * BAND_SCORES + j] = band_sees(firsts, lasts, r, k0 + int(j)) ? e : 0.0f;
        }
        band_load(kvs, v, mv, k0, BAND_KEYS, positions, out_width, t);
        __syncthreads();
        if (t < BAND_ROWS) {
            float acc = 0.0f;
            for (unsigned int j = 0; j < BAND_KEYS; j++) acc = acc + ps[t * BAND_SCORES + j];
            totals[t] = totals[t] * factors[t] + acc;
        }
        for (unsigned int u = 0; u < BAND_WIDTH / 8; u++) {
            unsigned int col = lane + 8 * u;
            if (col >= out_width) break;
            float acc = out[u] * factors[i];
            for (unsigned int j = 0; j < BAND_KEYS; j++) {
                float product = ps[i * BAND_SCORES + j] * kvs[j * BAND_PAD + col];
                acc = acc + product;
            }
            out[u] = acc;
        }
        __syncthreads();
    }
    if (r0 + i >= rows) return;
    float* row = dst + (batch * rows + r0 + i) * (out_width + 2);
    for (unsigned int u = 0; u < BAND_WIDTH / 8; u++) {
        unsigned int col = lane + 8 * u;
        if (col < out_width) row[col] = out[u] / totals[i];
    }
    if (lane == 0) {
        row[out_width] = tops[i];
        row[out_width + 1] = totals[i];
    }
}

// The scores' gradients of a tile, w · (g · v - Σ) · scale, as softmax_grad_f32
// computes them from the weights in ws, the queries' gradients in gs and the
// values in vs; 0 for keys a row does not see.
__device__ void band_score_grads(const float* ws, const float* gs, const float* vs, const float* sums, float* ds,
                                 const int* firsts, const int* lasts, unsigned int count, int k0,
                                 unsigned int out_width, float scale, unsigned int t) {
    for (unsigned int s = t; s < count * BAND_KEYS; s += BAND_THREADS) {
        unsigned int i = s / BAND_KEYS, j = s % BAND_KEYS;
        float dw = band_dot(gs + i * BAND_PAD, vs + j * BAND_PAD, out_width);
        float d = dw - sums[i];
        float o = ws[i * BAND_SCORES + j] * d;
        o = o * scale;
        ds[i * BAND_SCORES + j] = band_sees(firsts, lasts, i, k0 + int(j)) ? o : 0.0f;
    }
}

// Each query row's `Σ (g · v) · w` over its band, `[..., rows]`, as
// softmax_grad_f32's ROW_SUM adds it: every thread computes products of a
// tile, then thread t < BAND_ROWS adds row t's in key order. Keys a row does
// not see add +0, which leaves a sum that starts at +0 unchanged.
extern "C" __global__ void band_row_grad_f32(const float* q, const float* k, const float* v, const float* stats,
                                  const float* g, const float* sums, float* dst, View vq, View vk, View vv, View vs,
                                  View vg, View vd, unsigned int rows, unsigned int positions, unsigned int width,
                                  unsigned int out_width, unsigned int length, int window, float scale) {
    __shared__ float qs[BAND_ROWS * BAND_PAD];
    __shared__ float gs[BAND_ROWS * BAND_PAD];
    __shared__ float kvs[BAND_KEYS * BAND_PAD];
    __shared__ float ws[BAND_ROWS * BAND_SCORES];
    __shared__ float tops[BAND_ROWS], totals[BAND_ROWS];
    __shared__ int firsts[BAND_ROWS], lasts[BAND_ROWS];
    BAND_QUERY_BLOCK
    BandMatrix mv = band_matrix(vv, batch, positions, out_width);
    band_load(gs, g, band_matrix(vg, batch, rows, out_width), r0, BAND_ROWS, rows, out_width, t);
    band_read_stats(tops, totals, stats, vs, batch, r0, rows, t);
    __syncthreads();
    int lo, hi;
    band_extent(firsts, lasts, BAND_ROWS, &lo, &hi);
    float total = 0.0f, span_total = 0.0f;
    for (int k0 = lo / BAND_KEYS * BAND_KEYS; k0 <= hi; k0 += BAND_KEYS) {
        band_load(kvs, k, mk, k0, BAND_KEYS, positions, width, t);
        __syncthreads();
        band_scores(qs, kvs, ws, BAND_ROWS, width, scale, t);
        __syncthreads();
        band_weights(ws, tops, totals, firsts, lasts, BAND_ROWS, k0, t);
        band_load(kvs, v, mv, k0, BAND_KEYS, positions, out_width, t);
        __syncthreads();
        band_row_products(ws, gs, kvs, firsts, lasts, BAND_ROWS, k0, out_width, t);
        __syncthreads();
        if (t < BAND_ROWS) {
            float acc = 0.0f;
            for (unsigned int j = 0; j < BAND_KEYS; j++) acc = acc + ws[t * BAND_SCORES + j];
            band_fold(&total, &span_total, acc, k0);
        }
        __syncthreads();
    }
    if (t < BAND_ROWS && r0 + t < rows) {
        total = total + span_total;
        dst[batch * rows + r0 + t] = total;
    }
}

// The queries' gradient, `Σ ds · k` per row, per chunk of CHUNK keys as
// band_attention_f32 adds `Σ w · v`.
extern "C" __global__ void band_query_grad_f32(const float* q, const float* k, const float* v, const float* stats,
                                  const float* g, const float* sums, float* dst, View vq, View vk, View vv, View vs,
                                  View vg, View vd, unsigned int rows, unsigned int positions, unsigned int width,
                                  unsigned int out_width, unsigned int length, int window, float scale) {
    __shared__ float qs[BAND_ROWS * BAND_PAD];
    __shared__ float gs[BAND_ROWS * BAND_PAD];
    __shared__ float kvs[BAND_KEYS * BAND_PAD];
    __shared__ float ws[BAND_ROWS * BAND_SCORES];
    __shared__ float ds[BAND_ROWS * BAND_SCORES];
    __shared__ float tops[BAND_ROWS], totals[BAND_ROWS], row_sums[BAND_ROWS];
    __shared__ int firsts[BAND_ROWS], lasts[BAND_ROWS];
    BAND_QUERY_BLOCK
    BandMatrix mv = band_matrix(vv, batch, positions, out_width);
    band_load(gs, g, band_matrix(vg, batch, rows, out_width), r0, BAND_ROWS, rows, out_width, t);
    band_read_stats(tops, totals, stats, vs, batch, r0, rows, t);
    if (t < BAND_ROWS) row_sums[t] = sums[offset_of(vd, int(batch * rows + min(r0 + t, rows - 1)))];
    __syncthreads();
    int lo, hi;
    band_extent(firsts, lasts, BAND_ROWS, &lo, &hi);
    unsigned int i = t / 8, lane = t % 8;
    float out[BAND_WIDTH / 8], part[BAND_WIDTH / 8];
    for (unsigned int u = 0; u < BAND_WIDTH / 8; u++) out[u] = part[u] = 0.0f;
    for (int c0 = lo / CHUNK * CHUNK; c0 <= hi; c0 += CHUNK) {
        for (int k0 = c0; k0 < c0 + CHUNK; k0 += BAND_KEYS) {
            if (k0 > hi || k0 + BAND_KEYS <= lo) continue;
            band_load(kvs, k, mk, k0, BAND_KEYS, positions, width, t);
            __syncthreads();
            band_scores(qs, kvs, ws, BAND_ROWS, width, scale, t);
            __syncthreads();
            band_weights(ws, tops, totals, firsts, lasts, BAND_ROWS, k0, t);
            band_load(kvs, v, mv, k0, BAND_KEYS, positions, out_width, t);
            __syncthreads();
            band_score_grads(ws, gs, kvs, row_sums, ds, firsts, lasts, BAND_ROWS, k0, out_width, scale, t);
            __syncthreads();
            band_load(kvs, k, mk, k0, BAND_KEYS, positions, width, t);
            __syncthreads();
            for (unsigned int u = 0; u < BAND_WIDTH / 8; u++) {
                unsigned int col = lane + 8 * u;
                if (col >= width) break;
                float acc = part[u];
                for (unsigned int j = 0; j < BAND_KEYS; j++) {
                    float product = ds[i * BAND_SCORES + j] * kvs[j * BAND_PAD + col];
                    acc = acc + product;
                }
                part[u] = acc;
            }
            __syncthreads();
        }
        for (unsigned int u = 0; u < BAND_WIDTH / 8; u++) {
            out[u] = out[u] + part[u];
            part[u] = 0.0f;
        }
    }
    if (r0 + i >= rows) return;
    for (unsigned int u = 0; u < BAND_WIDTH / 8; u++) {
        unsigned int col = lane + 8 * u;
        if (col < width) dst[(batch * rows + r0 + i) * width + col] = out[u];
    }
}

// The keys' and values' gradients side by side, `[..., positions, width +
// out_width]`: per key, `Σ q · ds` then `Σ w · g`. A block per BAND_KEYS keys
// sweeps the query rows that see them in tiles of BAND_KEYS rows, keeping each
// output's share per chunk of CHUNK rows and adding it to the output's total in
// chunk order, as the matmul kernels add over k. Thread t takes key t / 16 and
// columns t % 16, t % 16 + 16 and so on, of both gradients.
extern "C" __global__ void band_key_value_grad_f32(const float* q, const float* k, const float* v, const float* stats,
                                  const float* g, const float* sums, float* dst, View vq, View vk, View vv, View vs,
                                  View vg, View vd, unsigned int rows, unsigned int positions, unsigned int width,
                                  unsigned int out_width, unsigned int length, int window, float scale) {
    __shared__ float ks[BAND_KEYS * BAND_PAD];
    __shared__ float vs_[BAND_KEYS * BAND_PAD];
    __shared__ float qs[BAND_KEYS * BAND_PAD];
    __shared__ float gs[BAND_KEYS * BAND_PAD];
    __shared__ float ws[BAND_KEYS * BAND_SCORES];
    __shared__ float ds[BAND_KEYS * BAND_SCORES];
    __shared__ float tops[BAND_KEYS], totals[BAND_KEYS], row_sums[BAND_KEYS];
    __shared__ int firsts[BAND_KEYS], lasts[BAND_KEYS], seen[BAND_KEYS];
    unsigned int t = threadIdx.x, tiles = (positions + BAND_KEYS - 1) / BAND_KEYS;
    unsigned int batch = blockIdx.x / tiles;
    int k0 = int(blockIdx.x % tiles * BAND_KEYS);
    BandMatrix mq = band_matrix(vq, batch, rows, width), mg = band_matrix(vg, batch, rows, out_width);
    band_load(ks, k, band_matrix(vk, batch, positions, width), k0, BAND_KEYS, positions, width, t);
    band_load(vs_, v, band_matrix(vv, batch, positions, out_width), k0, BAND_KEYS, positions, out_width, t);
    unsigned int j = t / 16, lane = t % 16;
    float dk[BAND_WIDTH / 16], dk_part[BAND_WIDTH / 16], dv[BAND_WIDTH / 16], dv_part[BAND_WIDTH / 16];
    for (unsigned int u = 0; u < BAND_WIDTH / 16; u++) dk[u] = dk_part[u] = dv[u] = dv_part[u] = 0.0f;
    for (unsigned int c0 = 0; c0 < rows; c0 += CHUNK) {
        for (unsigned int r0 = c0; r0 < c0 + CHUNK && r0 < rows; r0 += BAND_KEYS) {
            band_rows(firsts, lasts, r0, BAND_KEYS, rows, positions, length, window, t);
            if (t < BAND_KEYS) seen[t] = firsts[t] <= k0 + BAND_KEYS - 1 && lasts[t] >= k0;
            __syncthreads();
            bool any = false;
            for (unsigned int r = 0; r < BAND_KEYS; r++) any = any || seen[r];
            if (any) {
                band_load(qs, q, mq, r0, BAND_KEYS, rows, width, t);
                band_load(gs, g, mg, r0, BAND_KEYS, rows, out_width, t);
                if (t < BAND_KEYS) {
                    unsigned int row = min(r0 + t, rows - 1);
                    tops[t] = stats[offset_of(vs, int(2 * (batch * rows + row)))];
                    totals[t] = stats[offset_of(vs, int(2 * (batch * rows + row) + 1))];
                    row_sums[t] = sums[offset_of(vd, int(batch * rows + row))];
                }
                __syncthreads();
                band_scores(qs, ks, ws, BAND_KEYS, width, scale, t);
                __syncthreads();
                band_weights(ws, tops, totals, firsts, lasts, BAND_KEYS, k0, t);
                __syncthreads();
                band_score_grads(ws, gs, vs_, row_sums, ds, firsts, lasts, BAND_KEYS, k0, out_width, scale, t);
                __syncthreads();
                for (unsigned int u = 0; u < BAND_WIDTH / 16; u++) {
                    unsigned int col = lane + 16 * u;
                    if (col < width) {
                        float acc = dk_part[u];
                        for (unsigned int r = 0; r < BAND_KEYS; r++) {
                            float product = qs[r * BAND_PAD + col] * ds[r * BAND_SCORES + j];
                            acc = acc + product;
                        }
                        dk_part[u] = acc;
                    }
                    if (col < out_width) {
                        float acc = dv_part[u];
                        for (unsigned int r = 0; r < BAND_KEYS; r++) {
                            float product = ws[r * BAND_SCORES + j] * gs[r * BAND_PAD + col];
                            acc = acc + product;
                        }
                        dv_part[u] = acc;
                    }
                }
            }
            __syncthreads();
        }
        for (unsigned int u = 0; u < BAND_WIDTH / 16; u++) {
            dk[u] = dk[u] + dk_part[u];
            dv[u] = dv[u] + dv_part[u];
            dk_part[u] = dv_part[u] = 0.0f;
        }
    }
    if (k0 + int(j) >= int(positions)) return;
    float* out = dst + (batch * positions + unsigned(k0) + j) * (width + out_width);
    for (unsigned int u = 0; u < BAND_WIDTH / 16; u++) {
        unsigned int col = lane + 16 * u;
        if (col < width) out[col] = dk[u];
        if (col < out_width) out[width + col] = dv[u];
    }
}

// Returns element j of a row of blocks of `kind` (0 Q8_0, 1 Q4_0, 2 Q4_1, 3 Q4_K)
// and `bytes` bytes each, starting at p.
__device__ float block_value(const unsigned char* p, unsigned int kind, unsigned int bytes, unsigned int j) {
    unsigned int at = j % 32;
    if (kind == Q4_K) {
        const unsigned char* block = p + j / 256 * bytes;
        unsigned int g = j % 256 / 32, both = block[16 + g / 2 * 32 + at];
        Scales by = q4_k_scales(block, g);
        return by.scale * float(g % 2 == 0 ? both & 0x0fu : both >> 4) + by.minimum;
    }
    const unsigned char* block = p + (j / 32) * bytes;
    if (kind == 0) return float((signed char)block[2 + at]) * block_half(block);
    unsigned int packed = block[(kind == 1 ? 2 : 4) + at % 16];
    unsigned int q = at < 16 ? (packed & 0x0fu) : (packed >> 4);
    if (kind == 1) return float(int(q) - 8) * block_half(block);
    return block_half(block) * float(q) + block_half(block + 2);
}

// Gather from a block-format table: one thread per output element, the rows
// dequantised as they are read; `offset` is the byte offset of the first row.
extern "C" __global__ void gather_blocks_f32(const unsigned char* table, const int* ids, float* dst, int* errors,
                                             unsigned int kind, unsigned int bytes, unsigned int offset,
                                             View vi, unsigned int width, int rows, unsigned int n) {
    unsigned int i = thread_index();
    if (i >= n) return;
    int id = ids[offset_of(vi, i / width)];
    if (id < 0 || id >= rows) {
        report(errors, id, rows);
        dst[i] = 0.0f;
        return;
    }
    const unsigned char* row = table + offset + (unsigned int)id * row_bytes(kind, bytes, width);
    dst[i] = block_value(row, kind, bytes, i % width);
}

// Quantises each block of 32 activations to 8 bits, as the host's
// `quantize_activations` does: eight threads per block of the rows read through
// vx, each with four values, so that a warp reads and writes neighbouring bytes.
// They find the block's largest value and sum by shuffles, and the first writes
// the F16-rounded scale and d·Σq rounded to F16. qs starts at a multiple of 4.
extern "C" __global__ void quantize_rows_q8_f32(const float* x, float* scales, float* sums, signed char* qs,
                                                View vx, unsigned int blocks) {
    unsigned int t = thread_index(), i = t / 8;
    bool live = i < blocks, whole = vx.dense && (unsigned long long)(x + vx.offset) % 16 == 0;
    float values[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (live && whole) {
        float4 four = ((const float4*)(x + vx.offset))[t];
        values[0] = four.x, values[1] = four.y, values[2] = four.z, values[3] = four.w;
    } else if (live) {
        for (unsigned int j = 0; j < 4; j++) values[j] = x[offset_of(vx, t * 4 + j)];
    }
    float amax = 0.0f;
#pragma unroll
    for (unsigned int j = 0; j < 4; j++) amax = fmaxf(amax, fabsf(values[j]));
#pragma unroll
    for (int mask = 4; mask > 0; mask /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    float d = amax / 127.0f;
    float id = d == 0.0f ? 0.0f : 1.0f / d;
    int total = 0, word = 0;
#pragma unroll
    for (unsigned int j = 0; j < 4; j++) {
        int q = int(roundf(values[j] * id));
        word |= (q & 0xff) << (8 * j);
        total += q;
    }
#pragma unroll
    for (int mask = 4; mask > 0; mask /= 2) total += __shfl_xor_sync(0xffffffffu, total, mask);
    if (!live) return;
    ((int*)qs)[t] = word;
    if (t % 8 == 0) {
        scales[i] = round_to_half(d);
        sums[i] = round_to_half(float(total) * d);
    }
}

// Quantises activations for Q4_K weights as the host's `quantize_halves` does:
// each 128 values, half a block, share a scale, found as in quantize_rows_q8_f32
// by a warp whose threads have four values each, and each 32 values have their
// sum, a whole number, in sums.
extern "C" __global__ void quantize_halves_q8_f32(const float* x, float* scales, short* sums, signed char* qs,
                                                  View vx, unsigned int blocks) {
    unsigned int t = thread_index(), i = t / 8;
    bool live = i < blocks, whole = vx.dense && (unsigned long long)(x + vx.offset) % 16 == 0;
    float values[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (live && whole) {
        float4 four = ((const float4*)(x + vx.offset))[t];
        values[0] = four.x, values[1] = four.y, values[2] = four.z, values[3] = four.w;
    } else if (live) {
        for (unsigned int j = 0; j < 4; j++) values[j] = x[offset_of(vx, t * 4 + j)];
    }
    float amax = 0.0f;
#pragma unroll
    for (unsigned int j = 0; j < 4; j++) amax = fmaxf(amax, fabsf(values[j]));
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    float d = amax / 127.0f;
    float id = d == 0.0f ? 0.0f : 1.0f / d;
    int total = 0, word = 0;
#pragma unroll
    for (unsigned int j = 0; j < 4; j++) {
        int q = int(roundf(values[j] * id));
        word |= (q & 0xff) << (8 * j);
        total += q;
    }
#pragma unroll
    for (int mask = 4; mask > 0; mask /= 2) total += __shfl_xor_sync(0xffffffffu, total, mask);
    if (!live) return;
    ((int*)qs)[t] = word;
    if (t % 8 == 0) sums[i] = short(total);
    if (t % 32 == 0) scales[i / HALF_GROUPS] = round_to_half(d);
}

// Returns the contribution of one block of a weight row, at p, to an output:
// its integer dot product with the block's quantised activations, qb, times
// both scales, plus m · d·Σq for Q4_1, with the host's expressions, so that
// adding the contributions in block order gives the host's bits.
__device__ float block_contribution(const unsigned char* p, const signed char* qb, float sx, float mx, unsigned int kind) {
    if (kind == 0) {
        int total = 0;
        for (unsigned int j = 0; j < 32; j++) total += int((signed char)p[2 + j]) * int(qb[j]);
        return float(total) * (block_half(p) * sx);
    }
    int low = 0, high = 0;
    unsigned int base = kind == 1 ? 2 : 4;
    int bias = kind == 1 ? 8 : 0;
    for (unsigned int j = 0; j < 16; j++) {
        unsigned int packed = p[base + j];
        low += (int(packed & 0x0fu) - bias) * int(qb[j]);
        high += (int(packed >> 4) - bias) * int(qb[j + 16]);
    }
    if (kind == 1) return float(low + high) * block_half(p) * sx;
    return (block_half(p) * sx) * float(low + high) + block_half(p + 2) * mx;
}

// Returns an output of a product by Q4_K weights: of the weight row at p, of
// `groups` groups of 32 values, with a row's quantised activations, its halves'
// contributions added in order.
__device__ float q4_k_output(const unsigned char* p, const float* scales, const short* sums, const signed char* qs,
                             unsigned int bytes, unsigned int groups) {
    float sum = 0.0f;
    for (unsigned int first = 0; first < groups; first += HALF_GROUPS) {
        const unsigned char* block = p + first / Q4_K_GROUPS * bytes;
        unsigned int half = first / HALF_GROUPS % 2;
        int s = q4_k_codes(block, half, 0), t = q4_k_codes(block, half, 1), whole = 0, low = 0;
        for (unsigned int g = 0; g < HALF_GROUPS; g++) {
            const unsigned char* packed = block + 16 + half * 64 + g / 2 * 32;
            int dot = 0;
            for (unsigned int j = 0; j < 32; j++) dot += int(packed[j] >> g % 2 * 4 & 0x0f) * int(qs[(first + g) * 32 + j]);
            whole += (s >> 8 * g & 0xff) * dot;
            low += (t >> 8 * g & 0xff) * int(sums[first + g]);
        }
        sum += half_contribution(block_half(block), block_half(block + 2), scales[first / HALF_GROUPS], whole, low);
    }
    return sum;
}

// x · wᵀ for a block-format weight: one thread per output, adding its blocks'
// contributions in order. For products with outputs enough to fill the GPU.
// Weights in Q4_K take the activations of quantize_halves_q8_f32, whose sums are
// 16-bit whole numbers, as in every kernel for them, and others those of
// quantize_rows_q8_f32.
extern "C" __global__ void block_matmul_f32(const unsigned char* w, const float* scales, const float* sums,
                                            const signed char* qs, float* dst, const float* bias,
                                            unsigned int kind, unsigned int bytes, unsigned int offset,
                                            unsigned int n, unsigned int k, unsigned int count) {
    unsigned int i = thread_index();
    if (i >= count) return;
    unsigned int blocks = k / 32, row = i / n, col = i % n;
    const unsigned char* weights = w + offset + col * row_bytes(kind, bytes, k);
    float sum = 0.0f;
    if (kind == Q4_K) {
        sum = q4_k_output(weights, scales + row * (blocks / HALF_GROUPS), (const short*)sums + row * blocks, qs + row * k, bytes, blocks);
    } else {
        for (unsigned int block = 0; block < blocks; block++)
            sum += block_contribution(weights + block * bytes, qs + row * k + block * 32, scales[row * blocks + block],
                                      sums[row * blocks + block], kind);
    }
    dst[i] = with_bias(sum, bias, col);
}

// Returns block_contribution's value for the block at p, which is 2-byte
// aligned, from its quantised activations as 8 words, a: the same integer dot
// product, four products an instruction, and the same expressions after it.
__device__ float wide_contribution(const unsigned char* p, const int* a, float sx, float mx, unsigned int kind) {
    int total = 0;
    if (kind == 0) {
        for (unsigned int j = 0; j < 8; j++) total = __dp4a(word_at(p + 2 + 4 * j), a[j], total);
        return float(total) * (block_half(p) * sx);
    }
    const unsigned char* packed = p + (kind == 1 ? 2 : 4);
    for (unsigned int j = 0; j < 4; j++) {
        int word = word_at(packed + 4 * j);
        total = __dp4a(word & 0x0f0f0f0f, a[j], total);
        total = __dp4a((word >> 4) & 0x0f0f0f0f, a[4 + j], total);
    }
    if (kind == 1) {
        int sum = 0;
        for (unsigned int j = 0; j < 8; j++) sum = __dp4a(0x01010101, a[j], sum);
        return float(total - 8 * sum) * block_half(p) * sx;
    }
    return (block_half(p) * sx) * float(total) + block_half(p + 2) * mx;
}

// x · wᵀ for a block-format weight with few outputs: `per` consecutive outputs
// (at most LANE_OUTPUTS) per warp, `blockDim.x / 32` warps a block. Lane l
// computes the contributions of blocks l, l + 32 and so on to each of its
// warp's outputs, reading the weights two bytes at a time and the quantised
// activations four, once for the outputs that share a row. For each 32 blocks,
// the lanes put their contributions in shared memory, and lane r adds those of
// output r in block order, as the host does, so the result has the host's
// bits. Each output's row and column are found by stepping from the first's,
// not by dividing. The weights must start at an even byte offset.
extern "C" __global__ void block_matmul_lanes_f32(const unsigned char* w, const float* scales, const float* sums,
                                                  const signed char* qs, float* dst, const float* bias,
                                                  unsigned int kind, unsigned int bytes, unsigned int offset,
                                                  unsigned int n, unsigned int k, unsigned int count, unsigned int per) {
    __shared__ float parts[BLOCK_WARPS * LANE_OUTPUTS * LANE_STRIDE];
    unsigned int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned int first = (blockIdx.x * (blockDim.x / 32) + warp) * per;
    unsigned int blocks = k / 32;
    float* mine = parts + warp * LANE_OUTPUTS * LANE_STRIDE;
    unsigned int lead = min(first, count - 1) / n, lead_col = min(first, count - 1) % n;
    unsigned int live = first < count ? min(per, count - first) : 0;
    float sum = 0.0f;
    for (unsigned int start = 0; start < blocks; start += 32) {
        unsigned int block = start + lane;
        if (block < blocks) {
            int a[8];
            const int* lead_words = (const int*)(qs + lead * k + block * 32);
            for (unsigned int j = 0; j < 8; j++) a[j] = lead_words[j];
            unsigned int row = lead, col = lead_col;
            for (unsigned int r = 0; r < live; r++) {
                const unsigned char* p = w + offset + (col * blocks + block) * bytes;
                unsigned int at = row * blocks + block;
                if (row == lead) {
                    mine[r * LANE_STRIDE + lane] = wide_contribution(p, a, scales[at], sums[at], kind);
                } else {
                    int own[8];
                    const int* words = (const int*)(qs + row * k + block * 32);
                    for (unsigned int j = 0; j < 8; j++) own[j] = words[j];
                    mine[r * LANE_STRIDE + lane] = wide_contribution(p, own, scales[at], sums[at], kind);
                }
                if (++col == n) col = 0, row++;
            }
        }
        __syncwarp();
        if (lane < per) {
            unsigned int run = blocks - start < 32 ? blocks - start : 32;
            for (unsigned int j = 0; j < run; j++) sum += mine[lane * LANE_STRIDE + j];
        }
        __syncwarp();
    }
    unsigned int output = first + lane;
    if (lane < per && output < count) dst[output] = with_bias(sum, bias, output % n);
}

// block_matmul_lanes_f32 for Q4_K, one output a warp. Lane l takes the
// half-pairs l, l + 32 and so on: 16 bytes that hold half the values of each of
// two groups. Four of them make half a block.
//
// 1. It takes each word's low and high nibbles apart, multiplies each four by
//    their group's activations, four products an instruction, and adds the two
//    groups' sums times their codes. It also multiplies the minimum's code of one
//    of the half's groups by the sum of its activations.
// 2. The four lanes of a half add their whole numbers together by shuffles.
// 3. The first of them puts the half's contribution in shared memory, and lane 0
//    adds a warp's eight in order.
//
// The weights must start at a multiple of 4 bytes.
extern "C" __global__ void block_matmul_lanes_q4_k(const unsigned char* w, const float* scales, const short* sums,
                                                   const signed char* qs, float* dst, const float* bias,
                                                   unsigned int kind, unsigned int bytes, unsigned int offset,
                                                   unsigned int n, unsigned int k, unsigned int count) {
    constexpr unsigned int HALVES = 32 / HALF_GROUPS;
    __shared__ float parts[BLOCK_WARPS * HALVES];
    unsigned int lane = threadIdx.x % 32, warp = threadIdx.x / 32, place = lane % HALF_GROUPS;
    unsigned int output = blockIdx.x * (blockDim.x / 32) + warp, i = min(output, count - 1);
    unsigned int row = i / n, col = i % n, groups = k / 32;
    const unsigned char* weights = w + offset + col * row_bytes(kind, bytes, k);
    float* mine = parts + warp * HALVES;
    float sum = 0.0f;
    for (unsigned int start = 0; start < groups; start += 32) {
        unsigned int group = start + lane;
        const unsigned char* p = weights + group / Q4_K_GROUPS * bytes;
        int whole = 0, low = 0;
        if (group < groups) {
            const int* words = (const int*)(p + 16 + group % Q4_K_GROUPS * 16);
            const int* a = (const int*)(qs + row * k + group / 2 * 64 + lane % 2 * 16);
            int even = 0, odd = 0;
#pragma unroll
            for (unsigned int j = 0; j < 4; j++) {
                int word = words[j];
                even = __dp4a(word & 0x0f0f0f0f, a[j], even);
                odd = __dp4a((word >> 4) & 0x0f0f0f0f, a[8 + j], odd);
            }
            unsigned int half = group / HALF_GROUPS % 2;
            int pair = q4_k_codes(p, half, 0) >> (place / 2 * 16);
            whole = (pair & 0xff) * even + (pair >> 8 & 0xff) * odd;
            low = (q4_k_codes(p, half, 1) >> (place * 8) & 0xff) * int(sums[row * groups + group]);
        }
#pragma unroll
        for (int mask = HALF_GROUPS / 2; mask > 0; mask /= 2) {
            whole += __shfl_xor_sync(0xffffffffu, whole, mask);
            low += __shfl_xor_sync(0xffffffffu, low, mask);
        }
        if (group < groups && place == 0)
            mine[lane / HALF_GROUPS] = half_contribution(block_half(p), block_half(p + 2),
                                                         scales[(row * groups + group) / HALF_GROUPS], whole, low);
        __syncwarp();
        if (lane == 0) {
            unsigned int run = min((groups - start) / HALF_GROUPS, HALVES);
            for (unsigned int j = 0; j < run; j++) sum += mine[j];
        }
        __syncwarp();
    }
    if (lane == 0 && output < count) dst[output] = with_bias(sum, bias, col);
}

// For measurement only: block_matmul_lanes_f32's work, but each lane keeps one
// running sum per output over its blocks, and the lanes' sums are added in a
// tree of shuffles, so the bits can differ from the host's. The loops over
// outputs are unrolled, so that the sums stay in registers.
extern "C" __global__ void block_matmul_unordered_f32(const unsigned char* w, const float* scales, const float* sums,
                                                      const signed char* qs, float* dst, const float* bias,
                                                      unsigned int kind, unsigned int bytes, unsigned int offset,
                                                      unsigned int n, unsigned int k, unsigned int count,
                                                      unsigned int per) {
    unsigned int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned int first = (blockIdx.x * (blockDim.x / 32) + warp) * per;
    unsigned int blocks = k / 32;
    unsigned int lead = min(first, count - 1) / n, lead_col = min(first, count - 1) % n;
    unsigned int live = first < count ? min(per, count - first) : 0;
    float total[LANE_OUTPUTS];
#pragma unroll
    for (unsigned int r = 0; r < LANE_OUTPUTS; r++) total[r] = 0.0f;
    for (unsigned int block = lane; block < blocks; block += 32) {
        int a[8];
        const int* lead_words = (const int*)(qs + lead * k + block * 32);
        for (unsigned int j = 0; j < 8; j++) a[j] = lead_words[j];
        unsigned int row = lead, col = lead_col;
#pragma unroll
        for (unsigned int r = 0; r < LANE_OUTPUTS; r++) {
            if (r >= live) break;
            const unsigned char* p = w + offset + (col * blocks + block) * bytes;
            unsigned int at = row * blocks + block;
            if (row == lead) {
                total[r] += wide_contribution(p, a, scales[at], sums[at], kind);
            } else {
                int own[8];
                const int* words = (const int*)(qs + row * k + block * 32);
                for (unsigned int j = 0; j < 8; j++) own[j] = words[j];
                total[r] += wide_contribution(p, own, scales[at], sums[at], kind);
            }
            if (++col == n) col = 0, row++;
        }
    }
#pragma unroll
    for (unsigned int r = 0; r < LANE_OUTPUTS; r++) {
        if (r >= per) break;
        float sum = total[r];
        for (int width = 16; width > 0; width /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, width);
        if (lane == 0 && first + r < count) dst[first + r] = with_bias(sum, bias, (first + r) % n);
    }
}

// Outputs of a tile of a quantised matmul, rows by columns, the blocks of 32
// values it takes at a time, and the side of each thread's patch of outputs.
#define TILE_ROWS 64u
#define TILE_COLS 64u
#define TILE_BLOCKS 4u
#define TILE_SIDE 4u

// x · wᵀ for a block-format weight and many rows: one block of threads per
// TILE_ROWS x TILE_COLS outputs, and one thread per TILE_SIDE x TILE_SIDE patch
// of them, strided by the thread grid. It walks k by TILE_BLOCKS blocks:
//
// 1. The threads copy those blocks of the tile's activations and weights into
//    shared memory, each word once, nibbles widened to bytes, with their scales.
// 2. Each thread adds each block's contribution to each of its outputs.
//
// With GROUPED, for Q4_K, its groups count as blocks, two of which share each
// word. The four of a stage are half a block: each thread adds their sums times
// their codes as whole numbers, then the half's contribution.
//
// A block's integer dot product is exact, and contributions are added in block
// order from zero with the host's expressions, so the result has the host's
// bits. The weights must start at an even byte offset, those of Q4_K at a
// multiple of 4.
template <bool GROUPED>
__device__ void tiled_matmul(const unsigned char* w, const float* scales, const float* sums, const signed char* qs,
                             float* dst, const float* bias, unsigned int kind, unsigned int bytes, unsigned int offset,
                             unsigned int n, unsigned int k, unsigned int count) {
    constexpr unsigned int TX = TILE_COLS / TILE_SIDE, TY = TILE_ROWS / TILE_SIDE, THREADS = TX * TY;
    // Word by word, each word's row padded by one, so that the reads of the
    // inner loop avoid bank conflicts.
    __shared__ int as[TILE_BLOCKS * 8 * (TILE_ROWS + 1)];
    __shared__ int bs[TILE_BLOCKS * 8 * (TILE_COLS + 1)];
    __shared__ float a_scales[TILE_BLOCKS * (TILE_ROWS + 1)], a_sums[TILE_BLOCKS * (TILE_ROWS + 1)];
    __shared__ float b_scales[TILE_BLOCKS * (TILE_COLS + 1)], b_minimums[TILE_BLOCKS * (TILE_COLS + 1)];
    // The codes of a stage's groups, those of the scales and then the minimums.
    __shared__ int b_codes[GROUPED ? 2 * (TILE_COLS + 1) : 1];
    unsigned int m = count / n, blocks = k / 32;
    unsigned int row0 = blockIdx.y * TILE_ROWS, col0 = blockIdx.x * TILE_COLS;
    unsigned int rows = min(TILE_ROWS, m - row0), cols = min(TILE_COLS, n - col0);
    unsigned int t = threadIdx.y * TX + threadIdx.x;
    // A stored block's words of quantised values, and the bytes before them.
    unsigned int words = kind == 0 ? 8 : 4, head = kind == 2 ? 4 : 2, stride = row_bytes(kind, bytes, k);
    float total[TILE_SIDE][TILE_SIDE];
#pragma unroll
    for (unsigned int i = 0; i < TILE_SIDE; i++)
#pragma unroll
        for (unsigned int j = 0; j < TILE_SIDE; j++) total[i][j] = 0.0f;
    for (unsigned int first = 0; first < blocks; first += TILE_BLOCKS) {
        unsigned int run = min(TILE_BLOCKS, blocks - first);
        for (unsigned int e = t; e < rows * TILE_BLOCKS * 8; e += THREADS) {
            unsigned int r = e / (TILE_BLOCKS * 8), s = e % (TILE_BLOCKS * 8);
            if (s < run * 8) as[s * (TILE_ROWS + 1) + r] = ((const int*)(qs + (row0 + r) * k + first * 32))[s];
        }
        for (unsigned int e = t; e < rows * TILE_BLOCKS; e += THREADS) {
            unsigned int r = e / TILE_BLOCKS, b = e % TILE_BLOCKS, at = (row0 + r) * blocks + first + b;
            if (GROUPED) {
                a_sums[b * (TILE_ROWS + 1) + r] = float(((const short*)sums)[at]);
                if (b == 0) a_scales[r] = scales[at / HALF_GROUPS];
            } else if (b < run) {
                a_scales[b * (TILE_ROWS + 1) + r] = scales[at];
                a_sums[b * (TILE_ROWS + 1) + r] = sums[at];
            }
        }
        for (unsigned int e = t; e < cols * TILE_BLOCKS * words; e += THREADS) {
            unsigned int c = e / (TILE_BLOCKS * words), b = e / words % TILE_BLOCKS, s = e % words;
            if (b >= run) continue;
            if (GROUPED) {
                unsigned int group = first + b, half = b % 2 * 4 + s;
                int both = word_at(w + offset + (col0 + c) * stride + group / Q4_K_GROUPS * bytes + 16 +
                                   group % Q4_K_GROUPS / 2 * 32 + 4 * half);
                int* pair = bs + (b / 2 * 16 + half) * (TILE_COLS + 1) + c;
                pair[0] = both & 0x0f0f0f0f;
                pair[8 * (TILE_COLS + 1)] = (both >> 4) & 0x0f0f0f0f;
                continue;
            }
            int word = word_at(w + offset + ((col0 + c) * blocks + first + b) * bytes + head + 4 * s);
            int* to = bs + (b * 8 + s) * (TILE_COLS + 1) + c;
            if (kind == 0) {
                *to = word;
            } else {
                to[0] = word & 0x0f0f0f0f;
                to[4 * (TILE_COLS + 1)] = (word >> 4) & 0x0f0f0f0f;
            }
        }
        for (unsigned int e = t; e < cols * TILE_BLOCKS; e += THREADS) {
            unsigned int c = e / TILE_BLOCKS, b = e % TILE_BLOCKS;
            if (b >= run) continue;
            if (GROUPED) {
                const unsigned char* block = w + offset + (col0 + c) * stride + first / Q4_K_GROUPS * bytes;
                if (b < 2) b_codes[b * (TILE_COLS + 1) + c] = q4_k_codes(block, first / HALF_GROUPS % 2, b);
                if (b == 2) b_scales[c] = block_half(block);
                if (b == 3) b_minimums[c] = block_half(block + 2);
                continue;
            }
            const unsigned char* p = w + offset + ((col0 + c) * blocks + first + b) * bytes;
            b_scales[b * (TILE_COLS + 1) + c] = block_half(p);
            b_minimums[b * (TILE_COLS + 1) + c] = kind == 2 ? block_half(p + 2) : 0.0f;
        }
        __syncthreads();
        int whole[TILE_SIDE][TILE_SIDE], low_sum[TILE_SIDE][TILE_SIDE];
#pragma unroll
        for (unsigned int i = 0; i < TILE_SIDE; i++)
#pragma unroll
            for (unsigned int j = 0; j < TILE_SIDE; j++) whole[i][j] = low_sum[i][j] = 0;
        for (unsigned int b = 0; b < run; b++) {
            int dot[TILE_SIDE][TILE_SIDE], x_sum[TILE_SIDE];
#pragma unroll
            for (unsigned int i = 0; i < TILE_SIDE; i++) {
                x_sum[i] = 0;
#pragma unroll
                for (unsigned int j = 0; j < TILE_SIDE; j++) dot[i][j] = 0;
            }
#pragma unroll
            for (unsigned int s = 0; s < 8; s++) {
                int x[TILE_SIDE], y[TILE_SIDE];
#pragma unroll
                for (unsigned int i = 0; i < TILE_SIDE; i++) {
                    x[i] = as[(b * 8 + s) * (TILE_ROWS + 1) + threadIdx.y + i * TY];
                    if (kind == 1) x_sum[i] = __dp4a(0x01010101, x[i], x_sum[i]);
                }
#pragma unroll
                for (unsigned int j = 0; j < TILE_SIDE; j++) y[j] = bs[(b * 8 + s) * (TILE_COLS + 1) + threadIdx.x + j * TX];
#pragma unroll
                for (unsigned int i = 0; i < TILE_SIDE; i++)
#pragma unroll
                    for (unsigned int j = 0; j < TILE_SIDE; j++) dot[i][j] = __dp4a(x[i], y[j], dot[i][j]);
            }
            if (GROUPED) {
#pragma unroll
                for (unsigned int j = 0; j < TILE_SIDE; j++) {
                    unsigned int c = threadIdx.x + j * TX;
                    int code = b_codes[c] >> (8 * b) & 0xff, minimum = b_codes[TILE_COLS + 1 + c] >> (8 * b) & 0xff;
#pragma unroll
                    for (unsigned int i = 0; i < TILE_SIDE; i++) {
                        whole[i][j] += code * dot[i][j];
                        low_sum[i][j] += minimum * int(a_sums[b * (TILE_ROWS + 1) + threadIdx.y + i * TY]);
                    }
                }
                continue;
            }
            float d[TILE_SIDE], low[TILE_SIDE];
#pragma unroll
            for (unsigned int j = 0; j < TILE_SIDE; j++) {
                d[j] = b_scales[b * (TILE_COLS + 1) + threadIdx.x + j * TX];
                low[j] = b_minimums[b * (TILE_COLS + 1) + threadIdx.x + j * TX];
            }
#pragma unroll
            for (unsigned int i = 0; i < TILE_SIDE; i++) {
                float sx = a_scales[b * (TILE_ROWS + 1) + threadIdx.y + i * TY];
                float mx = a_sums[b * (TILE_ROWS + 1) + threadIdx.y + i * TY];
#pragma unroll
                for (unsigned int j = 0; j < TILE_SIDE; j++) {
                    float part;
                    if (kind == 0) part = float(dot[i][j]) * (d[j] * sx);
                    else if (kind == 1) part = float(dot[i][j] - 8 * x_sum[i]) * d[j] * sx;
                    else part = (d[j] * sx) * float(dot[i][j]) + low[j] * mx;
                    total[i][j] += part;
                }
            }
        }
#pragma unroll
        for (unsigned int i = 0; GROUPED && i < TILE_SIDE; i++)
#pragma unroll
            for (unsigned int j = 0; j < TILE_SIDE; j++) {
                unsigned int c = threadIdx.x + j * TX;
                total[i][j] += half_contribution(b_scales[c], b_minimums[c], a_scales[threadIdx.y + i * TY], whole[i][j],
                                                 low_sum[i][j]);
            }
        __syncthreads();
    }
#pragma unroll
    for (unsigned int i = 0; i < TILE_SIDE; i++) {
        unsigned int r = threadIdx.y + i * TY;
#pragma unroll
        for (unsigned int j = 0; j < TILE_SIDE; j++) {
            unsigned int c = threadIdx.x + j * TX;
            if (r < rows && c < cols) dst[(row0 + r) * n + col0 + c] = with_bias(total[i][j], bias, col0 + c);
        }
    }
}

extern "C" __global__ void block_matmul_tiled_f32(const unsigned char* w, const float* scales, const float* sums,
                                                  const signed char* qs, float* dst, const float* bias,
                                                  unsigned int kind, unsigned int bytes, unsigned int offset,
                                                  unsigned int n, unsigned int k, unsigned int count) {
    tiled_matmul<false>(w, scales, sums, qs, dst, bias, kind, bytes, offset, n, k, count);
}

extern "C" __global__ void block_matmul_tiled_q4_k(const unsigned char* w, const float* scales, const float* sums,
                                                   const signed char* qs, float* dst, const float* bias,
                                                   unsigned int kind, unsigned int bytes, unsigned int offset,
                                                   unsigned int n, unsigned int k, unsigned int count) {
    tiled_matmul<true>(w, scales, sums, qs, dst, bias, kind, bytes, offset, n, k, count);
}
