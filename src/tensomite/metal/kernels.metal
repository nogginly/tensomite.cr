// Hand-written kernels for the Metal device, compiled after prelude.metal with
// fast math off, so +, -, * and comparisons give the same bits as the host
// kernels.

// Elementwise kernels, one thread per element, reading each operand as a float
// and rounding the float result once to the output's type, as name_f32,
// name_bf16 and name_f16.
#define BINARY(name, expr)                                                     \
    template <typename T>                                                      \
    kernel void name##_of(device const T* a [[buffer(0)]],                     \
                          device const T* b [[buffer(1)]],                     \
                          device T* dst [[buffer(2)]],                         \
                          constant View& va [[buffer(3)]],                     \
                          constant View& vb [[buffer(4)]],                     \
                          constant uint& n [[buffer(5)]],                      \
                          uint i [[thread_position_in_grid]]) {                \
        if (i >= n) return;                                                    \
        float x = element(a, offset_of(va, i));                                \
        float y = element(b, offset_of(vb, i));                                \
        store(dst, i, (expr));                                                 \
    }                                                                          \
    FLOAT_INSTANCES(name, name##_of)

#define UNARY(name, expr)                                                      \
    template <typename T>                                                      \
    kernel void name##_of(device const T* a [[buffer(0)]],                     \
                          device T* dst [[buffer(1)]],                         \
                          constant View& va [[buffer(2)]],                     \
                          constant uint& n [[buffer(3)]],                      \
                          uint i [[thread_position_in_grid]]) {                \
        if (i >= n) return;                                                    \
        float x = element(a, offset_of(va, i));                                \
        store(dst, i, (expr));                                                 \
    }                                                                          \
    FLOAT_INSTANCES(name, name##_of)

BINARY(add, x + y)
BINARY(sub, x - y)
BINARY(mul, x * y)
BINARY(div, x / y)
BINARY(maximum, x > y ? x : y)
BINARY(greater_equal, x >= y ? 1.0f : 0.0f)

UNARY(exp, precise::exp(x))
UNARY(log, precise::log(x))
UNARY(tanh, precise::tanh(x))
UNARY(sqrt, precise::sqrt(x))
UNARY(copy, x)

// The hash dropout masks are drawn from: two rounds of lowbias32 in wrapping
// 32-bit arithmetic, as Tensomite.dropout_hash computes it on the host.
static inline uint lowbias32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// Dropout: logical element i of a is kept, times scale, when its hash under
// (seed, stream) is at least threshold, and zeroed otherwise.
kernel void dropout_f32(device const float* a [[buffer(0)]],
                        device float* dst [[buffer(1)]],
                        constant View& va [[buffer(2)]],
                        constant uint& n [[buffer(3)]],
                        constant uint* mask [[buffer(4)]],
                        constant float& scale [[buffer(5)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float x = a[offset_of(va, i)];
    bool kept = lowbias32(lowbias32(i + mask[0]) ^ mask[1]) >= mask[2];
    dst[i] = kept ? x * scale : 0.0f;
}

// Copies source element i into output position offset_of(vd, i): Copy into a
// region of the output, as Cat does for each source. 16-bit floats move as
// their bits, ushort.
template <typename T>
kernel void copy_into(device const T* src [[buffer(0)]],
                      device T* dst [[buffer(1)]],
                      constant View& vs [[buffer(2)]],
                      constant View& vd [[buffer(3)]],
                      constant uint& n [[buffer(4)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    dst[offset_of(vd, i)] = src[offset_of(vs, i)];
}

INSTANCE(copy_into_f32, copy_into<float>)
INSTANCE(copy_into_u16, copy_into<ushort>)

// Element i of src, through vs, converted to dst's type: Convert.
template <typename S, typename D>
kernel void convert_elements(device const S* src [[buffer(0)]],
                             device D* dst [[buffer(1)]],
                             constant View& vs [[buffer(2)]],
                             constant uint& n [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    store(dst, i, element(src, offset_of(vs, i)));
}

INSTANCE(convert_f32_bf16, convert_elements<float, bf16>)
INSTANCE(convert_f32_f16, convert_elements<float, f16>)
INSTANCE(convert_bf16_f32, convert_elements<bf16, float>)
INSTANCE(convert_f16_f32, convert_elements<f16, float>)
INSTANCE(convert_bf16_f16, convert_elements<bf16, f16>)
INSTANCE(convert_f16_bf16, convert_elements<f16, bf16>)

// WriteRows: element i of src, [tokens, heads, width], into dst, [rows, heads,
// capacity, width], at its token's row and position, slot / capacity and slot
// % capacity.
template <typename T>
kernel void write_rows(device const T* src [[buffer(0)]],
                       device const int* slots [[buffer(1)]],
                       device T* dst [[buffer(2)]],
                       constant View& vs [[buffer(3)]],
                       constant View& vslots [[buffer(4)]],
                       constant uint& heads [[buffer(5)]],
                       constant uint& capacity [[buffer(6)]],
                       constant uint& width [[buffer(7)]],
                       constant uint& n [[buffer(8)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint token = i / (heads * width), head = (i / width) % heads, column = i % width;
    uint slot = uint(slots[offset_of(vslots, token)]);
    uint row = slot / capacity, position = slot % capacity;
    dst[((row * heads + head) * capacity + position) * width + column] = src[offset_of(vs, i)];
}

INSTANCE(write_rows_f32, write_rows<float>)
INSTANCE(write_rows_u16, write_rows<ushort>)

// Reductions fold each output's run of `run` consecutive logical indices of `v`.
//
// The run is cut into chunks of REDUCE_CHUNK at fixed offsets. Each thread of an
// output's threadgroup folds whole chunks in index order; the first thread then
// folds the chunk results in chunk order. Chunk boundaries never depend on the
// run's length or on the number of threads, so a run padded with zeros (Sum) or
// with -inf (Max), as masked attention rows are, gives the same bits. Max is
// exact in any order, so it matches the host bit for bit; Sum adds in a different
// order from the host's (Decision X).
//
// When `walk` is set, the run is one stretch of the view's last dimension, and
// its elements are found from its start by the last stride; otherwise each goes
// through offset_of.
//
// A run of one chunk or less is folded by one thread per output (sum_short_f32,
// max_short_f32), which is the same arithmetic as a single chunk.
#define REDUCE_THREADS 256
#define REDUCE_CHUNK 16
#define SPAN_CHUNKS 256
#define NORM_THREADS 512
#define ATTENTION_THREADS 512
#define ATTENTION_POSITIONS 4096

// Returns the position of element s of the run that starts at logical index base.
static int run_position(constant View& v, int start, uint walk, uint base, uint s) {
    return walk ? start + int(s) * run_stride(v) : offset_of(v, base + s);
}

kernel void sum_short_f32(device const float* a [[buffer(0)]],
                          device float* dst [[buffer(1)]],
                          constant View& v [[buffer(2)]],
                          constant uint& run [[buffer(3)]],
                          constant uint& count [[buffer(4)]],
                          constant uint& walk [[buffer(5)]],
                          uint row [[thread_position_in_grid]]) {
    if (row >= count) return;
    int start = offset_of(v, row * run);
    float acc = 0.0f;
    for (uint j = 0; j < run; j++) acc = acc + a[run_position(v, start, walk, row * run, j)];
    dst[row] = 0.0f + acc;
}

kernel void max_short_f32(device const float* a [[buffer(0)]],
                          device float* dst [[buffer(1)]],
                          constant View& v [[buffer(2)]],
                          constant uint& run [[buffer(3)]],
                          constant uint& count [[buffer(4)]],
                          constant uint& walk [[buffer(5)]],
                          uint row [[thread_position_in_grid]]) {
    if (row >= count) return;
    int start = offset_of(v, row * run);
    float acc = a[start];
    for (uint j = 1; j < run; j++) {
        float x = a[run_position(v, start, walk, row * run, j)];
        acc = x > acc ? x : acc;
    }
    dst[row] = acc;
}

// Threadgroup b folds span b % spans of row b / spans into dst[b]: the row's
// result when spans is 1, otherwise a span result for fold_spans_f32. A sum of
// more than SPAN_CHUNKS chunks is cut into spans of SPAN_CHUNKS at fixed
// offsets, and fold_spans_f32 folds the span results in span order.
kernel void sum_f32(device const float* a [[buffer(0)]],
                    device float* dst [[buffer(1)]],
                    constant View& v [[buffer(2)]],
                    constant uint& run [[buffer(3)]],
                    constant uint& walk [[buffer(4)]],
                    constant uint& spans [[buffer(5)]],
                    uint block [[threadgroup_position_in_grid]],
                    uint t [[thread_position_in_threadgroup]],
                    uint threads [[threads_per_threadgroup]]) {
    threadgroup float partial[REDUCE_THREADS];
    uint row = block / spans, span = block % spans;
    uint base = row * run;
    int start = offset_of(v, base);
    uint chunks = (run + REDUCE_CHUNK - 1) / REDUCE_CHUNK;
    uint lo = span * SPAN_CHUNKS, hi = min(chunks, lo + SPAN_CHUNKS);
    float total = 0.0f;
    for (uint first = lo; first < hi; first += threads) {
        uint c = first + t;
        float acc = 0.0f;
        if (c < hi) {
            uint stop = min(run, (c + 1) * REDUCE_CHUNK);
            for (uint s = c * REDUCE_CHUNK; s < stop; s++) acc = acc + a[run_position(v, start, walk, base, s)];
        }
        partial[t] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            uint n = min(threads, hi - first);
            for (uint k = 0; k < n; k++) total = total + partial[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) dst[block] = total;
}

// Folds each row's `spans` span results, in span order, from 0: one thread per row.
kernel void fold_spans_f32(device const float* partial [[buffer(0)]],
                           device float* dst [[buffer(1)]],
                           constant uint& spans [[buffer(2)]],
                           constant uint& rows [[buffer(3)]],
                           uint row [[thread_position_in_grid]]) {
    if (row >= rows) return;
    float total = 0.0f;
    for (uint s = 0; s < spans; s++) total = total + partial[row * spans + s];
    dst[row] = total;
}

kernel void max_f32(device const float* a [[buffer(0)]],
                    device float* dst [[buffer(1)]],
                    constant View& v [[buffer(2)]],
                    constant uint& run [[buffer(3)]],
                    constant uint& walk [[buffer(4)]],
                    uint row [[threadgroup_position_in_grid]],
                    uint t [[thread_position_in_threadgroup]],
                    uint threads [[threads_per_threadgroup]]) {
    threadgroup float partial[REDUCE_THREADS];
    uint base = row * run;
    int start = offset_of(v, base);
    uint chunks = (run + REDUCE_CHUNK - 1) / REDUCE_CHUNK;
    float total = a[start];
    for (uint first = 0; first < chunks; first += threads) {
        uint c = first + t;
        if (c < chunks) {
            uint stop = min(run, (c + 1) * REDUCE_CHUNK);
            float acc = a[run_position(v, start, walk, base, c * REDUCE_CHUNK)];
            for (uint s = c * REDUCE_CHUNK + 1; s < stop; s++) {
                float x = a[run_position(v, start, walk, base, s)];
                acc = x > acc ? x : acc;
            }
            partial[t] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            uint n = min(threads, chunks - first);
            for (uint k = 0; k < n; k++) total = partial[k] > total ? partial[k] : total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) dst[row] = total;
}

// Records the first out-of-range index: errors[0] counts reports, and only the
// first reporter writes the id and the row count.
static void report(device atomic_int* errors, int id, int rows) {
    if (atomic_fetch_add_explicit(&errors[0], 1, memory_order_relaxed) == 0) {
        atomic_store_explicit(&errors[1], id, memory_order_relaxed);
        atomic_store_explicit(&errors[2], rows, memory_order_relaxed);
    }
}

// Output element i is column i % width of table row ids[i / width].
template <typename T>
kernel void gather_rows(device const T* table [[buffer(0)]],
                        device const int* ids [[buffer(1)]],
                        device T* dst [[buffer(2)]],
                        device atomic_int* errors [[buffer(3)]],
                        constant View& vt [[buffer(4)]],
                        constant View& vi [[buffer(5)]],
                        constant uint& width [[buffer(6)]],
                        constant int& rows [[buffer(7)]],
                        constant uint& n [[buffer(8)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    int id = ids[offset_of(vi, i / width)];
    if (id < 0 || id >= rows) {
        report(errors, id, rows);
        dst[i] = T(0);
        return;
    }
    dst[i] = table[offset_of(vt, id * width + i % width)];
}

INSTANCE(gather_f32, gather_rows<float>)
INSTANCE(gather_u16, gather_rows<ushort>)

// Output element r is table[r, ids[r]], or 0 where ignoring and ids[r] is ignore.
kernel void pick_f32(device const float* table [[buffer(0)]],
                     device const int* ids [[buffer(1)]],
                     device float* dst [[buffer(2)]],
                     device atomic_int* errors [[buffer(3)]],
                     constant View& vt [[buffer(4)]],
                     constant View& vi [[buffer(5)]],
                     constant int& columns [[buffer(6)]],
                     constant int& ignoring [[buffer(7)]],
                     constant int& ignore [[buffer(8)]],
                     constant uint& n [[buffer(9)]],
                     uint r [[thread_position_in_grid]]) {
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
kernel void place_f32(device const float* src [[buffer(0)]],
                      device const int* ids [[buffer(1)]],
                      device float* dst [[buffer(2)]],
                      device atomic_int* errors [[buffer(3)]],
                      constant View& vs [[buffer(4)]],
                      constant View& vi [[buffer(5)]],
                      constant int& columns [[buffer(6)]],
                      constant int& ignoring [[buffer(7)]],
                      constant int& ignore [[buffer(8)]],
                      constant uint& n [[buffer(9)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint r = i / uint(columns), c = i % uint(columns);
    int id = ids[offset_of(vi, r)];
    bool skip = ignoring && id == ignore;
    bool bad = !skip && (id < 0 || id >= columns);
    if (bad && c == 0) report(errors, id, columns);
    dst[i] = !bad && !skip && int(c) == id ? 0.0f + src[offset_of(vs, r)] : 0.0f;
}

// Zeroes dst, one thread per element.
kernel void fill_zero_f32(device float* dst [[buffer(0)]],
                          constant uint& n [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = 0.0f;
}

// Thread j owns output column j, zeroed by fill_zero_f32: it adds source rows
// into the rows their ids select, in index order, as the host does.
kernel void scatter_add_f32(device const float* src [[buffer(0)]],
                            device const int* ids [[buffer(1)]],
                            device float* dst [[buffer(2)]],
                            device atomic_int* errors [[buffer(3)]],
                            constant View& vs [[buffer(4)]],
                            constant View& vi [[buffer(5)]],
                            constant uint& width [[buffer(6)]],
                            constant int& rows [[buffer(7)]],
                            constant uint& n [[buffer(8)]],
                            uint j [[thread_position_in_grid]]) {
    if (j >= width) return;
    for (uint i = 0; i < n; i++) {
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
kernel void scatter_add_column_f32(device const float* src [[buffer(0)]],
                                   device const int* ids [[buffer(1)]],
                                   device float* dst [[buffer(2)]],
                                   device atomic_int* errors [[buffer(3)]],
                                   constant View& vs [[buffer(4)]],
                                   constant View& vi [[buffer(5)]],
                                   constant uint& width [[buffer(6)]],
                                   constant int& rows [[buffer(7)]],
                                   constant uint& n [[buffer(8)]],
                                   uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    int id = ids[offset_of(vi, i)];
    bool bad = id < 0 || id >= rows;
    for (uint k = 0; k < i; k++) {
        int other = ids[offset_of(vi, k)];
        if (bad ? (other < 0 || other >= rows) : other == id) return;
    }
    if (bad) {
        report(errors, id, rows);
        return;
    }
    float acc = 0.0f;
    for (uint k = i; k < n; k++) {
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

#define UNVIEW_AHEAD 32

// Returns the logical element whose repeated indices are all zero, among those
// view vv reads from output position p, or -1 when it reads none: step 1 of
// unview_f32.
static int unview_base(constant View& vv, constant Inverse& inv, uint p) {
    int rem = int(p) - vv.offset;
    bool hit = rem >= 0;
    int flat = 0;
    for (int k = 0; k < inv.nstrided && hit; k++) {
        int at = rem / inv.stride[k];
        rem -= at * inv.stride[k];
        hit = at < inv.size[k];
        flat += at * inv.step[k];
    }
    return hit && rem == 0 ? flat : -1;
}

// Returns how far repeated element f lies from the first in logical order: f
// taken apart over the repeated dimensions, last fastest, times their
// row-major strides.
static int repeated_offset(constant Inverse& inv, uint f) {
    int offset = 0;
    for (int k = inv.nrepeated - 1; k >= 0; k--) {
        uint size = inv.repeated_size[k];
        offset += int(f % size) * inv.repeated_step[k];
        f /= size;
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
kernel void unview_f32(device const float* src [[buffer(0)]],
                       device float* dst [[buffer(1)]],
                       constant View& vs [[buffer(2)]],
                       constant View& vv [[buffer(3)]],
                       constant Inverse& inv [[buffer(4)]],
                       constant uint& n [[buffer(5)]],
                       uint p [[thread_position_in_grid]]) {
    if (p >= n) return;
    int flat = unview_base(vv, inv, p);
    float acc = 0.0f;
    if (flat >= 0) {
        if (inv.nrepeated == 0) {
            acc = src[offset_of(vs, flat)];
        } else if (inv.nrepeated == 1 && vs.dense) {
            // Loads UNVIEW_AHEAD elements before adding them, in order, so that
            // the loads overlap.
            int count = inv.repeated_size[0], step = inv.repeated_step[0];
            device const float* at = src + vs.offset + flat;
            int f = 0;
            for (; f + UNVIEW_AHEAD <= count; f += UNVIEW_AHEAD) {
                float x[UNVIEW_AHEAD];
                for (int j = 0; j < UNVIEW_AHEAD; j++) x[j] = at[(f + j) * step];
                for (int j = 0; j < UNVIEW_AHEAD; j++) acc += x[j];
            }
            for (; f < count; f++) acc += at[f * step];
        } else if (inv.nrepeated == 1) {
            int count = inv.repeated_size[0], step = inv.repeated_step[0];
            for (int f = 0; f < count; f++) acc += src[offset_of(vs, flat + f * step)];
        } else {
            int at[MAX_DIMS];
            int total = 1;
            for (int k = 0; k < inv.nrepeated; k++) {
                at[k] = 0;
                total *= inv.repeated_size[k];
            }
            for (int f = 0; f < total; f++) {
                acc += src[offset_of(vs, flat)];
                for (int k = inv.nrepeated - 1; k >= 0; k--) {
                    flat += inv.repeated_step[k];
                    if (++at[k] < inv.repeated_size[k]) break;
                    flat -= at[k] * inv.repeated_step[k];
                    at[k] = 0;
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
// more than one span, the span results folded by fold_spans_f32. Threadgroup b
// holds `across` output positions, those of group b / spans, adjacent positions
// in adjacent threads so that their reads coalesce, by `down` threads, each
// folding whole chunks of span b % spans of its position; the first row folds
// each round's chunk results in order, into out[p] with one span and
// out[p * spans + span] with more.
kernel void unview_chunks_f32(device const float* src [[buffer(0)]],
                              device float* out [[buffer(1)]],
                              constant View& vs [[buffer(2)]],
                              constant View& vv [[buffer(3)]],
                              constant Inverse& inv [[buffer(4)]],
                              constant uint& count [[buffer(5)]],
                              constant uint& n [[buffer(6)]],
                              constant uint& spans [[buffer(7)]],
                              uint2 block [[threadgroup_position_in_grid]],
                              uint2 t [[thread_position_in_threadgroup]],
                              uint2 size [[threads_per_threadgroup]]) {
    threadgroup float partial[REDUCE_THREADS];
    uint across = size.x, down = size.y;
    uint group = block.x / spans, span = block.x % spans;
    uint p = group * across + t.x;
    int flat = p < n ? unview_base(vv, inv, p) : -1;
    uint chunks = (count + REDUCE_CHUNK - 1) / REDUCE_CHUNK;
    uint lo = span * SPAN_CHUNKS, hi = min(chunks, lo + SPAN_CHUNKS);
    float total = 0.0f;
    for (uint first = lo; first < hi; first += down) {
        uint c = first + t.y;
        float acc = 0.0f;
        if (flat >= 0 && c < hi) {
            uint stop = min(count, (c + 1) * REDUCE_CHUNK);
            for (uint f = c * REDUCE_CHUNK; f < stop; f++) acc = acc + src[offset_of(vs, flat + repeated_offset(inv, f))];
        }
        partial[t.y * across + t.x] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t.y == 0) {
            uint rows = min(down, hi - first);
            for (uint k = 0; k < rows; k++) total = total + partial[k * across + t.x];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t.y == 0 && p < n) out[p * spans + span] = flat >= 0 ? total : 0.0f;
}

// Output element i of a batched matrix product, [..., m, k] by [..., k, n], as a
// dot product over k in index order, as the host does. dims holds m, k and n.
//
// Each batch matrix's start comes from offset_of once; rows, columns and k then
// step by the views' last two strides. The product and the sum are separate
// statements, so the compiler cannot fuse them into one rounding.
template <typename T, typename D>
kernel void matmul_serial(device const T* a [[buffer(0)]],
                          device const T* b [[buffer(1)]],
                          device D* dst [[buffer(2)]],
                          device const T* bias [[buffer(3)]],
                          constant View& va [[buffer(4)]],
                          constant View& vb [[buffer(5)]],
                          constant uint* dims [[buffer(6)]],
                          constant uint& total [[buffer(7)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= total) return;
    uint m = dims[0], k = dims[1], n = dims[2];
    uint col = i % n;
    uint row = (i / n) % m;
    uint batch = i / (m * n);
    int pa = offset_of(va, batch * m * k) + int(row) * va.strides[va.ndim - 2];
    int pb = offset_of(vb, batch * k * n) + int(col) * vb.strides[vb.ndim - 1];
    int sa = va.strides[va.ndim - 1];
    int sb = vb.strides[vb.ndim - 2];
    float acc = 0.0f;
    for (uint s = 0; s < k; s++) {
        float product = element(a, pa + int(s) * sa) * element(b, pb + int(s) * sb);
        acc = acc + product;
    }
    store(dst, i, with_bias(acc, bias, col, dims[3]));
}

// The matmul kernels for each operand type T and output type D, named for T,
// then _f32 when 16-bit operands make an F32 result.
#define MATMUL_KINDS(name, kernel)                                             \
    INSTANCE(name##_f32, kernel<float, float>)                                 \
    INSTANCE(name##_bf16, kernel<bf16, bf16>)                                  \
    INSTANCE(name##_bf16_f32, kernel<bf16, float>)                             \
    INSTANCE(name##_f16, kernel<f16, f16>)                                     \
    INSTANCE(name##_f16_f32, kernel<f16, float>)

MATMUL_KINDS(matmul, matmul_serial)

// Split-K matrix products, for when one thread per output leaves the GPU idle, as
// in a matrix-vector product.
//
// A threadgroup owns COLS adjacent output columns of one output row, with SLICES
// threads per column. k is cut into chunks of CHUNK elements at fixed offsets, so
// a chunk boundary never depends on k, m or n. Each thread sums whole chunks in
// index order, and adjacent threads read adjacent columns of b, so reads coalesce.
#define COLS 32
#define SLICES 8
#define CHUNK 64

// Returns the sum of chunk c of the dot product for one output, in index order.
template <typename T>
static float chunk_sum(device const T* a, device const T* b, int pa, int pb,
                       int sa, int sb, uint k, uint c) {
    float acc = 0.0f;
    uint stop = min(k, (c + 1) * CHUNK);
    for (uint s = c * CHUNK; s < stop; s++) {
        float product = element(a, pa + int(s) * sa) * element(b, pb + int(s) * sb);
        acc = acc + product;
    }
    return acc;
}

// Deterministic: in each pass the SLICES threads of a column compute SLICES
// consecutive chunks, and the first thread adds them to the column's total in
// chunk order. The total is therefore ((c0 + c1) + c2) + ..., whatever the
// threadgroup size; extra chunks past k add exact zeros.
template <typename T, typename D>
kernel void matmul_split(device const T* a [[buffer(0)]],
                         device const T* b [[buffer(1)]],
                         device D* dst [[buffer(2)]],
                         device const T* bias [[buffer(3)]],
                         constant View& va [[buffer(4)]],
                         constant View& vb [[buffer(5)]],
                         constant uint* dims [[buffer(6)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint2 tid [[thread_position_in_threadgroup]]) {
    threadgroup float partial[SLICES][COLS];
    uint m = dims[0], k = dims[1], n = dims[2];
    uint lane = tid.x, slice = tid.y;
    uint col = group.x * COLS + lane;
    uint out_row = group.y;
    uint batch = out_row / m, row = out_row % m;
    bool live = col < n;
    int pa = offset_of(va, batch * m * k) + int(row) * va.strides[va.ndim - 2];
    int pb = live ? offset_of(vb, batch * k * n) + int(col) * vb.strides[vb.ndim - 1] : 0;
    int sa = va.strides[va.ndim - 1];
    int sb = vb.strides[vb.ndim - 2];
    uint chunks = (k + CHUNK - 1) / CHUNK;
    float total = 0.0f;
    for (uint first = 0; first < chunks; first += SLICES) {
        uint c = first + slice;
        partial[slice][lane] = live && c < chunks ? chunk_sum(a, b, pa, pb, sa, sb, k, c) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (slice == 0) {
            for (uint t = 0; t < SLICES; t++) total = total + partial[t][lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (slice == 0 && live) store(dst, out_row * n + col, with_bias(total, bias, col, dims[3]));
}

MATMUL_KINDS(matmul_split, matmul_split)

// Tiled matrix products, for when there are enough rows to share operands.
//
// A threadgroup owns a BM x BN block of outputs of one batch matrix, and each of
// its (BM / TM) x (BN / TN) threads a TM x TN patch, whose rows and columns are
// strided by the thread grid so that neighbouring threads read neighbouring
// memory. k is walked in tiles of BK, which divides CHUNK: the threads first copy
// a BM x BK tile of a and a BK x BN tile of b into threadgroup memory, each
// element once, then every thread reads its operands from there.
//
// Bit-identical to matmul_split, so the two can be chosen by speed alone:
// each output sums every chunk of CHUNK in index order from zero, and adds the
// chunk sums to its total in chunk order, never reading past k; it then adds the
// exact zero split-K adds for chunks past k when their number is not a multiple
// of SLICES, which turns a total of -0 into +0 as split-K does.
template <typename T, typename D, uint BM, uint BN, uint BK, uint TM, uint TN>
kernel void matmul_tiled(device const T* a [[buffer(0)]],
                         device const T* b [[buffer(1)]],
                         device D* dst [[buffer(2)]],
                         device const T* bias [[buffer(3)]],
                         constant View& va [[buffer(4)]],
                         constant View& vb [[buffer(5)]],
                         constant uint* dims [[buffer(6)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint3 tid [[thread_position_in_threadgroup]]) {
    constexpr uint TX = BN / TN, TY = BM / TM, THREADS = TX * TY;
    // a's tile is stored k-major and b's row-major, each row padded by one, so
    // that the reads of the inner loop and most stores avoid bank conflicts.
    threadgroup float as[BK * (BM + 1)];
    threadgroup float bs[BK * (BN + 1)];
    uint m = dims[0], k = dims[1], n = dims[2];
    uint batch = group.z, row0 = group.y * BM, col0 = group.x * BN;
    uint t = tid.y * TX + tid.x;
    int pa = offset_of(va, batch * m * k);
    int pb = offset_of(vb, batch * k * n);
    int ra = va.strides[va.ndim - 2], sa = va.strides[va.ndim - 1];
    int sb = vb.strides[vb.ndim - 2], cb = vb.strides[vb.ndim - 1];
    float total[TM][TN];
    float partial[TM][TN];
    for (uint i = 0; i < TM; i++) {
        for (uint j = 0; j < TN; j++) {
            total[i][j] = 0.0f;
            partial[i][j] = 0.0f;
        }
    }
    for (uint k0 = 0; k0 < k; k0 += BK) {
        uint width = min(BK, k - k0);
        // Copies the tiles, walking whichever index is contiguous in memory
        // fastest across threads, and zero outside the matrices.
        for (uint e = t; e < BM * BK; e += THREADS) {
            uint r = sa == 1 ? e / BK : e % BM;
            uint s = sa == 1 ? e % BK : e / BM;
            bool inside = row0 + r < m && s < width;
            as[s * (BM + 1) + r] = inside ? element(a, pa + int(row0 + r) * ra + int(k0 + s) * sa) : 0.0f;
        }
        for (uint e = t; e < BK * BN; e += THREADS) {
            uint s = cb == 1 ? e / BN : e % BK;
            uint c = cb == 1 ? e % BN : e / BK;
            bool inside = col0 + c < n && s < width;
            bs[s * (BN + 1) + c] = inside ? element(b, pb + int(k0 + s) * sb + int(col0 + c) * cb) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0; s < width; s++) {
            float x[TM], y[TN];
            for (uint i = 0; i < TM; i++) x[i] = as[s * (BM + 1) + tid.y + i * TY];
            for (uint j = 0; j < TN; j++) y[j] = bs[s * (BN + 1) + tid.x + j * TX];
            for (uint i = 0; i < TM; i++) {
                for (uint j = 0; j < TN; j++) {
                    float product = x[i] * y[j];
                    partial[i][j] = partial[i][j] + product;
                }
            }
        }
        if ((k0 + BK) % CHUNK == 0 || k0 + BK >= k) {
            for (uint i = 0; i < TM; i++) {
                for (uint j = 0; j < TN; j++) {
                    total[i][j] = total[i][j] + partial[i][j];
                    partial[i][j] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint chunks = (k + CHUNK - 1) / CHUNK;
    bool padded = chunks % SLICES != 0;
    for (uint i = 0; i < TM; i++) {
        uint row = row0 + tid.y + i * TY;
        for (uint j = 0; j < TN; j++) {
            uint col = col0 + tid.x + j * TX;
            if (row < m && col < n) {
                uint out = (batch * m + row) * n + col;
                float value = padded ? total[i][j] + 0.0f : total[i][j];
                store(dst, out, with_bias(value, bias, col, dims[3]));
            }
        }
    }
}

// Tiled products in two passes, for when there are too few blocks of outputs to
// fill the GPU, as in a weight's gradient, [m, k]·[k, n] with long k and small m
// and n.
//
// The first pass gives each threadgroup a BM x BN block of outputs of one batch
// matrix, as matmul_tiled does, and a run of dims[3] chunks of CHUNK along k. It
// sums each chunk as matmul_tiled does and writes the chunk sums to scratch,
// [batch][chunk][row][column]. The second pass, matmul_chunk_sums_f32, adds each
// output's chunk sums in chunk order from zero.
//
// Bit-identical to matmul_tiled, and so to matmul_split: the same chunk
// sums, added in the same order, with the same exact zero add at the end.
template <typename T, uint BM, uint BN, uint BK, uint TM, uint TN>
kernel void matmul_tiled_chunks(device const T* a [[buffer(0)]],
                                device const T* b [[buffer(1)]],
                                device float* scratch [[buffer(2)]],
                                constant View& va [[buffer(3)]],
                                constant View& vb [[buffer(4)]],
                                constant uint* dims [[buffer(5)]],
                                uint3 group [[threadgroup_position_in_grid]],
                                uint3 tid [[thread_position_in_threadgroup]]) {
    constexpr uint TX = BN / TN, TY = BM / TM, THREADS = TX * TY;
    threadgroup float as[BK * (BM + 1)];
    threadgroup float bs[BK * (BN + 1)];
    uint m = dims[0], k = dims[1], n = dims[2], run = dims[3];
    uint chunks = (k + CHUNK - 1) / CHUNK, runs = (chunks + run - 1) / run;
    uint batch = group.z / runs, first = group.z % runs * run;
    uint row0 = group.y * BM, col0 = group.x * BN;
    uint t = tid.y * TX + tid.x;
    int pa = offset_of(va, batch * m * k);
    int pb = offset_of(vb, batch * k * n);
    int ra = va.strides[va.ndim - 2], sa = va.strides[va.ndim - 1];
    int sb = vb.strides[vb.ndim - 2], cb = vb.strides[vb.ndim - 1];
    float partial[TM][TN];
    for (uint i = 0; i < TM; i++) {
        for (uint j = 0; j < TN; j++) partial[i][j] = 0.0f;
    }
    uint stop = min(k, (first + run) * CHUNK);
    for (uint k0 = first * CHUNK; k0 < stop; k0 += BK) {
        uint width = min(BK, k - k0);
        for (uint e = t; e < BM * BK; e += THREADS) {
            uint r = sa == 1 ? e / BK : e % BM;
            uint s = sa == 1 ? e % BK : e / BM;
            bool inside = row0 + r < m && s < width;
            as[s * (BM + 1) + r] = inside ? element(a, pa + int(row0 + r) * ra + int(k0 + s) * sa) : 0.0f;
        }
        for (uint e = t; e < BK * BN; e += THREADS) {
            uint s = cb == 1 ? e / BN : e % BK;
            uint c = cb == 1 ? e % BN : e / BK;
            bool inside = col0 + c < n && s < width;
            bs[s * (BN + 1) + c] = inside ? element(b, pb + int(k0 + s) * sb + int(col0 + c) * cb) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0; s < width; s++) {
            float x[TM], y[TN];
            for (uint i = 0; i < TM; i++) x[i] = as[s * (BM + 1) + tid.y + i * TY];
            for (uint j = 0; j < TN; j++) y[j] = bs[s * (BN + 1) + tid.x + j * TX];
            for (uint i = 0; i < TM; i++) {
                for (uint j = 0; j < TN; j++) {
                    float product = x[i] * y[j];
                    partial[i][j] = partial[i][j] + product;
                }
            }
        }
        if ((k0 + BK) % CHUNK == 0 || k0 + BK >= k) {
            uint c = k0 / CHUNK;
            for (uint i = 0; i < TM; i++) {
                uint row = row0 + tid.y + i * TY;
                for (uint j = 0; j < TN; j++) {
                    uint col = col0 + tid.x + j * TX;
                    if (row < m && col < n) scratch[((batch * chunks + c) * m + row) * n + col] = partial[i][j];
                    partial[i][j] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Output i of a product whose chunk sums matmul_tiled_chunks wrote: the sums
// added in chunk order from zero, then the exact zero split-K adds for chunks
// past k when their number is not a multiple of SLICES, then the bias. dims
// holds m, k, n and whether there is a bias.
template <typename T, typename D>
kernel void matmul_chunk_sums(device const float* scratch [[buffer(0)]],
                              device D* dst [[buffer(1)]],
                              device const T* bias [[buffer(2)]],
                                  constant uint* dims [[buffer(3)]],
                                  constant uint& total [[buffer(4)]],
                                  uint i [[thread_position_in_grid]]) {
    if (i >= total) return;
    uint m = dims[0], k = dims[1], n = dims[2];
    uint col = i % n, row = (i / n) % m, batch = i / (m * n);
    uint chunks = (k + CHUNK - 1) / CHUNK;
    float sum = 0.0f;
    for (uint c = 0; c < chunks; c++) sum = sum + scratch[((batch * chunks + c) * m + row) * n + col];
    float out = chunks % SLICES != 0 ? sum + 0.0f : sum;
    store(dst, i, with_bias(out, bias, col, dims[3]));
}

MATMUL_KINDS(matmul_chunk_sums, matmul_chunk_sums)

INSTANCE(matmul_tiled_chunks_64x64_f32, matmul_tiled_chunks<float, 64, 64, 32, 4, 4>)
INSTANCE(matmul_tiled_chunks_64x64_bf16, matmul_tiled_chunks<bf16, 64, 64, 32, 4, 4>)
INSTANCE(matmul_tiled_chunks_64x64_f16, matmul_tiled_chunks<f16, 64, 64, 32, 4, 4>)

// The tiled kernels for operands T and output D, as
// matmul_tiled_{BM}x{BN}_{type}.
#define TILED_KERNELS(T, D, type)                                                  \
    INSTANCE(matmul_tiled_32x32_##type, matmul_tiled<T, D, 32, 32, 64, 4, 4>)      \
    INSTANCE(matmul_tiled_64x64_##type, matmul_tiled<T, D, 64, 64, 32, 4, 4>)      \
    INSTANCE(matmul_tiled_32x64_##type, matmul_tiled<T, D, 32, 64, 32, 4, 4>)

TILED_KERNELS(float, float, f32)
TILED_KERNELS(bf16, bf16, bf16)
TILED_KERNELS(bf16, float, bf16_f32)
TILED_KERNELS(f16, f16, f16)
TILED_KERNELS(f16, float, f16_f32)

// Block formats (Q8_0, Q4_0, Q4_1, Q4_K), as ggml stores them: per block of 32,
// an F16 scale d (and for Q4_1 an F16 minimum m), then the quantised values.
// Q4_K's blocks of 256 hold eight groups of 32 (see group_scales), whose nibbles
// lie two groups to 32 bytes, the even one in the low halves. Where a kernel
// counts blocks of 32, those are Q4_K's groups. Each kernel computes what the
// host's `Quant` computes, operation for operation.

// Returns element j of a row of blocks starting at p.
static float block_value(device const uchar* p, constant Blocks& b, uint j) {
    if (b.kind == Q4_K) {
        device const uchar* block = p + (j / 256) * b.bytes;
        uint g = j / 32 % 8, packed = block[16 + g / 2 * 32 + j % 32];
        Scales by = group_scales(block, g);
        return by.scale * float(packed >> g % 2 * 4 & 0x0f) + by.minimum;
    }
    device const uchar* block = p + (j / 32) * b.bytes;
    uint at = j % 32;
    if (b.kind == 0) return float(as_type<char>(block[2 + at])) * block_half(block);
    uint packed = block[(b.kind == 1 ? 2 : 4) + at % 16];
    uint q = at < 16 ? (packed & 0x0f) : (packed >> 4);
    if (b.kind == 1) return float(int(q) - 8) * block_half(block);
    return block_half(block) * float(q) + block_half(block + 2);
}

// Gather from a block-format table: one thread per output element, the rows
// dequantised as they are read.
kernel void gather_blocks_f32(device const uchar* table [[buffer(0)]],
                              device const int* ids [[buffer(1)]],
                              device float* dst [[buffer(2)]],
                              device atomic_int* errors [[buffer(3)]],
                              constant Blocks& b [[buffer(4)]],
                              constant View& vi [[buffer(5)]],
                              constant uint& width [[buffer(6)]],
                              constant int& rows [[buffer(7)]],
                              constant uint& n [[buffer(8)]],
                              uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    int id = ids[offset_of(vi, i / width)];
    if (id < 0 || id >= rows) {
        report(errors, id, rows);
        dst[i] = 0.0f;
        return;
    }
    device const uchar* row = table + b.offset + uint(id) * row_bytes(b, width);
    dst[i] = block_value(row, b, i % width);
}

// Quantises each block of 32 activations to 8 bits, as the host's
// `quantize_activations` does: one SIMD group per block of the rows read
// through vx, a lane per activation, writing the F16-rounded scale, d·Σq
// rounded to F16, and the values. Dispatched as 32 threads a block, in
// threadgroups of a multiple of 32, so each SIMD group holds one block. The
// largest magnitude and the integer sum are exact in any order, so the bits
// are those of a serial loop.
kernel void quantize_rows_q8_f32(device const float* x [[buffer(0)]],
                                 device float* scales [[buffer(1)]],
                                 device float* sums [[buffer(2)]],
                                 device char* qs [[buffer(3)]],
                                 constant View& vx [[buffer(4)]],
                                 constant uint& blocks [[buffer(5)]],
                                 uint i [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (i >= blocks * 32) return;
    uint block = i / 32;
    float v = x[offset_of(vx, i)];
    float amax = simd_max(fabs(v));
    float d = amax / 127.0f;
    float id = d == 0.0f ? 0.0f : 1.0f / d;
    char q = char(round(v * id));
    qs[i] = q;
    int total = simd_sum(int(q));
    if (lane == 0) {
        scales[block] = float(half(d));
        sums[block] = float(half(float(total) * d));
    }
}

// Quantises activations for Q4_K weights as the host's `quantize_halves` does:
// each 128 values, half a block, share a scale, found as in quantize_rows_q8_f32
// by a SIMD group whose threads have four values each, and each 32 values have
// their sum, a whole number, in sums. After all the sums come the same ones as two
// signed bytes each, low and high, of 128 · high + low, for the matrix units.
// Dispatched as 8 threads to 32 values.
kernel void quantize_halves_q8_f32(device const float* x [[buffer(0)]],
                                   device float* scales [[buffer(1)]],
                                   device short* sums [[buffer(2)]],
                                   device char* qs [[buffer(3)]],
                                   constant View& vx [[buffer(4)]],
                                   constant uint& blocks [[buffer(5)]],
                                   uint i [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    if (i >= blocks * 8) return;
    float v[4];
    for (uint j = 0; j < 4; j++) v[j] = x[offset_of(vx, i * 4 + j)];
    float amax = simd_max(max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))));
    float d = amax / 127.0f;
    float id = d == 0.0f ? 0.0f : 1.0f / d;
    float total = 0.0f;
    for (uint j = 0; j < 4; j++) {
        char q = char(round(v[j] * id));
        qs[i * 4 + j] = q;
        total += float(q);
    }
    for (uint mask = 4; mask > 0; mask /= 2) total += simd_shuffle(total, ushort(lane ^ mask));
    if (lane % 8 == 0) {
        int sum = int(total), high = (sum + 64) >> 7;
        device char* split = (device char*)(sums + blocks) + i / 8 * 2;
        sums[i / 8] = short(sum);
        split[0] = char(sum - high * 128);
        split[1] = char(high);
    }
    if (lane == 0) scales[i / 32] = float(half(d));
}

// Returns the contribution of one block of a weight row, at p, to an output:
// its integer dot product with the block's quantised activations, qb, times
// both scales, plus m · d·Σq for Q4_1, with the host's expressions, so that
// adding the contributions in block order gives the host's bits.
static float block_contribution(device const uchar* p, device const char* qb, float sx, float mx, uint kind) {
    if (kind == 0) {
        int total = 0;
        for (uint j = 0; j < 32; j++) total += int(as_type<char>(p[2 + j])) * int(qb[j]);
        return float(total) * (block_half(p) * sx);
    }
    int low = 0, high = 0;
    uint base = kind == 1 ? 2 : 4;
    int offset = kind == 1 ? 8 : 0;
    for (uint j = 0; j < 16; j++) {
        uint packed = p[base + j];
        low += (int(packed & 0x0f) - offset) * int(qb[j]);
        high += (int(packed >> 4) - offset) * int(qb[j + 16]);
    }
    if (kind == 1) return float(low + high) * block_half(p) * sx;
    return (block_half(p) * sx) * float(low + high) + block_half(p + 2) * mx;
}

// Returns an output of a product by Q4_K weights: of the weight row at p, of
// `blocks` groups of 32 values, with a row's quantised activations, its halves'
// contributions added in order.
static float q4_k_output(device const uchar* p, device const float* scales, device const short* sums,
                         device const char* qs, uint bytes, uint blocks) {
    float sum = 0.0f;
    for (uint first = 0; first < blocks; first += HALF_GROUPS) {
        device const uchar* block = p + first / 8 * bytes;
        uint half_at = first / HALF_GROUPS % 2;
        float4 s = group_codes(block, half_at, 0), t = group_codes(block, half_at, 1);
        float whole = 0.0f, low = 0.0f;
        for (uint g = 0; g < HALF_GROUPS; g++) {
            device const uchar* packed = block + 16 + half_at * 64 + g / 2 * 32;
            int total = 0;
            for (uint j = 0; j < 32; j++) total += int(packed[j] >> g % 2 * 4 & 0x0f) * int(qs[(first + g) * 32 + j]);
            whole += s[g] * float(total);
            low += t[g] * float(sums[first + g]);
        }
        sum += half_contribution(block_half(block), block_half(block + 2), scales[first / HALF_GROUPS], whole, low);
    }
    return sum;
}

// x · wᵀ for a block-format weight: one thread per output, adding its blocks'
// contributions in order. For products with outputs enough to fill the GPU.
// dims is (n, k, biased). Weights in Q4_K take the activations of
// quantize_halves_q8_f32, whose sums are 16-bit whole numbers, as in every
// kernel for them, and others those of quantize_rows_q8_f32.
kernel void block_matmul_f32(device const uchar* w [[buffer(0)]],
                             device const float* scales [[buffer(1)]],
                             device const float* sums [[buffer(2)]],
                             device const char* qs [[buffer(3)]],
                             device float* dst [[buffer(4)]],
                             device const float* bias [[buffer(5)]],
                             constant Blocks& b [[buffer(6)]],
                             constant uint3& dims [[buffer(7)]],
                             constant uint& count [[buffer(8)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    uint n = dims.x, k = dims.y, blocks = k / 32;
    uint row = i / n, col = i % n;
    device const uchar* weights = w + b.offset + col * row_bytes(b, k);
    device const char* y = qs + row * k;
    float sum = 0.0f;
    if (b.kind == Q4_K) {
        sum = q4_k_output(weights, scales + row * (blocks / HALF_GROUPS), (device const short*)sums + row * blocks, y, b.bytes, blocks);
    } else {
        for (uint block = 0; block < blocks; block++)
            sum += block_contribution(weights + block * b.bytes, y + block * 32, scales[row * blocks + block],
                                      sums[row * blocks + block], b.kind);
    }
    dst[i] = with_bias(sum, bias, col, dims.z);
}

// Outputs of a tile of a quantised matmul, rows by columns, the blocks of 32
// values it takes at a time, and the side of each thread's patch of outputs.
#define TILE_ROWS 64u
#define TILE_COLS 64u
#define TILE_BLOCKS 4u
#define TILE_SIDE 4u

// x · wᵀ for a block-format weight and many rows: one threadgroup per
// TILE_ROWS x TILE_COLS outputs, and one thread per TILE_SIDE x TILE_SIDE patch
// of them, strided by the thread grid. It walks k by TILE_BLOCKS blocks:
//
// 1. The threads copy those blocks of the tile's activations and weights into
//    threadgroup memory, each word once, nibbles widened to bytes, with their
//    scales.
// 2. Each thread adds each block's contribution to each of its outputs.
//
// A block's dot product is summed in floats: every product and partial sum is
// an integer below 2^24, so each is exact in any order. Contributions are
// added in block order from zero with block_contribution's expressions, so the
// bits are those of block_matmul_f32. The weights must start at an even byte
// offset.
//
// With GROUPED, for Q4_K, its groups count as blocks, two of which share each
// word. The four of a stage are half a block: each thread adds their sums times
// their codes, whole numbers, and then the half's contribution.
template <bool GROUPED>
kernel void block_matmul_tiled(device const uchar* w [[buffer(0)]],
                               device const float* scales [[buffer(1)]],
                               device const float* sums [[buffer(2)]],
                               device const char* qs [[buffer(3)]],
                               device float* dst [[buffer(4)]],
                               device const float* bias [[buffer(5)]],
                               constant Blocks& b [[buffer(6)]],
                               constant uint3& dims [[buffer(7)]],
                               constant uint& count [[buffer(8)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint2 tid [[thread_position_in_threadgroup]]) {
    constexpr uint TX = TILE_COLS / TILE_SIDE, TY = TILE_ROWS / TILE_SIDE, THREADS = TX * TY;
    // Word by word, each word's row padded by one, so that the reads of the
    // inner loop avoid bank conflicts.
    threadgroup uint as[TILE_BLOCKS * 8 * (TILE_ROWS + 1)];
    threadgroup uint bs[TILE_BLOCKS * 8 * (TILE_COLS + 1)];
    threadgroup float a_scales[TILE_BLOCKS * (TILE_ROWS + 1)];
    threadgroup float a_sums[TILE_BLOCKS * (TILE_ROWS + 1)];
    threadgroup float b_scales[TILE_BLOCKS * (TILE_COLS + 1)];
    threadgroup float b_minimums[TILE_BLOCKS * (TILE_COLS + 1)];
    // The codes of a stage's groups, those of the scales and then the minimums.
    threadgroup float4 b_codes[GROUPED ? 2 * TILE_COLS : 1];
    uint n = dims.x, k = dims.y, m = count / n, blocks = k / 32;
    uint row0 = group.y * TILE_ROWS, col0 = group.x * TILE_COLS;
    uint rows = min(TILE_ROWS, m - row0), cols = min(TILE_COLS, n - col0);
    uint t = tid.y * TX + tid.x;
    // A stored block's words of quantised values, and the bytes before them. A
    // pair of Q4_K's groups shares eight words, four for each.
    uint words = b.kind == 0 ? 8 : 4, head = b.kind == 2 ? 4 : 2, stride = row_bytes(b, k);
    float total[TILE_SIDE][TILE_SIDE];
    for (uint i = 0; i < TILE_SIDE; i++)
        for (uint j = 0; j < TILE_SIDE; j++) total[i][j] = 0.0f;
    for (uint first = 0; first < blocks; first += TILE_BLOCKS) {
        uint run = min(TILE_BLOCKS, blocks - first);
        for (uint e = t; e < rows * TILE_BLOCKS * 8; e += THREADS) {
            uint r = e / (TILE_BLOCKS * 8), s = e % (TILE_BLOCKS * 8);
            if (s < run * 8) as[s * (TILE_ROWS + 1) + r] = ((device const uint*)(qs + (row0 + r) * k + first * 32))[s];
        }
        for (uint e = t; e < rows * TILE_BLOCKS; e += THREADS) {
            uint r = e / TILE_BLOCKS, c = e % TILE_BLOCKS, at = (row0 + r) * blocks + first + c;
            if (GROUPED) {
                a_sums[c * (TILE_ROWS + 1) + r] = float(((device const short*)sums)[at]);
                if (c == 0) a_scales[r] = scales[at / HALF_GROUPS];
            } else if (c < run) {
                a_scales[c * (TILE_ROWS + 1) + r] = scales[at];
                a_sums[c * (TILE_ROWS + 1) + r] = sums[at];
            }
        }
        for (uint e = t; e < cols * TILE_BLOCKS * words; e += THREADS) {
            uint col = e / (TILE_BLOCKS * words), c = e / words % TILE_BLOCKS, s = e % words;
            device const uchar* row = w + b.offset + (col0 + col) * stride;
            if (GROUPED) {
                s = e % 8;
                c = c / 2 * 2;
            }
            if (c >= run) continue;
            uint block = first + c;
            device const ushort* h = (device const ushort*)(
                GROUPED ? row + block / 8 * b.bytes + 16 + block % 8 * 16 + 4 * s : row + block * b.bytes + head + 4 * s);
            uint word = uint(h[0]) | uint(h[1]) << 16, to = (c * 8 + s) * (TILE_COLS + 1) + col;
            if (b.kind == 0) {
                bs[to] = word;
            } else {
                bs[to] = word & 0x0f0f0f0fu;
                bs[to + (GROUPED ? 8 : 4) * (TILE_COLS + 1)] = (word >> 4) & 0x0f0f0f0fu;
            }
        }
        for (uint e = t; e < cols * TILE_BLOCKS; e += THREADS) {
            uint col = e / TILE_BLOCKS, c = e % TILE_BLOCKS;
            if (c >= run) continue;
            uint block = first + c;
            device const uchar* row = w + b.offset + (col0 + col) * stride;
            if (GROUPED) {
                device const uchar* p = row + first / 8 * b.bytes;
                if (c < 2) b_codes[c * TILE_COLS + col] = group_codes(p, first / HALF_GROUPS % 2, c);
                if (c == 2) b_scales[col] = block_half(p);
                if (c == 3) b_minimums[col] = block_half(p + 2);
                continue;
            }
            device const uchar* p = row + block * b.bytes;
            b_scales[c * (TILE_COLS + 1) + col] = block_half(p);
            b_minimums[c * (TILE_COLS + 1) + col] = b.kind == 2 ? block_half(p + 2) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float whole[TILE_SIDE][TILE_SIDE], low_sum[TILE_SIDE][TILE_SIDE];
        for (uint i = 0; GROUPED && i < TILE_SIDE; i++)
            for (uint j = 0; j < TILE_SIDE; j++) whole[i][j] = low_sum[i][j] = 0.0f;
        for (uint c = 0; c < run; c++) {
            float sum[TILE_SIDE][TILE_SIDE], x_sum[TILE_SIDE];
            for (uint i = 0; i < TILE_SIDE; i++) {
                x_sum[i] = 0.0f;
                for (uint j = 0; j < TILE_SIDE; j++) sum[i][j] = 0.0f;
            }
            for (uint s = 0; s < 8; s++) {
                float4 x[TILE_SIDE], y[TILE_SIDE];
                for (uint i = 0; i < TILE_SIDE; i++) {
                    x[i] = float4(as_type<char4>(as[(c * 8 + s) * (TILE_ROWS + 1) + tid.y + i * TY]));
                    x_sum[i] += x[i].x + x[i].y + x[i].z + x[i].w;
                }
                for (uint j = 0; j < TILE_SIDE; j++)
                    y[j] = float4(as_type<char4>(bs[(c * 8 + s) * (TILE_COLS + 1) + tid.x + j * TX]));
                for (uint i = 0; i < TILE_SIDE; i++)
                    for (uint j = 0; j < TILE_SIDE; j++) sum[i][j] += dot(x[i], y[j]);
            }
            if (GROUPED) {
                for (uint j = 0; j < TILE_SIDE; j++) {
                    float code = b_codes[tid.x + j * TX][c], minimum = b_codes[TILE_COLS + tid.x + j * TX][c];
                    for (uint i = 0; i < TILE_SIDE; i++) {
                        whole[i][j] += code * sum[i][j];
                        low_sum[i][j] += minimum * a_sums[c * (TILE_ROWS + 1) + tid.y + i * TY];
                    }
                }
                continue;
            }
            float d[TILE_SIDE], low[TILE_SIDE];
            for (uint j = 0; j < TILE_SIDE; j++) {
                d[j] = b_scales[c * (TILE_COLS + 1) + tid.x + j * TX];
                low[j] = b_minimums[c * (TILE_COLS + 1) + tid.x + j * TX];
            }
            for (uint i = 0; i < TILE_SIDE; i++) {
                float sx = a_scales[c * (TILE_ROWS + 1) + tid.y + i * TY];
                float mx = a_sums[c * (TILE_ROWS + 1) + tid.y + i * TY];
                for (uint j = 0; j < TILE_SIDE; j++) {
                    float part;
                    if (b.kind == 0) part = sum[i][j] * (d[j] * sx);
                    else if (b.kind == 1) part = (sum[i][j] - 8.0f * x_sum[i]) * d[j] * sx;
                    else part = (d[j] * sx) * sum[i][j] + low[j] * mx;
                    total[i][j] += part;
                }
            }
        }
        for (uint i = 0; GROUPED && i < TILE_SIDE; i++)
            for (uint j = 0; j < TILE_SIDE; j++) {
                uint col = tid.x + j * TX;
                total[i][j] += half_contribution(b_scales[col], b_minimums[col], a_scales[tid.y + i * TY], whole[i][j], low_sum[i][j]);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < TILE_SIDE; i++) {
        uint r = tid.y + i * TY;
        for (uint j = 0; j < TILE_SIDE; j++) {
            uint col = tid.x + j * TX;
            if (r < rows && col < cols) dst[(row0 + r) * n + col0 + col] = with_bias(total[i][j], bias, col0 + col, dims.z);
        }
    }
}

INSTANCE(block_matmul_tiled_f32, block_matmul_tiled<false>)
INSTANCE(block_matmul_tiled_q4_k, block_matmul_tiled<true>)

// The most outputs a SIMD group of block_matmul_unordered_f32 computes.
#define LANE_OUTPUTS 8

// A block's 32 quantised activations y, as floats placed and scaled for the
// nibbles of a 16-bit weight word read in place: y[2i] at v[i], y[2i + 1] /
// 256 at v[8 + i], y[2i + 16] / 16 at v[16 + i] and y[2i + 17] / 4096 at
// v[24 + i]; and Σy. Scaling by a power of two is exact, so each masked
// nibble times its entry is the integer product q·y exactly.
struct Nibbles {
    float v[32];
    float sum;
};

// Returns the activations of the block at qb as Nibbles.
static Nibbles nibbles_at(device const char* qb) {
    Nibbles a;
    float sum = 0.0f;
    for (uint i = 0; i < 8; i++) {
        float e0 = float(qb[2 * i]), e1 = float(qb[2 * i + 1]), e2 = float(qb[2 * i + 16]), e3 = float(qb[2 * i + 17]);
        a.v[i] = e0;
        a.v[8 + i] = e1 * 0.00390625f;
        a.v[16 + i] = e2 * 0.0625f;
        a.v[24 + i] = e3 * 0.000244140625f;
        sum += e0 + e1 + e2 + e3;
    }
    a.sum = sum;
    return a;
}

// Returns block_contribution's value for the Q4_0 or Q4_1 block at p, which
// is 2-byte aligned. The integer dot product is summed in floats: every
// product and partial sum is an integer below 2^24, so each is exact in any
// order, and Σ(q - 8)·y is Σq·y - 8·Σy exactly. The expressions after it are
// the host's.
static float nibble_contribution(device const uchar* p, Nibbles a, float sx, float mx, uint kind) {
    device const ushort* h = (device const ushort*)(p + (kind == 1 ? 2 : 4));
    float acc = 0.0f;
    for (uint i = 0; i < 8; i++) {
        uint word = h[i];
        acc += float(word & 0x000fu) * a.v[i] + float(word & 0x0f00u) * a.v[8 + i] +
               float(word & 0x00f0u) * a.v[16 + i] + float(word & 0xf000u) * a.v[24 + i];
    }
    if (kind == 1) {
        float total = acc - 8.0f * a.sum;
        return total * block_half(p) * sx;
    }
    return (block_half(p) * sx) * acc + block_half(p + 2) * mx;
}

// x · wᵀ for a block-format weight with few outputs: one SIMD group per
// output, `groups` a threadgroup. Lane l computes the contributions of blocks
// l, l + 32 and so on, each whole; then, 32 blocks at a time, every lane reads
// the contributions from their lanes in block order and adds them, as the
// host does. A group past the last output computes the last one and writes
// nothing.
kernel void block_matmul_lanes_f32(device const uchar* w [[buffer(0)]],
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
    uint row = i / n, col = i % n;
    device const uchar* weights = w + b.offset + col * blocks * b.bytes;
    float sum = 0.0f;
    for (uint start = 0; start < blocks; start += 32) {
        uint block = start + lane;
        float mine = 0.0f;
        if (block < blocks)
            mine = block_contribution(weights + block * b.bytes, qs + row * k + block * 32, scales[row * blocks + block],
                                      sums[row * blocks + block], b.kind);
        uint run = min(blocks - start, 32u);
        for (uint j = 0; j < 32; j++) {
            float value = simd_shuffle(mine, ushort(j));
            if (j < run) sum += value;
        }
    }
    if (output < count && lane == 0) dst[output] = with_bias(sum, bias, col, dims.z);
}

// block_matmul_lanes_f32 for Q4_K, whose pairs of groups share 32 bytes, one
// group's values in the low halves and the next one's in the high. Lane l takes
// the half-pairs l, l + 32 and so on, 16 bytes each, four of which make half a
// block:
//
// 1. It reads them as 16-bit words and masks each word's four values in place,
//    multiplies them by their activations, and sums by place in the word. A
//    sum is a multiple of its place's power of two, below 2^24 times it, so it
//    is exact in F32, and so is taking the power out. It adds the two groups'
//    sums times their codes, and multiplies the minimum's code of one of the
//    half's groups by the sum of its activations.
// 2. The four lanes of a half, which are a quad group, add their whole numbers
//    together.
// 3. The halves' contributions are added in order.
//
// The weights must start at a multiple of 4 bytes.
kernel void block_matmul_lanes_q4_k(device const uchar* w [[buffer(0)]],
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
        // The lane's share of its half's two whole numbers, and the block's scales.
        float2 whole = float2(0.0f, 0.0f);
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
            uint half_at = block / HALF_GROUPS % 2;
            uint codes = packed_codes(p, half_at, 0) >> place / 2 * 16;
            whole.x = float(codes & 0xffu) * (s0 + s2 / 256.0f) + float(codes >> 8 & 0xffu) * (s1 / 16.0f + s3 / 4096.0f);
            whole.y = float(packed_codes(p, half_at, 1) >> place * 8 & 0xffu) * float(sums[row * blocks + block]);
            d = block_half(p);
            dm = block_half(p + 2);
        }
        whole = quad_sum(whole);
        float mine = 0.0f;
        if (block < blocks) mine = half_contribution(d, dm, scales[(row * blocks + block) / HALF_GROUPS], whole.x, whole.y);
        uint run = min(blocks - start, 32u);
        for (uint j = 0; j < 32; j += HALF_GROUPS) {
            float value = simd_shuffle(mine, ushort(j));
            if (j < run) sum += value;
        }
    }
    if (output < count && lane == 0) dst[output] = with_bias(sum, bias, col, dims.z);
}

// Returns the sum of the BYTES bytes at p, a count fixed at compile time, as
// block_contribution's are, so that the loads compile alike.
template <uint BYTES>
static int fold_bytes(device const uchar* p) {
    int total = 0;
    for (uint j = 0; j < BYTES; j++) total += p[j];
    return total;
}

// For measurement only: block_matmul_lanes_f32 with the arithmetic taken out.
// Each lane reads the same bytes of its blocks, activations, scales and d·Σq,
// in the same order, but adds them together with one integer add each, so the
// result is meaningless. Against the lanes kernel it shows what the
// arithmetic costs. The sum is written, so that no load can be dropped.
kernel void block_matmul_loads_f32(device const uchar* w [[buffer(0)]],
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
    uint row = i / n, col = i % n;
    device const uchar* weights = w + b.offset + col * blocks * b.bytes;
    float sum = 0.0f;
    for (uint start = 0; start < blocks; start += 32) {
        uint block = start + lane;
        float mine = 0.0f;
        if (block < blocks) {
            device const uchar* p = weights + block * b.bytes;
            device const char* qb = qs + row * k + block * 32;
            int total = 0;
            total += b.kind == 0 ? fold_bytes<34>(p) : b.kind == 1 ? fold_bytes<18>(p) : fold_bytes<20>(p);
            for (uint j = 0; j < 32; j++) total += qb[j];
            mine = float(total) + scales[row * blocks + block] + sums[row * blocks + block];
        }
        uint run = min(blocks - start, 32u);
        for (uint j = 0; j < 32; j++) {
            float value = simd_shuffle(mine, ushort(j));
            if (j < run) sum += value;
        }
    }
    if (output < count && lane == 0) dst[output] = sum;
}

// Returns, for output i, its weight row's bits folded together, the row read
// as 16-byte words, lane l taking words l, l + 32 and so on; with acts, also
// its activations' bits, each lane reading those of blocks l, l + 32 and so on
// as 4-byte words, and their scales and d·Σq, as the lanes kernel reads them.
static float stream_row(device const uchar* w, device const float* scales, device const float* sums,
                        device const char* qs, Blocks b, uint3 dims, uint i, uint lane, bool acts) {
    uint n = dims.x, k = dims.y, blocks = k / 32, bytes = row_bytes(b, k);
    device const uint4* words = (device const uint4*)(w + b.offset + (i % n) * bytes);
    uint acc = 0;
    for (uint j = lane; j < bytes / 16; j += 32) {
        uint4 v = words[j];
        acc += v.x ^ v.y ^ v.z ^ v.w;
    }
    float extra = 0.0f;
    if (acts) {
        uint row = i / n;
        for (uint block = lane; block < blocks; block += 32) {
            device const uint* q = (device const uint*)(qs + row * k + block * 32);
            for (uint j = 0; j < 8; j++) acc += q[j];
            extra += scales[row * blocks + block] + sums[row * blocks + block];
        }
    }
    return simd_sum(float(acc) + extra);
}

// For measurement only: each output's weight row read as 16-byte words and
// nothing else, its bits folded together and written, so the result is
// meaningless. It shows how fast the GPU streams the weights. The row and its
// offset must be multiples of 16 bytes.
kernel void block_matmul_stream_f32(device const uchar* w [[buffer(0)]],
                                    device const float* scales [[buffer(1)]],
                                    device const float* sums [[buffer(2)]],
                                    device const char* qs [[buffer(3)]],
                                    device float* dst [[buffer(4)]],
                                    constant Blocks& b [[buffer(6)]],
                                    constant uint3& dims [[buffer(7)]],
                                    constant uint& count [[buffer(8)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint groups [[simdgroups_per_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    uint output = group * groups + simd;
    float sum = stream_row(w, scales, sums, qs, b, dims, output < count ? output : count - 1, lane, false);
    if (output < count && lane == 0) dst[output] = sum;
}

// For measurement only: block_matmul_stream_f32, also reading the activations
// as the lanes kernel does, so that against it the activations' cost shows.
kernel void block_matmul_stream_activations_f32(device const uchar* w [[buffer(0)]],
                                                device const float* scales [[buffer(1)]],
                                                device const float* sums [[buffer(2)]],
                                                device const char* qs [[buffer(3)]],
                                                device float* dst [[buffer(4)]],
                                                constant Blocks& b [[buffer(6)]],
                                                constant uint3& dims [[buffer(7)]],
                                                constant uint& count [[buffer(8)]],
                                                uint group [[threadgroup_position_in_grid]],
                                                uint simd [[simdgroup_index_in_threadgroup]],
                                                uint groups [[simdgroups_per_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]]) {
    uint output = group * groups + simd;
    float sum = stream_row(w, scales, sums, qs, b, dims, output < count ? output : count - 1, lane, true);
    if (output < count && lane == 0) dst[output] = sum;
}

#if __METAL_VERSION__ >= 300
// For measurement only: `per` consecutive outputs (at most LANE_OUTPUTS) per
// SIMD group, lane l taking blocks l, l + 32 and so on, as in
// block_matmul_lanes_f32, but each lane keeps one running sum per output over
// its blocks, and simd_sum adds the lanes' sums in its own order, so the bits
// can differ from the host's. Q4_0 and Q4_1 weights are read two bytes at a
// time, against activations prepared once for the outputs that share a row.
// The loops over outputs are unrolled, so that the sums stay in registers.
kernel void block_matmul_unordered_f32(device const uchar* w [[buffer(0)]],
                                       device const float* scales [[buffer(1)]],
                                       device const float* sums [[buffer(2)]],
                                       device const char* qs [[buffer(3)]],
                                       device float* dst [[buffer(4)]],
                                       device const float* bias [[buffer(5)]],
                                       constant Blocks& b [[buffer(6)]],
                                       constant uint3& dims [[buffer(7)]],
                                       constant uint& count [[buffer(8)]],
                                       constant uint& per [[buffer(9)]],
                                       uint group [[threadgroup_position_in_grid]],
                                       uint simd [[simdgroup_index_in_threadgroup]],
                                       uint groups [[simdgroups_per_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    uint n = dims.x, k = dims.y, blocks = k / 32;
    uint first = (group * groups + simd) * per;
    uint lead = min(first, count - 1) / n, lead_col = min(first, count - 1) % n;
    uint live = first < count ? min(per, count - first) : 0;
    float total[LANE_OUTPUTS];
#pragma unroll
    for (uint r = 0; r < LANE_OUTPUTS; r++) total[r] = 0.0f;
    for (uint block = lane; block < blocks; block += 32) {
        Nibbles a;
        if (b.kind != 0) a = nibbles_at(qs + lead * k + block * 32);
        uint row = lead, col = lead_col;
#pragma unroll
        for (uint r = 0; r < LANE_OUTPUTS; r++) {
            if (r >= live) break;
            device const uchar* p = w + b.offset + (col * blocks + block) * b.bytes;
            device const char* qb = qs + row * k + block * 32;
            uint at = row * blocks + block;
            if (b.kind == 0) {
                total[r] += block_contribution(p, qb, scales[at], sums[at], 0);
            } else {
                Nibbles own = row == lead ? a : nibbles_at(qb);
                total[r] += nibble_contribution(p, own, scales[at], sums[at], b.kind);
            }
            if (++col == n) col = 0, row++;
        }
    }
#pragma unroll
    for (uint r = 0; r < LANE_OUTPUTS; r++) {
        if (r >= per) break;
        float sum = simd_sum(total[r]);
        if (lane == 0 && first + r < count) dst[first + r] = with_bias(sum, bias, (first + r) % n, dims.z);
    }
}

// Atomic, for measurement only: each thread adds its chunk sums straight into the
// zeroed output, so the order of the additions, and the bits, can change from
// run to run.
kernel void matmul_atomic_f32(device const float* a [[buffer(0)]],
                              device const float* b [[buffer(1)]],
                              device atomic_float* dst [[buffer(2)]],
                              constant View& va [[buffer(3)]],
                              constant View& vb [[buffer(4)]],
                              constant uint* dims [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint2 tid [[thread_position_in_threadgroup]]) {
    uint m = dims[0], k = dims[1], n = dims[2];
    uint lane = tid.x, slice = tid.y;
    uint col = group.x * COLS + lane;
    if (col >= n) return;
    uint out_row = group.y;
    uint batch = out_row / m, row = out_row % m;
    int pa = offset_of(va, batch * m * k) + int(row) * va.strides[va.ndim - 2];
    int pb = offset_of(vb, batch * k * n) + int(col) * vb.strides[vb.ndim - 1];
    int sa = va.strides[va.ndim - 1];
    int sb = vb.strides[vb.ndim - 2];
    uint chunks = (k + CHUNK - 1) / CHUNK;
    float acc = 0.0f;
    for (uint c = slice; c < chunks; c += SLICES) acc = acc + chunk_sum(a, b, pa, pb, sa, sb, k, c);
    atomic_fetch_add_explicit(&dst[out_row * n + col], acc, memory_order_relaxed);
}
#endif

// Fused row ops: one threadgroup per row along the last axis. Each pass folds the
// row's chunks of REDUCE_CHUNK at fixed offsets, a thread per chunk, and the
// first thread folds the chunk results in chunk order, as the reductions above
// do, so a row padded with -inf (softmax) keeps its bits. Each thread then
// rewrites only the chunks it wrote itself. A row lies along the last dimension,
// so its elements are found from its start by the last stride.
//
// Returns the maximum of row `base` of `n` elements of `a` through `v`.
template <typename T>
static float row_max(device const T* a, constant View& v, uint base, uint n,
                     threadgroup float* partial, threadgroup float* shared,
                     uint t, uint threads) {
    uint chunks = (n + REDUCE_CHUNK - 1) / REDUCE_CHUNK;
    int start = offset_of(v, base);
    int stride = run_stride(v);
    float top = element(a, start);
    for (uint first = 0; first < chunks; first += threads) {
        uint c = first + t;
        if (c < chunks) {
            uint stop = min(n, (c + 1) * REDUCE_CHUNK);
            float acc = element(a, start + int(c * REDUCE_CHUNK) * stride);
            for (uint s = c * REDUCE_CHUNK + 1; s < stop; s++) {
                float x = element(a, start + int(s) * stride);
                acc = x > acc ? x : acc;
            }
            partial[t] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            uint m = min(threads, chunks - first);
            for (uint k = 0; k < m; k++) top = partial[k] > top ? partial[k] : top;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) *shared = top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return *shared;
}

// Returns the sum of the partial sums each thread puts in `partial` for the
// chunks it owns, one pass of `threads` chunks at a time, in the order a Sum
// folds them: the chunks of each span of SPAN_CHUNKS in chunk order, then the
// span results in span order, so a row op's sums have a Sum's bits.
#define ROW_SUM(total, chunk_sum)                                            \
    {                                                                        \
        uint chunks = (n + REDUCE_CHUNK - 1) / REDUCE_CHUNK;                 \
        total = 0.0f;                                                        \
        float span_total = 0.0f;                                             \
        for (uint first = 0; first < chunks; first += threads) {             \
            uint c = first + t;                                              \
            float acc = 0.0f;                                                \
            if (c < chunks) {                                                \
                uint stop = min(n, (c + 1) * REDUCE_CHUNK);                  \
                for (uint s = c * REDUCE_CHUNK; s < stop; s++) { chunk_sum } \
            }                                                                \
            partial[t] = acc;                                                \
            threadgroup_barrier(mem_flags::mem_threadgroup);                 \
            if (t == 0) {                                                    \
                uint m = min(threads, chunks - first);                       \
                for (uint k = 0; k < m; k++) {                               \
                    span_total = span_total + partial[k];                    \
                    uint done = first + k + 1;                               \
                    if (done % SPAN_CHUNKS == 0 || done == chunks) {         \
                        total = total + span_total;                          \
                        span_total = 0.0f;                                   \
                    }                                                        \
                }                                                            \
            }                                                                \
            threadgroup_barrier(mem_flags::mem_threadgroup);                 \
        }                                                                    \
        if (t == 0) shared = total;                                          \
        threadgroup_barrier(mem_flags::mem_threadgroup);                     \
        total = shared;                                                      \
    }

// Visits every element of the chunks this thread owns.
#define OWN_ELEMENTS(body)                                                     \
    for (uint c = t; c < (n + REDUCE_CHUNK - 1) / REDUCE_CHUNK; c += threads) {\
        uint stop = min(n, (c + 1) * REDUCE_CHUNK);                            \
        for (uint s = c * REDUCE_CHUNK; s < stop; s++) { body }                \
    }

// The forward row ops below read and write float, bf16 or f16 elements, as
// name_f32, name_bf16 and name_f16, and compute in float. Each element of a
// row is recomputed from the source after the row's totals, rather than kept
// in dst, so that its float value is rounded to dst's type only once.
template <typename T>
kernel void softmax_rows(device const T* a [[buffer(0)]],
                        device T* dst [[buffer(1)]],
                        constant View& v [[buffer(2)]],
                        constant uint& n [[buffer(3)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint t [[thread_position_in_threadgroup]],
                        uint threads [[threads_per_threadgroup]]) {
    threadgroup float partial[REDUCE_THREADS];
    threadgroup float shared;
    uint base = row * n;
    int start = offset_of(v, base);
    int stride = run_stride(v);
    float top = row_max(a, v, base, n, partial, &shared, t, threads);
    float total;
    ROW_SUM(total, float e = precise::exp(element(a, start + int(s) * stride) - top); acc = acc + e;)
    OWN_ELEMENTS(float e = precise::exp(element(a, start + int(s) * stride) - top); store(dst, base + s, e / total);)
}

FLOAT_INSTANCES(softmax, softmax_rows)

// Returns element `s` of a row of `x · scale + mask`, from the row's starts and
// strides in `a` and `m`: the scale when `flags` has bit 1, the mask when it has
// bit 2, each operation its own statement, rounded as its own op would round it.
template <typename T>
static float scaled_at(device const T* a, int start, int stride, device const T* m, int mstart, int mstride,
                       uint s, float scale, uint flags) {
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
kernel void softmax_scaled_rows(device const T* a [[buffer(0)]],
                               device const T* m [[buffer(1)]],
                               device T* dst [[buffer(2)]],
                               constant View& v [[buffer(3)]],
                               constant View& vm [[buffer(4)]],
                               constant uint& n [[buffer(5)]],
                               constant float& scale [[buffer(6)]],
                               constant uint& flags [[buffer(7)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint t [[thread_position_in_threadgroup]],
                               uint threads [[threads_per_threadgroup]]) {
    threadgroup float partial[REDUCE_THREADS];
    threadgroup float shared;
    uint base = row * n;
    int start = offset_of(v, base), stride = run_stride(v);
    int mstart = offset_of(vm, base), mstride = run_stride(vm);
    uint chunks = (n + REDUCE_CHUNK - 1) / REDUCE_CHUNK;
    float top = scaled_at(a, start, stride, m, mstart, mstride, 0, scale, flags);
    for (uint first = 0; first < chunks; first += threads) {
        uint c = first + t;
        if (c < chunks) {
            uint stop = min(n, (c + 1) * REDUCE_CHUNK);
            float acc = scaled_at(a, start, stride, m, mstart, mstride, c * REDUCE_CHUNK, scale, flags);
            for (uint s = c * REDUCE_CHUNK + 1; s < stop; s++) {
                float x = scaled_at(a, start, stride, m, mstart, mstride, s, scale, flags);
                acc = x > acc ? x : acc;
            }
            partial[t] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            uint k_end = min(threads, chunks - first);
            for (uint k = 0; k < k_end; k++) top = partial[k] > top ? partial[k] : top;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) shared = top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top = shared;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total;
    ROW_SUM(total, float e = precise::exp(scaled_at(a, start, stride, m, mstart, mstride, s, scale, flags) - top); acc = acc + e;)
    OWN_ELEMENTS(float e = precise::exp(scaled_at(a, start, stride, m, mstart, mstride, s, scale, flags) - top); store(dst, base + s, e / total);)
}

FLOAT_INSTANCES(softmax_scaled, softmax_scaled_rows)

// The gradient of a softmax's input, per row: the sum of g · y, in chunk order
// as sum_f32 adds; then y · (g - sum), times the scale when `flags` has bit 1.
kernel void softmax_grad_f32(device const float* g [[buffer(0)]],
                             device const float* y [[buffer(1)]],
                             device float* dst [[buffer(2)]],
                             constant View& vg [[buffer(3)]],
                             constant View& vy [[buffer(4)]],
                             constant uint& n [[buffer(5)]],
                             constant float& scale [[buffer(6)]],
                             constant uint& flags [[buffer(7)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint t [[thread_position_in_threadgroup]],
                             uint threads [[threads_per_threadgroup]]) {
    threadgroup float partial[REDUCE_THREADS];
    threadgroup float shared;
    uint base = row * n;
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
// it is encoded as softmax_grad_f32 is.
kernel void log_softmax_grad_f32(device const float* g [[buffer(0)]],
                                 device const float* y [[buffer(1)]],
                                 device float* dst [[buffer(2)]],
                                 constant View& vg [[buffer(3)]],
                                 constant View& vy [[buffer(4)]],
                                 constant uint& n [[buffer(5)]],
                                 constant float& scale [[buffer(6)]],
                                 constant uint& flags [[buffer(7)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint t [[thread_position_in_threadgroup]],
                                 uint threads [[threads_per_threadgroup]]) {
    threadgroup float partial[REDUCE_THREADS];
    threadgroup float shared;
    uint base = row * n;
    int gstart = offset_of(vg, base), gstride = run_stride(vg);
    int ystart = offset_of(vy, base), ystride = run_stride(vy);
    float total;
    ROW_SUM(total, acc = acc + g[gstart + int(s) * gstride];)
    OWN_ELEMENTS(
        float e = precise::exp(y[ystart + int(s) * ystride]);
        float p = e * total;
        dst[base + s] = g[gstart + int(s) * gstride] - p;)
}

template <typename T>
kernel void log_softmax_rows(device const T* a [[buffer(0)]],
                            device T* dst [[buffer(1)]],
                            constant View& v [[buffer(2)]],
                            constant uint& n [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint t [[thread_position_in_threadgroup]],
                            uint threads [[threads_per_threadgroup]]) {
    threadgroup float partial[REDUCE_THREADS];
    threadgroup float shared;
    uint base = row * n;
    int start = offset_of(v, base);
    int stride = run_stride(v);
    float top = row_max(a, v, base, n, partial, &shared, t, threads);
    float total;
    ROW_SUM(total, float shifted = element(a, start + int(s) * stride) - top; acc = acc + precise::exp(shifted);)
    float log_total = precise::log(total);
    OWN_ELEMENTS(float shifted = element(a, start + int(s) * stride) - top; store(dst, base + s, shifted - log_total);)
}

FLOAT_INSTANCES(log_softmax, log_softmax_rows)

// Cross-entropy of each row of `n` scores against its class, a threadgroup per
// row: -((x[id] - max) - log(sum)), with the maximum and the sum of
// exp(x - max) folded as log_softmax_rows folds them, so it is log_softmax's
// entry negated, bit for bit; -0 for an ignored row. A class out of range is
// reported.
kernel void cross_entropy_f32(device const float* a [[buffer(0)]],
                              device const int* ids [[buffer(1)]],
                              device float* dst [[buffer(2)]],
                              device atomic_int* errors [[buffer(3)]],
                              constant View& v [[buffer(4)]],
                              constant View& vi [[buffer(5)]],
                              constant uint& n [[buffer(6)]],
                              constant int& ignoring [[buffer(7)]],
                              constant int& ignore [[buffer(8)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint t [[thread_position_in_threadgroup]],
                              uint threads [[threads_per_threadgroup]]) {
    threadgroup float partial[REDUCE_THREADS];
    threadgroup float shared;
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
    uint base = row * n;
    int start = offset_of(v, base), stride = run_stride(v);
    float top = row_max(a, v, base, n, partial, &shared, t, threads);
    float total;
    ROW_SUM(total, float shifted = a[start + int(s) * stride] - top; acc = acc + precise::exp(shifted);)
    if (t == 0) {
        float log_total = precise::log(total);
        float shifted = a[start + id * stride] - top;
        float y = shifted - log_total;
        dst[row] = -y;
    }
}

// The gradient of cross_entropy_f32's scores, a threadgroup per row: what
// log_softmax_grad_f32 writes for the row place_f32 makes of -g, 0 + -g at the
// class and 0 elsewhere, summed as it sums g, with y recomputed as
// log_softmax_rows computes it. An ignored row, or one whose class is out of
// range, is zero.
kernel void cross_entropy_grad_f32(device const float* g [[buffer(0)]],
                                   device const float* a [[buffer(1)]],
                                   device const int* ids [[buffer(2)]],
                                   device float* dst [[buffer(3)]],
                                   device atomic_int* errors [[buffer(4)]],
                                   constant View& vg [[buffer(5)]],
                                   constant View& v [[buffer(6)]],
                                   constant View& vi [[buffer(7)]],
                                   constant uint& n [[buffer(8)]],
                                   constant int& ignoring [[buffer(9)]],
                                   constant int& ignore [[buffer(10)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   uint t [[thread_position_in_threadgroup]],
                                   uint threads [[threads_per_threadgroup]]) {
    threadgroup float partial[REDUCE_THREADS];
    threadgroup float shared;
    uint base = row * n;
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
    ROW_SUM(total, float shifted = a[start + int(s) * stride] - top; acc = acc + precise::exp(shifted);)
    float log_total = precise::log(total);
    float placed = 0.0f + -g[offset_of(vg, row)];
    float gsum;
    ROW_SUM(gsum, acc = acc + (int(s) == id ? placed : 0.0f);)
    OWN_ELEMENTS(
        float shifted = a[start + int(s) * stride] - top;
        float y = shifted - log_total;
        float e = precise::exp(y);
        float p = e * gsum;
        dst[base + s] = (int(s) == id ? placed : 0.0f) - p;)
}

// Layer norm's gradients, per row, with the bits of the composite of primitives:
// mean = Σx / n, centred = x - mean, σ = sqrt(Σcentred² / n + epsilon) and
// x̂ = centred / σ, each sum in chunk order as sum_f32 adds. When `with_g` is 0,
// the row of x̂; otherwise, with ĝ = g · w, ((ĝ - Σĝ / n) - x̂ · Σ(ĝ · x̂) / n) / σ.
kernel void layernorm_grad_f32(device const float* g [[buffer(0)]],
                               device const float* x [[buffer(1)]],
                               device const float* w [[buffer(2)]],
                               device float* dst [[buffer(3)]],
                               constant View& vg [[buffer(4)]],
                               constant View& vx [[buffer(5)]],
                               constant View& vw [[buffer(6)]],
                               constant uint& n [[buffer(7)]],
                               constant float& epsilon [[buffer(8)]],
                               constant uint& with_g [[buffer(9)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint t [[thread_position_in_threadgroup]],
                               uint threads [[threads_per_threadgroup]]) {
    threadgroup float partial[REDUCE_THREADS];
    threadgroup float shared;
    uint base = row * n;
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
    float std = precise::sqrt(shifted);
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
kernel void layernorm_rows(device const T* a [[buffer(0)]],
                          device const T* w [[buffer(1)]],
                          device const T* b [[buffer(2)]],
                          device T* dst [[buffer(3)]],
                          constant View& v [[buffer(4)]],
                          constant View& vw [[buffer(5)]],
                          constant View& vb [[buffer(6)]],
                          constant uint& n [[buffer(7)]],
                          constant float& epsilon [[buffer(8)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint t [[thread_position_in_threadgroup]],
                          uint threads [[threads_per_threadgroup]]) {
    threadgroup float partial[REDUCE_THREADS];
    threadgroup float shared;
    uint base = row * n;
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
    float deviation = precise::sqrt(variance + epsilon);
    OWN_ELEMENTS(
        float centred = element(a, start + int(s) * stride) - mean;
        float scaled = centred / deviation;
        float weighted = scaled * element(w, wstart + int(s) * run_stride(vw));
        store(dst, base + s, weighted + element(b, bstart + int(s) * run_stride(vb)));)
}

FLOAT_INSTANCES(layernorm, layernorm_rows)

// Root-mean-square normalisation of each row: one threadgroup per row of a
// power of two threads, at most NORM_THREADS. Thread t adds the squares of
// elements t, t + threads and so on, so that a SIMD group reads neighbouring
// elements together; the threads' sums are then added in a tree, each element
// divided by √(Σx²/n + ε) and scaled by the weight.
template <typename T>
kernel void rmsnorm_rows(device const T* a [[buffer(0)]],
                        device const T* w [[buffer(1)]],
                        device T* dst [[buffer(2)]],
                        constant View& v [[buffer(3)]],
                        constant View& vw [[buffer(4)]],
                        constant uint& n [[buffer(5)]],
                        constant float& epsilon [[buffer(6)]],
                        constant uint& weighted [[buffer(7)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint t [[thread_position_in_threadgroup]],
                        uint threads [[threads_per_threadgroup]]) {
    threadgroup float partial[NORM_THREADS];
    uint base = row * n;
    int start = offset_of(v, base);
    int stride = run_stride(v);
    int wstart = offset_of(vw, base);
    int wstride = run_stride(vw);
    float acc = 0.0f;
    for (uint s = t; s < n; s += threads) {
        float x = element(a, start + int(s) * stride);
        float sq = x * x;
        acc = acc + sq;
    }
    partial[t] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint width = threads / 2; width > 0; width /= 2) {
        if (t < width) partial[t] = partial[t] + partial[t + width];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float root = precise::sqrt(partial[0] / float(n) + epsilon);
    for (uint s = t; s < n; s += threads) {
        float scaled = element(a, start + int(s) * stride) / root;
        store(dst, base + s, weighted ? scaled * element(w, wstart + int(s) * wstride) : scaled);
    }
}

FLOAT_INSTANCES(rmsnorm, rmsnorm_rows)

// One query row of attention, as attention_f32 describes, by the threadgroup
// that calls it: the query at pq, stride sq; the keys from pk, a position
// apart by tk and a column by sk; the values likewise from pv by tv and sv.
// masked is 0 for no mask, 1 to add m at pm, a position apart by sm, and 2 to
// add 0 up to position limit and -infinity after it, the values a causal mask
// holds. Writes the row's out_width outputs from dst[at].
template <typename T>
static void attend_query(device const T* q, device const T* k, device const T* v, device const T* m,
                         device T* dst, threadgroup float* scores, threadgroup float* partial, threadgroup float* sums,
                         int pq, int sq, int pk, int tk, int sk, int pv, int tv, int sv, int pm, int sm, uint masked, int limit,
                         uint positions, uint width, uint out_width, float scale, uint at, uint t, uint threads) {
    float top = -3.402823466e38f;
    for (uint p = t; p < positions; p += threads) {
        int row = pk + int(p) * tk;
        float dot = 0.0f;
        for (uint c = 0; c * CHUNK < width; c++) {
            float acc = 0.0f;
            uint stop = min(width, (c + 1) * CHUNK);
            for (uint d = c * CHUNK; d < stop; d++) {
                float product = element(q, pq + int(d) * sq) * element(k, row + int(d) * sk);
                acc = acc + product;
            }
            dot = dot + acc;
        }
        float x = dot * scale;
        if (masked == 1) x = x + element(m, pm + int(p) * sm);
        else if (masked == 2) x = x + (int(p) <= limit ? 0.0f : -INFINITY);
        scores[p] = x;
        top = x > top ? x : top;
    }
    partial[t] = top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint half_count = threads / 2; half_count > 0; half_count /= 2) {
        if (t < half_count) partial[t] = partial[t + half_count] > partial[t] ? partial[t + half_count] : partial[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    top = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint chunks = (positions + REDUCE_CHUNK - 1) / REDUCE_CHUNK;
    for (uint c = t; c < chunks; c += threads) {
        float acc = 0.0f;
        uint stop = min(positions, (c + 1) * REDUCE_CHUNK);
        for (uint p = c * REDUCE_CHUNK; p < stop; p++) {
            float e = precise::exp(scores[p] - top);
            scores[p] = e;
            acc = acc + e;
        }
        sums[c] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float total = 0.0f;
        for (uint c = 0; c < chunks; c++) total = total + sums[c];
        partial[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = t; p < positions; p += threads) scores[p] = scores[p] / total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lanes = threads / out_width, col = t % out_width, slot = t / out_width;
    uint spans = (positions + CHUNK - 1) / CHUNK;
    float out = 0.0f;
    for (uint first = 0; first < spans; first += lanes) {
        uint c = first + slot;
        float acc = 0.0f;
        if (slot < lanes && c < spans) {
            uint stop = min(positions, (c + 1) * CHUNK);
            for (uint p = c * CHUNK; p < stop; p++) {
                float product = scores[p] * element(v, pv + int(p) * tv + int(col) * sv);
                acc = acc + product;
            }
        }
        partial[t] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (slot == 0) {
            for (uint j = 0; j < lanes && first + j < spans; j++) out = out + partial[j * out_width + col];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (slot == 0) store(dst, at + col, out);
}

// Attention for a few query rows: one threadgroup per query row of a head, of
// at most ATTENTION_THREADS threads, adding in the orders the composite's kernels add
// in, so that it has their bits. Thread t scores positions t, t + threads and
// so on, `q · k · scale + mask`, the dot product in chunks of CHUNK as the
// matmul kernels sum, into threadgroup memory. The threadgroup finds the scores' maximum;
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
kernel void attention_rows(device const T* q [[buffer(0)]],
                          device const T* k [[buffer(1)]],
                          device const T* v [[buffer(2)]],
                          device const T* m [[buffer(3)]],
                          device T* dst [[buffer(4)]],
                          constant View& vq [[buffer(5)]],
                          constant View& vk [[buffer(6)]],
                          constant View& vv [[buffer(7)]],
                          constant View& vm [[buffer(8)]],
                          constant uint& rows [[buffer(9)]],
                          constant uint& positions [[buffer(10)]],
                          constant uint& width [[buffer(11)]],
                          constant uint& out_width [[buffer(12)]],
                          constant float& scale [[buffer(13)]],
                          constant uint& masked [[buffer(14)]],
                          uint item [[threadgroup_position_in_grid]],
                          uint t [[thread_position_in_threadgroup]],
                          uint threads [[threads_per_threadgroup]]) {
    threadgroup float scores[ATTENTION_POSITIONS];
    threadgroup float partial[ATTENTION_THREADS];
    threadgroup float sums[ATTENTION_POSITIONS / REDUCE_CHUNK];
    uint head = item / rows;
    int pq = offset_of(vq, int(item * width)), sq = run_stride(vq);
    int sk = run_stride(vk), sv = run_stride(vv), sm = masked ? run_stride(vm) : 0;
    int pm = masked ? offset_of(vm, int(item * positions)) : 0;
    int pk = offset_of(vk, int(head * positions * width)), tk = vk.strides[vk.ndim - 2];
    int pv = offset_of(vv, int(head * positions * out_width)), tv = vv.strides[vv.ndim - 2];
    attend_query(q, k, v, m, dst, scores, partial, sums, pq, sq, pk, tk, sk, pv, tv, sv, pm, sm, masked ? 1 : 0, 0,
                 positions, width, out_width, scale, item * out_width, t, threads);
}

FLOAT_INSTANCES(attention, attention_rows)

// Attention for the new positions of many sequences packed together, each
// attending to its own row of a shared cache: one threadgroup per query of a
// head, computed as attention_f32 computes it, so with its bits. q is
// `[tokens, heads, width]`, k and v `[rows, kv_heads, capacity, width]`, and
// token t's entries of table, t * 3 on, are its row, the last position it may
// see and the positions its row holds. dst is `[tokens, heads, out_width]`.
template <typename T>
kernel void attention_ragged_rows(device const T* q [[buffer(0)]],
                                 device const T* k [[buffer(1)]],
                                 device const T* v [[buffer(2)]],
                                 device const int* table [[buffer(3)]],
                                 device T* dst [[buffer(4)]],
                                 constant View& vq [[buffer(5)]],
                                 constant View& vk [[buffer(6)]],
                                 constant View& vv [[buffer(7)]],
                                 constant View& vt [[buffer(8)]],
                                 constant uint& heads [[buffer(9)]],
                                 constant uint& kv_heads [[buffer(10)]],
                                 constant uint& capacity [[buffer(11)]],
                                 constant uint& width [[buffer(12)]],
                                 constant uint& out_width [[buffer(13)]],
                                 constant float& scale [[buffer(14)]],
                                 uint item [[threadgroup_position_in_grid]],
                                 uint t [[thread_position_in_threadgroup]],
                                 uint threads [[threads_per_threadgroup]]) {
    threadgroup float scores[ATTENTION_POSITIONS];
    threadgroup float partial[ATTENTION_THREADS];
    threadgroup float sums[ATTENTION_POSITIONS / REDUCE_CHUNK];
    uint token = item / heads, head = item % heads, kv_head = head / (heads / kv_heads);
    int row = table[offset_of(vt, int(token * 3))], limit = table[offset_of(vt, int(token * 3 + 1))];
    uint positions = uint(table[offset_of(vt, int(token * 3 + 2))]);
    int pq = offset_of(vq, int(item * width)), sq = run_stride(vq);
    int pk = offset_of(vk, int((uint(row) * kv_heads + kv_head) * capacity * width)), tk = vk.strides[vk.ndim - 2];
    int pv = offset_of(vv, int((uint(row) * kv_heads + kv_head) * capacity * out_width)), tv = vv.strides[vv.ndim - 2];
    attend_query(q, k, v, q, dst, scores, partial, sums, pq, sq, pk, tk, run_stride(vk), pv, tv, run_stride(vv), 0, 0, 2,
                 limit, positions, width, out_width, scale, item * out_width, t, threads);
}

FLOAT_INSTANCES(attention_ragged, attention_ragged_rows)

// Rotary embeddings: one thread per element, `x · cos + rotate_half(x) · sin`,
// where rotate_half(x) at a column of the first half is the element half a
// row on, times -1, and at one of the second half the element half a row back.
template <typename T>
kernel void rope_of(device const T* a [[buffer(0)]],
                     device const T* c [[buffer(1)]],
                     device const T* sn [[buffer(2)]],
                     device T* dst [[buffer(3)]],
                     constant View& va [[buffer(4)]],
                     constant View& vc [[buffer(5)]],
                     constant View& vs [[buffer(6)]],
                     constant uint& n [[buffer(7)]],
                     constant uint& count [[buffer(8)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    uint col = i % n, middle = n / 2;
    float partner = element(a, offset_of(va, col < middle ? i + middle : i - middle));
    float rotated = col < middle ? partner * -1.0f : partner;
    float first = element(a, offset_of(va, i)) * element(c, offset_of(vc, i));
    float second = rotated * element(sn, offset_of(vs, i));
    store(dst, i, first + second);
}

FLOAT_INSTANCES(rope, rope_of)

// Band attention (see Op::BandStats), as cuda/kernels.cu computes it, with the
// Metal composite's orders, so with its bits: a threadgroup takes BAND_ROWS
// query rows of one batch matrix, or BAND_KEYS keys for the key and value
// gradients, and sweeps the keys (or rows in sub-tiles of BAND_SUB) of its
// rows' bands in tiles of BAND_KEYS, a REDUCE_CHUNK each, held in threadgroup
// memory with each row padded to BAND_PAD floats; every threadgroup stays
// under 32 KB. Every score is the matmul's dot product in chunks of CHUNK,
// times the scale, plus 0, as the masked softmax rounds it. Products over
// keys or rows add each CHUNK alone and the chunks' sums in order, as the
// matmul kernels do; sums over a row add each REDUCE_CHUNK alone and the
// chunks' sums in spans of SPAN_CHUNKS, as ROW_SUM does. Keys outside a band
// would add only zeros, so tiles outside every band of a threadgroup are
// skipped. Widths are at most BAND_WIDTH.
//
// Every band kernel takes the same arguments: the sources q, k, v, the stats,
// g and the rows' sums, as many as its op has (the rest stand in as q), their
// views, and the sizes.
#define BAND_ROWS 16
#define BAND_KEYS 16
#define BAND_SUB 8
#define BAND_WIDTH 128
#define BAND_PAD (BAND_WIDTH + 1)
#define BAND_SCORES (BAND_KEYS + 1)
#define BAND_THREADS 256
#define BAND_COLS (BAND_WIDTH / 16)

#define BAND_ARGUMENTS                                                         \
    device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],  \
    device const float* v [[buffer(2)]], device const float* stats [[buffer(3)]], \
    device const float* g [[buffer(4)]], device const float* sums [[buffer(5)]], \
    device float* dst [[buffer(6)]], constant View& vq [[buffer(7)]],          \
    constant View& vk [[buffer(8)]], constant View& vv [[buffer(9)]],          \
    constant View& vs [[buffer(10)]], constant View& vg [[buffer(11)]],        \
    constant View& vd [[buffer(12)]], constant uint& rows [[buffer(13)]],      \
    constant uint& positions [[buffer(14)]], constant uint& width [[buffer(15)]], \
    constant uint& out_width [[buffer(16)]], constant uint& length [[buffer(17)]], \
    constant int& window [[buffer(18)]], constant float& scale [[buffer(19)]], \
    uint group [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]

// A batch matrix of a source, `[count, width]`: element (i, d) is at
// base + i * row + d * col.
struct BandMatrix {
    int base, row, col;
};

static BandMatrix band_matrix(constant View& v, uint batch, uint count, uint width) {
    BandMatrix m;
    m.base = offset_of(v, int(batch * count * width));
    m.row = v.strides[v.ndim - 2];
    m.col = v.strides[v.ndim - 1];
    return m;
}

// Copies rows start to start + count of m into tile, zero from row limit on.
static void band_load(threadgroup float* tile, device const float* src, BandMatrix m, uint start, uint count,
                      uint limit, uint width, uint t) {
    for (uint s = t; s < count * width; s += BAND_THREADS) {
        uint i = s / width, d = s % width;
        tile[i * BAND_PAD + d] = start + i < limit ? src[m.base + int(start + i) * m.row + int(d) * m.col] : 0.0f;
    }
}

// Writes the first and last key each of count rows from r0 sees, as
// AttentionBand#keys finds them, and an empty band past the last row.
static void band_rows(threadgroup int* firsts, threadgroup int* lasts, uint r0, uint count, uint rows,
                      uint positions, uint length, int window, uint t) {
    if (t >= count) return;
    uint row = r0 + t;
    if (row >= rows) {
        firsts[t] = 1;
        lasts[t] = 0;
        return;
    }
    int last = int(positions - length + row % length);
    lasts[t] = last;
    firsts[t] = window < 0 ? 0 : max(0, last - window);
}

static bool band_sees(threadgroup const int* firsts, threadgroup const int* lasts, uint i, int key) {
    return firsts[i] <= key && key <= lasts[i];
}

// The dot product of two rows, in chunks of CHUNK as the matmul kernels add.
static float band_dot(threadgroup const float* x, threadgroup const float* y, uint width) {
    float dot = 0.0f;
    for (uint c = 0; c * CHUNK < width; c++) {
        float acc = 0.0f;
        uint stop = min(width, (c + 1) * CHUNK);
        for (uint d = c * CHUNK; d < stop; d++) {
            float product = x[d] * y[d];
            acc = acc + product;
        }
        dot = dot + acc;
    }
    return dot;
}

// Scores count rows of qs against the BAND_KEYS keys of ks.
static void band_scores(threadgroup const float* qs, threadgroup const float* ks, threadgroup float* scores,
                        uint count, uint width, float scale, uint t) {
    for (uint s = t; s < count * BAND_KEYS; s += BAND_THREADS) {
        uint i = s / BAND_KEYS, j = s % BAND_KEYS;
        float x = band_dot(qs + i * BAND_PAD, ks + j * BAND_PAD, width) * scale;
        scores[i * BAND_SCORES + j] = x + 0.0f;
    }
}

// Turns scores into softmax weights, exp(x - top) / total, and those of
// keys a row does not see into 0.
static void band_weights(threadgroup float* scores, threadgroup const float* tops, threadgroup const float* totals,
                         threadgroup const int* firsts, threadgroup const int* lasts, uint count, int k0, uint t) {
    for (uint s = t; s < count * BAND_KEYS; s += BAND_THREADS) {
        uint i = s / BAND_KEYS, j = s % BAND_KEYS;
        float e = precise::exp(scores[i * BAND_SCORES + j] - tops[i]);
        scores[i * BAND_SCORES + j] = band_sees(firsts, lasts, i, k0 + int(j)) ? e / totals[i] : 0.0f;
    }
}

// The first and last key any of count rows sees.
static void band_extent(threadgroup const int* firsts, threadgroup const int* lasts, uint count, thread int& lo,
                        thread int& hi) {
    lo = 0x7fffffff;
    hi = -1;
    for (uint i = 0; i < count; i++) {
        if (firsts[i] > lasts[i]) continue;
        lo = min(lo, firsts[i]);
        hi = max(hi, lasts[i]);
    }
}

// Reads the maximum and total of each of count rows from r0 from the stats,
// `[..., rows, 2]`.
static void band_read_stats(threadgroup float* tops, threadgroup float* totals, device const float* stats,
                            constant View& vs, uint batch, uint r0, uint count, uint rows, uint t) {
    if (t >= count) return;
    uint row = min(r0 + t, rows - 1);
    tops[t] = stats[offset_of(vs, int(2 * (batch * rows + row)))];
    totals[t] = stats[offset_of(vs, int(2 * (batch * rows + row) + 1))];
}

// Adds a REDUCE_CHUNK's sum to a row's running total as ROW_SUM does, closing
// a span after every SPAN_CHUNKS chunks.
static void band_fold(thread float& total, thread float& span_total, float chunk, int k0) {
    span_total = span_total + chunk;
    if (uint(k0 / REDUCE_CHUNK + 1) % SPAN_CHUNKS == 0) {
        total = total + span_total;
        span_total = 0.0f;
    }
}

// The scores' gradients of a tile, w · (g · v - Σ) · scale, as softmax_grad_f32
// computes them from the weights in ws, the queries' gradients in gs and the
// values in vs; 0 for keys a row does not see.
static void band_score_grads(threadgroup const float* ws, threadgroup const float* gs, threadgroup const float* vs,
                             threadgroup const float* row_sums, threadgroup float* ds, threadgroup const int* firsts,
                             threadgroup const int* lasts, uint count, int k0, uint out_width, float scale, uint t) {
    for (uint s = t; s < count * BAND_KEYS; s += BAND_THREADS) {
        uint i = s / BAND_KEYS, j = s % BAND_KEYS;
        float dw = band_dot(gs + i * BAND_PAD, vs + j * BAND_PAD, out_width);
        float d = dw - row_sums[i];
        float o = ws[i * BAND_SCORES + j] * d;
        o = o * scale;
        ds[i * BAND_SCORES + j] = band_sees(firsts, lasts, i, k0 + int(j)) ? o : 0.0f;
    }
}

// Replaces each weight in ws with its share of its row's Σ (g · v) · w: the
// dot product of the row's queries' gradient in gs with the key's values in
// vs, as softmax_grad_f32's input is added, times the weight; 0 for keys the
// row does not see. Each thread rewrites the weights band_weights gave it.
static void band_row_products(threadgroup float* ws, threadgroup const float* gs, threadgroup const float* vs,
                              threadgroup const int* firsts, threadgroup const int* lasts, uint count, int k0,
                              uint out_width, uint t) {
    for (uint s = t; s < count * BAND_KEYS; s += BAND_THREADS) {
        uint i = s / BAND_KEYS, j = s % BAND_KEYS;
        float dw = band_dot(gs + i * BAND_PAD, vs + j * BAND_PAD, out_width);
        float p = dw * ws[i * BAND_SCORES + j];
        ws[i * BAND_SCORES + j] = band_sees(firsts, lasts, i, k0 + int(j)) ? p : 0.0f;
    }
}

// The common start of the kernels over query rows: the threadgroup's batch
// and first row, its rows' queries in qs and their bands.
#define BAND_QUERY_BLOCK                                                       \
    uint tiles = (rows + BAND_ROWS - 1) / BAND_ROWS;                           \
    uint batch = group / tiles, r0 = group % tiles * BAND_ROWS;                \
    BandMatrix mq = band_matrix(vq, batch, rows, width);                       \
    BandMatrix mk = band_matrix(vk, batch, positions, width);                  \
    band_load(qs, q, mq, r0, BAND_ROWS, rows, width, t);                       \
    band_rows(firsts, lasts, r0, BAND_ROWS, rows, positions, length, window, t);

// Each query row's maximum score over its band and the sum of exp(x - max),
// `[..., rows, 2]`: one sweep for the maximum, one for the sum. Thread t <
// BAND_ROWS keeps row t's.
kernel void band_stats_f32(BAND_ARGUMENTS) {
    threadgroup float qs[BAND_ROWS * BAND_PAD];
    threadgroup float ks[BAND_KEYS * BAND_PAD];
    threadgroup float scores[BAND_ROWS * BAND_SCORES];
    threadgroup int firsts[BAND_ROWS];
    threadgroup int lasts[BAND_ROWS];
    BAND_QUERY_BLOCK
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int lo, hi;
    band_extent(firsts, lasts, BAND_ROWS, lo, hi);
    float top = -INFINITY, total = 0.0f, span_total = 0.0f;
    for (uint sweep = 0; sweep < 2; sweep++) {
        for (int k0 = lo / BAND_KEYS * BAND_KEYS; k0 <= hi; k0 += BAND_KEYS) {
            band_load(ks, k, mk, uint(k0), BAND_KEYS, positions, width, t);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            band_scores(qs, ks, scores, BAND_ROWS, width, scale, t);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t < BAND_ROWS) {
                float acc = 0.0f;
                for (uint j = 0; j < BAND_KEYS; j++) {
                    if (!band_sees(firsts, lasts, t, k0 + int(j))) continue;
                    float x = scores[t * BAND_SCORES + j];
                    if (sweep == 0) {
                        top = x > top ? x : top;
                    } else {
                        float e = precise::exp(x - top);
                        acc = acc + e;
                    }
                }
                if (sweep == 1) band_fold(total, span_total, acc, k0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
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
// total in chunk order. Thread t takes row t / 16 and columns t % 16, t % 16 +
// 16 and so on.
kernel void band_attention_f32(BAND_ARGUMENTS) {
    threadgroup float qs[BAND_ROWS * BAND_PAD];
    threadgroup float kvs[BAND_KEYS * BAND_PAD];
    threadgroup float ws[BAND_ROWS * BAND_SCORES];
    threadgroup float tops[BAND_ROWS];
    threadgroup float totals[BAND_ROWS];
    threadgroup int firsts[BAND_ROWS];
    threadgroup int lasts[BAND_ROWS];
    BAND_QUERY_BLOCK
    BandMatrix mv = band_matrix(vv, batch, positions, out_width);
    band_read_stats(tops, totals, stats, vs, batch, r0, BAND_ROWS, rows, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int lo, hi;
    band_extent(firsts, lasts, BAND_ROWS, lo, hi);
    uint i = t / 16, lane = t % 16;
    float out[BAND_COLS], part[BAND_COLS];
    for (uint u = 0; u < BAND_COLS; u++) out[u] = part[u] = 0.0f;
    for (int c0 = lo / CHUNK * CHUNK; c0 <= hi; c0 += CHUNK) {
        for (int k0 = c0; k0 < c0 + CHUNK; k0 += BAND_KEYS) {
            if (k0 > hi || k0 + BAND_KEYS <= lo) continue;
            band_load(kvs, k, mk, uint(k0), BAND_KEYS, positions, width, t);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            band_scores(qs, kvs, ws, BAND_ROWS, width, scale, t);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            band_weights(ws, tops, totals, firsts, lasts, BAND_ROWS, k0, t);
            band_load(kvs, v, mv, uint(k0), BAND_KEYS, positions, out_width, t);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u = 0; u < BAND_COLS; u++) {
                uint col = lane + 16 * u;
                if (col >= out_width) break;
                float acc = part[u];
                for (uint j = 0; j < BAND_KEYS; j++) {
                    float product = ws[i * BAND_SCORES + j] * kvs[j * BAND_PAD + col];
                    acc = acc + product;
                }
                part[u] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint u = 0; u < BAND_COLS; u++) {
            out[u] = out[u] + part[u];
            part[u] = 0.0f;
        }
    }
    if (r0 + i >= rows) return;
    for (uint u = 0; u < BAND_COLS; u++) {
        uint col = lane + 16 * u;
        if (col < out_width) dst[(batch * rows + r0 + i) * out_width + col] = out[u];
    }
}

// FlashAttention-2's forward pass (Op::FlashAttention), as cuda/kernels.cu
// computes it: one sweep of the rows' bands in key tiles, raising each row's
// running maximum to the tile's, scaling its sum and outputs by exp(old -
// new) when it rose, then adding the tile's exp(x - max) and `Σ p · v`.
// Writes `[..., rows, out_width + 2]`: the output divided by the sum, then
// the maximum and the sum. Thread t takes row t / 16 and columns t % 16, t %
// 16 + 16 and so on.
kernel void flash_attention_f32(BAND_ARGUMENTS) {
    threadgroup float qs[BAND_ROWS * BAND_PAD];
    threadgroup float kvs[BAND_KEYS * BAND_PAD];
    threadgroup float ps[BAND_ROWS * BAND_SCORES];
    threadgroup float tops[BAND_ROWS];
    threadgroup float totals[BAND_ROWS];
    threadgroup float factors[BAND_ROWS];
    threadgroup int firsts[BAND_ROWS];
    threadgroup int lasts[BAND_ROWS];
    BAND_QUERY_BLOCK
    BandMatrix mv = band_matrix(vv, batch, positions, out_width);
    if (t < BAND_ROWS) {
        tops[t] = -INFINITY;
        totals[t] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int lo, hi;
    band_extent(firsts, lasts, BAND_ROWS, lo, hi);
    uint i = t / 16, lane = t % 16;
    float out[BAND_COLS];
    for (uint u = 0; u < BAND_COLS; u++) out[u] = 0.0f;
    for (int k0 = lo / BAND_KEYS * BAND_KEYS; k0 <= hi; k0 += BAND_KEYS) {
        band_load(kvs, k, mk, uint(k0), BAND_KEYS, positions, width, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        band_scores(qs, kvs, ps, BAND_ROWS, width, scale, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < BAND_ROWS) {
            float top = tops[t];
            for (uint j = 0; j < BAND_KEYS; j++) {
                float x = ps[t * BAND_SCORES + j];
                if (band_sees(firsts, lasts, t, k0 + int(j)) && x > top) top = x;
            }
            factors[t] = top > tops[t] ? precise::exp(tops[t] - top) : 1.0f;
            tops[t] = top;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = t; s < BAND_ROWS * BAND_KEYS; s += BAND_THREADS) {
            uint r = s / BAND_KEYS, j = s % BAND_KEYS;
            float e = precise::exp(ps[r * BAND_SCORES + j] - tops[r]);
            ps[r * BAND_SCORES + j] = band_sees(firsts, lasts, r, k0 + int(j)) ? e : 0.0f;
        }
        band_load(kvs, v, mv, uint(k0), BAND_KEYS, positions, out_width, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < BAND_ROWS) {
            float acc = 0.0f;
            for (uint j = 0; j < BAND_KEYS; j++) acc = acc + ps[t * BAND_SCORES + j];
            totals[t] = totals[t] * factors[t] + acc;
        }
        for (uint u = 0; u < BAND_COLS; u++) {
            uint col = lane + 16 * u;
            if (col >= out_width) break;
            float acc = out[u] * factors[i];
            for (uint j = 0; j < BAND_KEYS; j++) {
                float product = ps[i * BAND_SCORES + j] * kvs[j * BAND_PAD + col];
                acc = acc + product;
            }
            out[u] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (r0 + i >= rows) return;
    device float* row = dst + (batch * rows + r0 + i) * (out_width + 2);
    for (uint u = 0; u < BAND_COLS; u++) {
        uint col = lane + 16 * u;
        if (col < out_width) row[col] = out[u] / totals[i];
    }
    if (lane == 0) {
        row[out_width] = tops[i];
        row[out_width + 1] = totals[i];
    }
}

// Each query row's `Σ (g · v) · w` over its band, `[..., rows]`, as
// softmax_grad_f32's ROW_SUM adds it: every thread computes products of a
// tile, then thread t < BAND_ROWS adds row t's in key order. Keys a row does
// not see add +0, which leaves a sum that starts at +0 unchanged.
kernel void band_row_grad_f32(BAND_ARGUMENTS) {
    threadgroup float qs[BAND_ROWS * BAND_PAD];
    threadgroup float gs[BAND_ROWS * BAND_PAD];
    threadgroup float kvs[BAND_KEYS * BAND_PAD];
    threadgroup float ws[BAND_ROWS * BAND_SCORES];
    threadgroup float tops[BAND_ROWS];
    threadgroup float totals[BAND_ROWS];
    threadgroup int firsts[BAND_ROWS];
    threadgroup int lasts[BAND_ROWS];
    BAND_QUERY_BLOCK
    BandMatrix mv = band_matrix(vv, batch, positions, out_width);
    band_load(gs, g, band_matrix(vg, batch, rows, out_width), r0, BAND_ROWS, rows, out_width, t);
    band_read_stats(tops, totals, stats, vs, batch, r0, BAND_ROWS, rows, t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int lo, hi;
    band_extent(firsts, lasts, BAND_ROWS, lo, hi);
    float total = 0.0f, span_total = 0.0f;
    for (int k0 = lo / BAND_KEYS * BAND_KEYS; k0 <= hi; k0 += BAND_KEYS) {
        band_load(kvs, k, mk, uint(k0), BAND_KEYS, positions, width, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        band_scores(qs, kvs, ws, BAND_ROWS, width, scale, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        band_weights(ws, tops, totals, firsts, lasts, BAND_ROWS, k0, t);
        band_load(kvs, v, mv, uint(k0), BAND_KEYS, positions, out_width, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        band_row_products(ws, gs, kvs, firsts, lasts, BAND_ROWS, k0, out_width, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < BAND_ROWS) {
            float acc = 0.0f;
            for (uint j = 0; j < BAND_KEYS; j++) acc = acc + ws[t * BAND_SCORES + j];
            band_fold(total, span_total, acc, k0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t < BAND_ROWS && r0 + t < rows) {
        total = total + span_total;
        dst[batch * rows + r0 + t] = total;
    }
}

// The queries' gradient, `Σ ds · k` per row, per chunk of CHUNK keys as
// band_attention_f32 adds `Σ w · v`.
kernel void band_query_grad_f32(BAND_ARGUMENTS) {
    threadgroup float qs[BAND_ROWS * BAND_PAD];
    threadgroup float gs[BAND_ROWS * BAND_PAD];
    threadgroup float kvs[BAND_KEYS * BAND_PAD];
    threadgroup float ws[BAND_ROWS * BAND_SCORES];
    threadgroup float ds[BAND_ROWS * BAND_SCORES];
    threadgroup float tops[BAND_ROWS];
    threadgroup float totals[BAND_ROWS];
    threadgroup float row_sums[BAND_ROWS];
    threadgroup int firsts[BAND_ROWS];
    threadgroup int lasts[BAND_ROWS];
    BAND_QUERY_BLOCK
    BandMatrix mv = band_matrix(vv, batch, positions, out_width);
    band_load(gs, g, band_matrix(vg, batch, rows, out_width), r0, BAND_ROWS, rows, out_width, t);
    band_read_stats(tops, totals, stats, vs, batch, r0, BAND_ROWS, rows, t);
    if (t < BAND_ROWS) row_sums[t] = sums[offset_of(vd, int(batch * rows + min(r0 + t, rows - 1)))];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int lo, hi;
    band_extent(firsts, lasts, BAND_ROWS, lo, hi);
    uint i = t / 16, lane = t % 16;
    float out[BAND_COLS], part[BAND_COLS];
    for (uint u = 0; u < BAND_COLS; u++) out[u] = part[u] = 0.0f;
    for (int c0 = lo / CHUNK * CHUNK; c0 <= hi; c0 += CHUNK) {
        for (int k0 = c0; k0 < c0 + CHUNK; k0 += BAND_KEYS) {
            if (k0 > hi || k0 + BAND_KEYS <= lo) continue;
            band_load(kvs, k, mk, uint(k0), BAND_KEYS, positions, width, t);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            band_scores(qs, kvs, ws, BAND_ROWS, width, scale, t);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            band_weights(ws, tops, totals, firsts, lasts, BAND_ROWS, k0, t);
            band_load(kvs, v, mv, uint(k0), BAND_KEYS, positions, out_width, t);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            band_score_grads(ws, gs, kvs, row_sums, ds, firsts, lasts, BAND_ROWS, k0, out_width, scale, t);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            band_load(kvs, k, mk, uint(k0), BAND_KEYS, positions, width, t);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u = 0; u < BAND_COLS; u++) {
                uint col = lane + 16 * u;
                if (col >= width) break;
                float acc = part[u];
                for (uint j = 0; j < BAND_KEYS; j++) {
                    float product = ds[i * BAND_SCORES + j] * kvs[j * BAND_PAD + col];
                    acc = acc + product;
                }
                part[u] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint u = 0; u < BAND_COLS; u++) {
            out[u] = out[u] + part[u];
            part[u] = 0.0f;
        }
    }
    if (r0 + i >= rows) return;
    for (uint u = 0; u < BAND_COLS; u++) {
        uint col = lane + 16 * u;
        if (col < width) dst[(batch * rows + r0 + i) * width + col] = out[u];
    }
}

// The keys' and values' gradients side by side, `[..., positions, width +
// out_width]`: per key, `Σ q · ds` then `Σ w · g`. A threadgroup per
// BAND_KEYS keys sweeps the query rows that see them in sub-tiles of BAND_SUB
// rows, keeping each output's share per chunk of CHUNK rows and adding it to
// the output's total in chunk order, as the matmul kernels add over k. Thread
// t takes key t / 16 and columns t % 16, t % 16 + 16 and so on, of both
// gradients.
kernel void band_key_value_grad_f32(BAND_ARGUMENTS) {
    threadgroup float ks[BAND_KEYS * BAND_PAD];
    threadgroup float vs_[BAND_KEYS * BAND_PAD];
    threadgroup float qs[BAND_SUB * BAND_PAD];
    threadgroup float gs[BAND_SUB * BAND_PAD];
    threadgroup float ws[BAND_SUB * BAND_SCORES];
    threadgroup float ds[BAND_SUB * BAND_SCORES];
    threadgroup float tops[BAND_SUB];
    threadgroup float totals[BAND_SUB];
    threadgroup float row_sums[BAND_SUB];
    threadgroup int firsts[BAND_SUB];
    threadgroup int lasts[BAND_SUB];
    threadgroup int seen[BAND_SUB];
    uint tiles = (positions + BAND_KEYS - 1) / BAND_KEYS;
    uint batch = group / tiles;
    int k0 = int(group % tiles * BAND_KEYS);
    BandMatrix mq = band_matrix(vq, batch, rows, width), mg = band_matrix(vg, batch, rows, out_width);
    band_load(ks, k, band_matrix(vk, batch, positions, width), uint(k0), BAND_KEYS, positions, width, t);
    band_load(vs_, v, band_matrix(vv, batch, positions, out_width), uint(k0), BAND_KEYS, positions, out_width, t);
    uint j = t / 16, lane = t % 16;
    float dk[BAND_COLS], dk_part[BAND_COLS], dv[BAND_COLS], dv_part[BAND_COLS];
    for (uint u = 0; u < BAND_COLS; u++) dk[u] = dk_part[u] = dv[u] = dv_part[u] = 0.0f;
    for (uint c0 = 0; c0 < rows; c0 += CHUNK) {
        for (uint r0 = c0; r0 < c0 + CHUNK && r0 < rows; r0 += BAND_SUB) {
            band_rows(firsts, lasts, r0, BAND_SUB, rows, positions, length, window, t);
            if (t < BAND_SUB) seen[t] = firsts[t] <= k0 + BAND_KEYS - 1 && lasts[t] >= k0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool any = false;
            for (uint r = 0; r < BAND_SUB; r++) any = any || seen[r] != 0;
            if (any) {
                band_load(qs, q, mq, r0, BAND_SUB, rows, width, t);
                band_load(gs, g, mg, r0, BAND_SUB, rows, out_width, t);
                band_read_stats(tops, totals, stats, vs, batch, r0, BAND_SUB, rows, t);
                if (t < BAND_SUB) row_sums[t] = sums[offset_of(vd, int(batch * rows + min(r0 + t, rows - 1)))];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                band_scores(qs, ks, ws, BAND_SUB, width, scale, t);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                band_weights(ws, tops, totals, firsts, lasts, BAND_SUB, k0, t);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                band_score_grads(ws, gs, vs_, row_sums, ds, firsts, lasts, BAND_SUB, k0, out_width, scale, t);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint u = 0; u < BAND_COLS; u++) {
                    uint col = lane + 16 * u;
                    if (col < width) {
                        float acc = dk_part[u];
                        for (uint r = 0; r < BAND_SUB; r++) {
                            float product = qs[r * BAND_PAD + col] * ds[r * BAND_SCORES + j];
                            acc = acc + product;
                        }
                        dk_part[u] = acc;
                    }
                    if (col < out_width) {
                        float acc = dv_part[u];
                        for (uint r = 0; r < BAND_SUB; r++) {
                            float product = ws[r * BAND_SCORES + j] * gs[r * BAND_PAD + col];
                            acc = acc + product;
                        }
                        dv_part[u] = acc;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint u = 0; u < BAND_COLS; u++) {
            dk[u] = dk[u] + dk_part[u];
            dv[u] = dv[u] + dv_part[u];
            dk_part[u] = dv_part[u] = 0.0f;
        }
    }
    if (k0 + int(j) >= int(positions)) return;
    device float* out = dst + (batch * positions + uint(k0) + j) * (width + out_width);
    for (uint u = 0; u < BAND_COLS; u++) {
        uint col = lane + 16 * u;
        if (col < width) out[col] = dk[u];
        if (col < out_width) out[width + col] = dv[u];
    }
}
