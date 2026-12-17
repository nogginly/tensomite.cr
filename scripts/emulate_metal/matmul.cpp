// Checks that the tiled Metal matmul gives split-K's bits, emulated on the CPU.
// Built and run by run.sh, which extracts the kernels into kernels.inc.
//
// Each case runs matmul_split, every matmul_tiled variant, the two passes of
// matmul_tiled_chunks and matmul_chunk_sums with runs of 1, 3 and every
// chunk, matmul_rows with 4 and 8 columns when it has few threadgroups, and, as
// a control, the serial matmul, which adds over k in plain index
// order and so should differ from the others whenever k is more than one chunk
// of 64. Every product adds a bias. Each kernel then reads the operands and bias
// rounded to bfloat16 and to half, and must give the bits the f32 kernel gives on
// those rounded values widened to float, writing float, or those bits rounded
// once, writing the operands' type. Every half and bfloat16 must survive a trip
// through element and to_f16 or to_bf16.
#include "shim.h"
#include "kernels.inc"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <string>
#include <algorithm>

// Runs one launch: every threadgroup in turn, its threads concurrently.
template <typename F>
void launch(uint3 groups, uint2 threads, F body) {
  for (uint z = 0; z < groups.z; z++)
    for (uint y = 0; y < groups.y; y++)
      for (uint x = 0; x < groups.x; x++) {
        std::barrier<> bar(threads.x * threads.y);
        current_barrier = &bar;
        std::vector<std::thread> pool;
        for (uint ty = 0; ty < threads.y; ty++)
          for (uint tx = 0; tx < threads.x; tx++)
            pool.emplace_back([&, tx, ty] { body(uint3{x, y, z}, uint2{tx, ty}); });
        for (auto& t : pool) t.join();
      }
}

View make_view(std::vector<int> shape, std::vector<int> strides, int offset) {
  View v{}; v.ndim = shape.size(); v.offset = offset;
  bool dense = true; int expect = 1;
  for (int d = v.ndim - 1; d >= 0; d--) { v.shape[d] = shape[d]; v.strides[d] = strides[d]; if (strides[d] != expect) dense = false; expect *= shape[d]; }
  v.dense = dense; return v;
}

static uint bits(float f) { uint u; memcpy(&u, &f, 4); return u; }

// Returns *x* read back as floats.
template <typename D> std::vector<float> as_floats(const std::vector<D>& x) {
  std::vector<float> out(x.size());
  for (size_t i = 0; i < x.size(); i++) out[i] = element(x.data(), i);
  return out;
}

// Runs every kernel on operands and bias of type T, writing outputs of type D,
// and returns the split, tiled and two-pass products, then the serial one, as
// floats.
template <typename T, typename D>
std::vector<std::vector<float>> products(const std::vector<T>& a, const std::vector<T>& b, const std::vector<T>& bias,
                                         View va, View vb, uint batch, uint m, uint k, uint n) {
  uint dims[4] = {m, k, n, 1};
  uint rows = batch * m, count = rows * n;
  std::vector<D> split(count), t32(count), t64(count), t3264(count);
  launch({(n + COLS - 1) / COLS, rows, 1}, {COLS, SLICES}, [&](uint3 g, uint2 t) {
    matmul_split<T, D>(a.data(), b.data(), split.data(), bias.data(), va, vb, dims, uint2{g.x, g.y}, t); });
  launch({(n + 31) / 32, (m + 31) / 32, batch}, {8, 8}, [&](uint3 g, uint2 t) {
    matmul_tiled<T, D, 32, 32, 64, 4, 4>(a.data(), b.data(), t32.data(), bias.data(), va, vb, dims, g, uint3{t.x, t.y, 0}); });
  launch({(n + 63) / 64, (m + 63) / 64, batch}, {16, 16}, [&](uint3 g, uint2 t) {
    matmul_tiled<T, D, 64, 64, 32, 4, 4>(a.data(), b.data(), t64.data(), bias.data(), va, vb, dims, g, uint3{t.x, t.y, 0}); });
  launch({(n + 63) / 64, (m + 31) / 32, batch}, {16, 8}, [&](uint3 g, uint2 t) {
    matmul_tiled<T, D, 32, 64, 32, 4, 4>(a.data(), b.data(), t3264.data(), bias.data(), va, vb, dims, g, uint3{t.x, t.y, 0}); });
  std::vector<std::vector<float>> out = {as_floats(split), as_floats(t32), as_floats(t64), as_floats(t3264)};
  uint chunks = (k + CHUNK - 1) / CHUNK;
  for (uint run : {1u, 3u, chunks}) {
    if (run == 0) continue;
    uint runs = (chunks + run - 1) / run;
    std::vector<float> scratch(count * chunks + 1);
    std::vector<D> sums(count);
    uint cdims[4] = {m, k, n, run};
    launch({(n + 63) / 64, (m + 63) / 64, batch * runs}, {16, 16}, [&](uint3 g, uint2 t) {
      matmul_tiled_chunks<T, 64, 64, 32, 4, 4>(a.data(), b.data(), scratch.data(), va, vb, cdims, g, uint3{t.x, t.y, 0}); });
    launch({count, 1, 1}, {1, 1}, [&](uint3 g, uint2) {
      matmul_chunk_sums<T, D>(scratch.data(), sums.data(), bias.data(), dims, count, g.x); });
    out.push_back(as_floats(sums));
  }
  for (uint rc : {4u, 8u}) {
    if (rows * ((n + rc - 1) / rc) > 256) continue;
    std::vector<D> got(count);
    launch({(n + rc - 1) / rc, rows, 1}, {256, 1}, [&](uint3 g, uint2 t) {
      if (rc == 4) matmul_rows<T, D, 4>(a.data(), b.data(), got.data(), bias.data(), va, vb, dims, uint2{g.x, g.y}, t.x);
      else matmul_rows<T, D, 8>(a.data(), b.data(), got.data(), bias.data(), va, vb, dims, uint2{g.x, g.y}, t.x); });
    out.push_back(as_floats(got));
  }
  std::vector<D> serial(count);
  launch({count, 1, 1}, {1, 1}, [&](uint3 g, uint2) {
    matmul_serial<T, D>(a.data(), b.data(), serial.data(), bias.data(), va, vb, dims, count, g.x); });
  out.push_back(as_floats(serial));
  return out;
}

// Returns x rounded to T and widened back to float.
template <typename T> std::vector<T> narrowed(const std::vector<float>& x) {
  std::vector<T> out(x.size());
  for (size_t i = 0; i < x.size(); i++) store(out.data(), i, x[i]);
  return out;
}
template <typename T> std::vector<float> widened(const std::vector<T>& x) { return as_floats(x); }

// Returns each of *runs* rounded to T and read back as floats.
template <typename T> std::vector<std::vector<float>> rounded(const std::vector<std::vector<float>>& runs) {
  std::vector<std::vector<float>> out;
  for (auto& run : runs) out.push_back(widened(narrowed<T>(run)));
  return out;
}

// Counts the outputs where the kernels on operands rounded to T, writing T or
// float, differ from the f32 kernels on those values widened, rounded to T
// once for a T result.

// Counts the outputs where any kernel's bits differ from *want*'s, kernel by kernel.
static int mismatches(const std::vector<std::vector<float>>& got, const std::vector<std::vector<float>>& want) {
  int bad = 0;
  for (size_t j = 0; j < want.size(); j++)
    for (size_t i = 0; i < want[j].size(); i++) bad += bits(got[j][i]) != bits(want[j][i]);
  return bad;
}

template <typename T> int half_mismatches(const std::vector<float>& a, const std::vector<float>& b, const std::vector<float>& bias,
                                          View va, View vb, uint batch, uint m, uint k, uint n) {
  auto at = narrowed<T>(a), bt = narrowed<T>(b), ct = narrowed<T>(bias);
  auto wide = products<float, float>(widened(at), widened(bt), widened(ct), va, vb, batch, m, k, n);
  return mismatches(products<T, float>(at, bt, ct, va, vb, batch, m, k, n), wide) +
         mismatches(products<T, T>(at, bt, ct, va, vb, batch, m, k, n), rounded<T>(wide));
}

// Counts the 16-bit patterns that do not survive element then store; a NaN
// need only stay a NaN of its sign. *exponent* and *fraction* mask T's fields.
template <typename T> int round_trips(uint exponent, uint fraction) {
  auto nan = [&](uint h) { return (h & exponent) == exponent && (h & fraction) != 0; };
  int bad = 0;
  for (uint h = 0; h < 65536; h++) {
    T x{ushort(h)}, y;
    store(&y, 0, element(&x, 0));
    bad += nan(h) ? !nan(y.bits) || (y.bits & 0x8000) != (h & 0x8000) : y.bits != h;
  }
  return bad;
}

int main() {
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> uni(-1, 1);
  int failures = 0, cases = 0;
  struct Case { uint batch, m, k, n; bool ta, tb; };
  std::vector<Case> list = {{1,1,1,1,0,0},{1,3,200,70,0,0},{1,70,63,33,0,0},{1,64,64,64,0,0},{2,37,129,65,0,0},
    {3,17,577,40,1,0},{1,33,100,97,0,1},{2,65,700,31,1,1},{1,128,768,96,0,1},{1,5,1,3,0,0},{1,100,512,100,0,0},{4,20,64,20,1,0},{1,70,1100,65,1,0},
    {1,1,576,40,0,1},{2,3,1100,20,1,1},{1,1,1,9,0,1},{1,2,1536,30,0,1},{1,1,130,33,0,0}};
  for (auto c : list) {
    // a is [batch, m, k] (stored transposed per matrix when ta), b is [batch, k, n] (transposed when tb).
    std::vector<float> a(c.batch * c.m * c.k), b(c.batch * c.k * c.n);
    for (auto& v : a) v = uni(rng);
    for (auto& v : b) v = uni(rng);
    if (c.k == 1) { a[0] = -0.0f; b[0] = 0.5f; }  // a -0 total for the first output
    View va = c.ta ? make_view({(int)c.batch,(int)c.m,(int)c.k},{(int)(c.m*c.k),1,(int)c.m},0)
                   : make_view({(int)c.batch,(int)c.m,(int)c.k},{(int)(c.m*c.k),(int)c.k,1},0);
    View vb = c.tb ? make_view({(int)c.batch,(int)c.k,(int)c.n},{(int)(c.k*c.n),1,(int)c.k},0)
                   : make_view({(int)c.batch,(int)c.k,(int)c.n},{(int)(c.k*c.n),(int)c.n,1},0);
    std::vector<float> bias(c.n);
    for (auto& v : bias) v = uni(rng);
    auto runs = products<float, float>(a, b, bias, va, vb, c.batch, c.m, c.k, c.n);
    auto& split = runs[0];
    auto& t32 = runs[1];
    auto& t64 = runs[2];
    auto& t3264 = runs[3];
    std::vector<std::vector<float>> passes(runs.begin() + 4, runs.end() - 1);
    auto& serial = runs.back();
    int half_bad = half_mismatches<bf16>(a, b, bias, va, vb, c.batch, c.m, c.k, c.n) +
                   half_mismatches<f16>(a, b, bias, va, vb, c.batch, c.m, c.k, c.n);
    int differ = 0;
    for (size_t i = 0; i < split.size(); i++) differ += bits(serial[i]) != bits(t32[i]);
    printf("  control: serial differs from tiled in %d of %zu outputs\n", differ, split.size());
    int bad = 0;
    for (size_t i = 0; i < split.size(); i++)
      if (bits(split[i]) != bits(t32[i]) || bits(split[i]) != bits(t64[i]) || bits(split[i]) != bits(t3264[i]) ||
          std::any_of(passes.begin(), passes.end(), [&](auto& p) { return bits(p[i]) != bits(split[i]); })) {
        if (bad++ < 3) printf("  mismatch at %zu: split %08x t32 %08x t64 %08x t32x64 %08x\n", i, bits(split[i]), bits(t32[i]), bits(t64[i]), bits(t3264[i]));
      }
    if (half_bad) printf("  16-bit operands: %d outputs differ from f32 on the widened values\n", half_bad);
    bad += half_bad;
    cases++;
    printf("%s batch %u m %u k %u n %u%s%s\n", bad ? "FAIL" : "ok  ", c.batch, c.m, c.k, c.n, c.ta ? " a^T" : "", c.tb ? " b^T" : "");
    if (bad) failures++;
  }
  int trips = round_trips<bf16>(0x7f80, 0x7f) + round_trips<f16>(0x7c00, 0x3ff);
  printf("%d 16-bit patterns fail the round trip\n", trips);
  printf("%d of %d cases bit-identical\n", cases - failures, cases);
  failures += trips != 0;
  return failures != 0;
}
