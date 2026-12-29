// Checks that the elementwise kernels, the forward row ops, rotary embeddings
// and fused attention, emulated on the CPU, give on bfloat16 and half sources
// the bits of their f32 kernels on those values widened, rounded once to the
// sources' type; and that the cross-entropy kernels give the bits of the
// kernels of the composite they replace. Built and run by run.sh, which extracts the kernels into
// rows.inc.
#include "shim.h"
#include "rows.inc"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <string>

// Runs `groups` threadgroups of `threads` threads in turn, each group's threads
// concurrently.
template <typename F>
void launch(uint groups, uint threads, F body) {
  for (uint g = 0; g < groups; g++) {
    std::barrier<> bar(threads);
    current_barrier = &bar;
    std::vector<std::thread> pool;
    for (uint t = 0; t < threads; t++) pool.emplace_back([&, t] { body(g, t); });
    for (auto& th : pool) th.join();
  }
}

static View dense(std::vector<int> shape) {
  View v{}; v.ndim = shape.size(); v.dense = 1;
  int stride = 1;
  for (int d = v.ndim - 1; d >= 0; d--) { v.shape[d] = shape[d]; v.strides[d] = stride; stride *= shape[d]; }
  return v;
}

static uint bits(float f) { uint u; memcpy(&u, &f, 4); return u; }

template <typename T> std::vector<T> narrowed(const std::vector<float>& x) {
  std::vector<T> out(x.size());
  for (size_t i = 0; i < x.size(); i++) store(out.data(), i, x[i]);
  return out;
}
template <typename T> std::vector<float> widened(const std::vector<T>& x) {
  std::vector<float> out(x.size());
  for (size_t i = 0; i < x.size(); i++) out[i] = element(x.data(), i);
  return out;
}

static std::mt19937 rng(11);
static std::vector<float> values(size_t n) {
  std::uniform_real_distribution<float> uni(-2, 2);
  std::vector<float> out(n);
  for (auto& v : out) v = uni(rng);
  return out;
}

// The kernels under test, each run on sources of type T into a T output.
template <typename T> struct Ops {
  using V = std::vector<T>;
  static V add(const std::vector<V>& s, uint n) {
    V out(n); View va = dense({(int)n}), vb = va;
    launch(n, 1, [&](uint g, uint) { add_of<T>(s[0].data(), s[1].data(), out.data(), va, vb, n, g); });
    return out;
  }
  static V exp(const std::vector<V>& s, uint n) {
    V out(n); View va = dense({(int)n});
    launch(n, 1, [&](uint g, uint) { exp_of<T>(s[0].data(), out.data(), va, n, g); });
    return out;
  }
  static uint row_threads(uint n) { return std::min((n + REDUCE_CHUNK - 1) / REDUCE_CHUNK, (uint)REDUCE_THREADS); }
  static V softmax(const std::vector<V>& s, uint rows, uint n) {
    V out(rows * n); View v = dense({(int)rows, (int)n});
    uint threads = row_threads(n);
    launch(rows, threads, [&](uint g, uint t) { softmax_rows<T>(s[0].data(), out.data(), v, n, g, t, threads); });
    return out;
  }
  static V softmax_scaled(const std::vector<V>& s, uint rows, uint n) {
    V out(rows * n); View v = dense({(int)rows, (int)n}), vm = v;
    uint threads = row_threads(n), flags = 3;
    float scale = 0.5f;
    launch(rows, threads, [&](uint g, uint t) { softmax_scaled_rows<T>(s[0].data(), s[1].data(), out.data(), v, vm, n, scale, flags, g, t, threads); });
    return out;
  }
  static V log_softmax(const std::vector<V>& s, uint rows, uint n) {
    V out(rows * n); View v = dense({(int)rows, (int)n});
    uint threads = row_threads(n);
    launch(rows, threads, [&](uint g, uint t) { log_softmax_rows<T>(s[0].data(), out.data(), v, n, g, t, threads); });
    return out;
  }
  static V layernorm(const std::vector<V>& s, uint rows, uint n) {
    V out(rows * n); View v = dense({(int)rows, (int)n}), vw = v, vb = v;
    uint threads = row_threads(n);
    float epsilon = 1e-5f;
    launch(rows, threads, [&](uint g, uint t) { layernorm_rows<T>(s[0].data(), s[1].data(), s[2].data(), out.data(), v, vw, vb, n, epsilon, g, t, threads); });
    return out;
  }
  static V rmsnorm(const std::vector<V>& s, uint rows, uint n) {
    V out(rows * n); View v = dense({(int)rows, (int)n}), vw = v;
    uint threads = 32, weighted = 1;
    float epsilon = 1e-5f;
    launch(rows, threads, [&](uint g, uint t) { rmsnorm_rows<T>(s[0].data(), s[1].data(), out.data(), v, vw, n, epsilon, weighted, g, t, threads); });
    return out;
  }
  static V rope(const std::vector<V>& s, uint rows, uint n) {
    uint count = rows * n;
    V out(count); View va = dense({(int)rows, (int)n}), vc = va, vs = va;
    launch(count, 1, [&](uint g, uint) { rope_of<T>(s[0].data(), s[1].data(), s[2].data(), out.data(), va, vc, vs, n, count, g); });
    return out;
  }
  // q [heads, rows, width], k and v [heads, positions, width], mask [heads,
  // rows, positions]; R queries a threadgroup of threads.
  template <uint R> static V attention(const std::vector<V>& s, uint heads, uint rows, uint positions, uint width, uint threads) {
    V out(heads * rows * width);
    View vq = dense({(int)heads, (int)rows, (int)width}), vk = dense({(int)heads, (int)positions, (int)width}), vv = vk;
    View vm = dense({(int)heads, (int)rows, (int)positions});
    uint out_width = width, masked = 1;
    float scale = 0.25f;
    launch(heads * rows / R, threads, [&](uint g, uint t) {
      attention_rows<T, R>(s[0].data(), s[1].data(), s[2].data(), s[3].data(), out.data(), vq, vk, vv, vm, rows, positions,
                        width, out_width, scale, masked, g, t, threads); });
    return out;
  }
};

// Counts the outputs where *f* on sources rounded to T differs from *f* on
// those values widened, rounded to T once.
template <typename T, typename F, typename G>
int check(const char* name, const std::vector<std::vector<float>>& sources, F narrow, G wide) {
  std::vector<std::vector<T>> ts;
  std::vector<std::vector<float>> fs;
  for (auto& s : sources) { ts.push_back(narrowed<T>(s)); fs.push_back(widened(ts.back())); }
  auto got = widened(narrow(ts));
  auto want = widened(narrowed<T>(wide(fs)));
  int bad = 0;
  for (size_t i = 0; i < want.size(); i++) bad += bits(got[i]) != bits(want[i]);
  printf("%s %-14s %s\n", bad ? "FAIL" : "ok  ", name, sizeof(T) == 2 && std::is_same_v<T, bf16> ? "bf16" : "f16");
  return bad != 0;
}

template <typename T> int check_all() {
  using H = Ops<T>;
  using F = Ops<float>;
  using VT = std::vector<std::vector<T>>;
  using VF = std::vector<std::vector<float>>;
  int failures = 0;
  uint n = 300, rows = 3, cols = 70, heads = 3, positions = 37, width = 64;
  auto x = values(n), y = values(n);
  failures += check<T>("add", {x, y}, [&](const VT& s) { return H::add(s, n); }, [&](const VF& s) { return F::add(s, n); });
  failures += check<T>("exp", {x}, [&](const VT& s) { return H::exp(s, n); }, [&](const VF& s) { return F::exp(s, n); });
  auto r = values(rows * cols), m = values(rows * cols), w = values(rows * cols), b = values(rows * cols);
  failures += check<T>("softmax", {r}, [&](const VT& s) { return H::softmax(s, rows, cols); }, [&](const VF& s) { return F::softmax(s, rows, cols); });
  failures += check<T>("softmax_scaled", {r, m}, [&](const VT& s) { return H::softmax_scaled(s, rows, cols); }, [&](const VF& s) { return F::softmax_scaled(s, rows, cols); });
  failures += check<T>("log_softmax", {r}, [&](const VT& s) { return H::log_softmax(s, rows, cols); }, [&](const VF& s) { return F::log_softmax(s, rows, cols); });
  failures += check<T>("layernorm", {r, w, b}, [&](const VT& s) { return H::layernorm(s, rows, cols); }, [&](const VF& s) { return F::layernorm(s, rows, cols); });
  failures += check<T>("rmsnorm", {r, w}, [&](const VT& s) { return H::rmsnorm(s, rows, cols); }, [&](const VF& s) { return F::rmsnorm(s, rows, cols); });
  failures += check<T>("rope", {r, m, w}, [&](const VT& s) { return H::rope(s, rows, cols); }, [&](const VF& s) { return F::rope(s, rows, cols); });
  uint queries = 4;
  auto q = values(heads * queries * width), k = values(heads * positions * width), v = values(heads * positions * width);
  auto mask = values(heads * queries * positions);
  auto one = [&](const VF& s) { return F::template attention<1>(s, heads, queries, positions, width, 128); };
  failures += check<T>("attention", {q, k, v, mask}, [&](const VT& s) { return H::template attention<1>(s, heads, queries, positions, width, 128); }, one);
  failures += check<T>("attention_by_2", {q, k, v, mask}, [&](const VT& s) { return H::template attention<2>(s, heads, queries, positions, width, 32); }, one);
  failures += check<T>("attention_by_4", {q, k, v, mask}, [&](const VT& s) { return H::template attention<4>(s, heads, queries, positions, width, 256); }, one);
  return failures;
}

// Counts the rows where cross_entropy_f32, or cross_entropy_grad_f32 for a
// gradient g, differs from what log_softmax_f32, pick_f32 negated, place_f32
// of -g and log_softmax_grad_f32 give; every third row is ignored.
int check_cross_entropy(uint rows, uint n) {
  auto x = values(rows * n), g = values(rows);
  for (auto& v : x) v *= 4;
  std::vector<int> ids(rows);
  for (uint r = 0; r < rows; r++) ids[r] = r % 3 == 1 ? -1 : (r * 37 + 5) % n;
  View v = dense({(int)rows, (int)n}), vi = dense({(int)rows}), vg = vi;
  uint threads = Ops<float>::row_threads(n);
  int ignoring = 1, ignore = -1, errors[3] = {0, 0, 0};
  std::vector<float> ls(rows * n), loss(rows), grad(rows * n), placed(rows * n, 0.0f), want(rows * n);
  launch(rows, threads, [&](uint r, uint t) { log_softmax_rows<float>(x.data(), ls.data(), v, n, r, t, threads); });
  launch(rows, threads, [&](uint r, uint t) { cross_entropy_f32(x.data(), ids.data(), loss.data(), errors, v, vi, n, ignoring, ignore, r, t, threads); });
  launch(rows, threads, [&](uint r, uint t) { cross_entropy_grad_f32(g.data(), x.data(), ids.data(), grad.data(), errors, vg, v, vi, n, ignoring, ignore, r, t, threads); });
  for (uint r = 0; r < rows; r++) if (ids[r] != ignore) placed[r * n + ids[r]] = 0.0f + -g[r];
  float scale = 1.0f; uint flags = 0;
  launch(rows, threads, [&](uint r, uint t) { log_softmax_grad_f32(placed.data(), ls.data(), want.data(), v, v, n, scale, flags, r, t, threads); });
  int bad = errors[0] != 0;
  for (uint r = 0; r < rows; r++) {
    float picked = ids[r] == ignore ? 0.0f : ls[r * n + ids[r]];
    bool differs = bits(loss[r]) != bits(-picked);
    for (uint j = 0; j < n; j++) differs |= bits(grad[r * n + j]) != bits(want[r * n + j]);
    bad += differs;
  }
  printf("%s cross_entropy  f32, %u columns\n", bad ? "FAIL" : "ok  ", n);
  return bad != 0;
}

int main() {
  int failures = check_all<bf16>() + check_all<f16>() + check_cross_entropy(7, 70) + check_cross_entropy(4, 3000);
  printf("%d kernels differ\n", failures);
  return failures != 0;
}
