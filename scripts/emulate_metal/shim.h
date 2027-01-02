// Just enough of MSL for kernels to compile as C++ and run on the CPU.
//
// Address-space qualifiers vanish, except that threadgroup variables become
// static, so the threads of one threadgroup share them; run one threadgroup at a
// time. threadgroup_barrier waits on `current_barrier`, which the launcher sets
// to a barrier for that threadgroup's threads.
#include <cstdint>
#include <algorithm>
#include <barrier>
#include <thread>
#include <functional>
#include <cmath>
#include <cstring>
typedef uint32_t uint;
typedef uint16_t ushort;
typedef unsigned char uchar;
typedef _Float16 half;
template <typename T, typename S> T as_type(S s) { static_assert(sizeof(T) == sizeof(S)); T t; std::memcpy(&t, &s, sizeof t); return t; }
using std::rint;
struct uint2 { uint x, y; };
struct uint3 { uint x, y, z; };
struct uint4 {
  uint x, y, z, w;
  uint4() = default;
  explicit uint4(uint v) : x(v), y(v), z(v), w(v) {}
  uint4 operator^(uint4 o) const { uint4 r; r.x = x ^ o.x; r.y = y ^ o.y; r.z = z ^ o.z; r.w = w ^ o.w; return r; }
};
struct float2 {
  float x, y;
  float2() = default;
  float2(float a, float b) : x(a), y(b) {}
};
struct char4 { signed char x, y, z, w; };
struct float4 {
  float x, y, z, w;
  float4() = default;
  explicit float4(char4 c) : x(c.x), y(c.y), z(c.z), w(c.w) {}
  float4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
  float operator[](uint i) const { return i == 0 ? x : i == 1 ? y : i == 2 ? z : w; }
};
inline float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
#define kernel
#define device
#define constant
#define threadgroup static
#define host_name(x)
using std::min;
inline std::barrier<>* current_barrier;
enum class mem_flags { mem_threadgroup };
inline void threadgroup_barrier(mem_flags) { current_barrier->arrive_and_wait(); }
// Atomics on device memory, as GCC's builtins.
typedef int atomic_int;
enum memory_order { memory_order_relaxed };
inline int atomic_fetch_add_explicit(int* p, int v, memory_order) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
inline void atomic_store_explicit(int* p, int v, memory_order) { __atomic_store_n(p, v, __ATOMIC_RELAXED); }
// MSL's precise maths, as the C++ library's correctly rounded functions; the
// Metal compiler's may differ in the last place, so a check compares a kernel
// only with itself on other types.
namespace precise {
using std::exp;
using std::log;
using std::sqrt;
using std::tanh;
}
