// Runs the Metal block-format kernels (quantize_rows_q8_f32, quantize_halves_q8_f32,
// block_matmul_* and gather_blocks_f32) on the CPU, and checks their results against the
// host's, bit for bit: the quantising, tiled, matrix units' and lanes kernels as threadgroups
// of OS threads, the others one thread at a time. Reads the file blocks_data.cr writes.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
#include "shim.h"
typedef unsigned char uchar;
using std::fabs;
using std::max;
using std::round;
// A SIMD group's shuffle: each thread of the threadgroup posts its value, all
// meet, each reads the value of the lane it asks for in its group of 32, and
// all meet again before the slots are reused. Every thread of the threadgroup
// must call it the same number of times, as block_matmul_lanes_f32 ensures.
static thread_local unsigned int current_thread;
static float simd_slots[1024];
static float simd_shuffle(float value, ushort lane) {
    simd_slots[current_thread] = value;
    current_barrier->arrive_and_wait();
    float other = simd_slots[current_thread / 32 * 32 + lane];
    current_barrier->arrive_and_wait();
    return other;
}
// The largest and the sum of a SIMD group's values.
static float simd_max(float value) {
    float most = value;
    for (ushort lane = 0; lane < 32; lane++) most = max(most, simd_shuffle(value, lane));
    return most;
}
static int simd_sum(int value) {
    int total = 0;
    for (ushort lane = 0; lane < 32; lane++) total += int(simd_shuffle(float(value), lane));
    return total;
}
// The sums over a quad group, four neighbouring lanes.
static float2 quad_sum(float2 value) {
    float2 total(0.0f, 0.0f);
    for (ushort i = 0; i < 4; i++) {
        ushort lane = current_thread % 32 / 4 * 4 + i;
        total.x += simd_shuffle(value.x, lane);
        total.y += simd_shuffle(value.y, lane);
    }
    return total;
}
#include "blocks.inc"
#include "tensor_ops.h"
#include "units.inc"

// Calls body(group, thread) for each of `groups` threadgroups in turn, whose
// `size` threads are OS threads meeting at a barrier.
template <class F>
static void run_groups(unsigned int groups, unsigned int size, F body) {
    std::barrier<> barrier(size);
    current_barrier = &barrier;
    std::vector<std::thread> threads;
    for (unsigned int t = 0; t < size; t++)
        threads.emplace_back([=, &barrier] {
            current_thread = t;
            for (unsigned int group = 0; group < groups; group++) {
                body(group, t);
                barrier.arrive_and_wait();
            }
        });
    for (auto& thread : threads) thread.join();
}

static FILE* in;
static uint read_u32() { uint v; if (fread(&v, 4, 1, in) != 1) throw 1; return v; }
static std::vector<float> read_floats() {
    std::vector<float> v(read_u32());
    if (fread(v.data(), 4, v.size(), in) != v.size()) throw 1;
    return v;
}
static std::vector<uchar> read_bytes() {
    std::vector<uchar> v(read_u32());
    if (fread(v.data(), 1, v.size(), in) != v.size()) throw 1;
    return v;
}

static int compare(const char* what, const std::vector<float>& got, const std::vector<float>& want) {
    for (size_t i = 0; i < want.size(); i++) {
        if (std::memcmp(&got[i], &want[i], 4) != 0) {
            printf("%s: element %zu is %.9g, the host's %.9g\n", what, i, got[i], want[i]);
            return 1;
        }
    }
    printf("%s: %zu values, the host's bits\n", what, want.size());
    return 0;
}

int main(int argc, char** argv) {
    in = fopen(argv[1], "rb");
    int failures = 0;
    const char* names[] = {"Q8_0", "Q4_0", "Q4_1", "Q4_K"};
    const uint bytes[] = {34, 18, 20, 144};
    for (int f = 0; f < 8; f++) {
        uint kind = read_u32(), rows = read_u32(), n = read_u32(), k = read_u32();
        auto x = read_floats();
        auto w = read_bytes();
        auto bias = read_floats();
        auto want = read_floats();
        auto gathered = read_floats();
        View vx{};
        vx.ndim = 1; vx.shape[0] = rows * k; vx.strides[0] = 1; vx.dense = 1;
        uint blocks = rows * k / 32;
        // The matrix units read whole multiples of 16 rows, of sums too.
        std::vector<float> scales(blocks), sums(blocks + k);
        std::vector<char> qs((rows + 15) / 16 * 16 * k);
        // For Q4_K, a group of 32 threads quantises 128 values, and sums hold shorts.
        short* shorts = (short*)sums.data();
        run_groups(kind == Q4_K ? blocks / 4 : blocks, 32, [&](uint group, uint t) {
            if (kind == Q4_K)
                quantize_halves_q8_f32(x.data(), scales.data(), shorts, qs.data(), vx, blocks, group * 32 + t, t);
            else
                quantize_rows_q8_f32(x.data(), scales.data(), sums.data(), qs.data(), vx, blocks, group * 32 + t, t);
        });
        Blocks b{kind, bytes[kind], 0};
        uint3 dims{n, k, 1};
        uint count = rows * n;
        std::vector<float> got(count);
        char label[64];
        for (uint i = 0; i < count; i++)
            block_matmul_f32(w.data(), scales.data(), sums.data(), qs.data(), got.data(), bias.data(), b, dims, count, i);
        snprintf(label, sizeof label, "block_matmul %s", names[kind]);
        failures += compare(label, got, want);
        std::fill(got.begin(), got.end(), 0.0f);
        uint wide = (n + 63) / 64;
        run_groups(wide * ((rows + 63) / 64), 256, [&](uint group, uint t) {
            auto tiled = kind == Q4_K ? block_matmul_tiled<true> : block_matmul_tiled<false>;
            tiled(w.data(), scales.data(), sums.data(), qs.data(), got.data(), bias.data(), b, dims, count,
                  uint2{group % wide, group / wide}, uint2{t % 16, t / 16});
        });
        snprintf(label, sizeof label, "block_matmul_tiled %s, %u rows", names[kind], rows);
        failures += compare(label, got, want);
        std::fill(got.begin(), got.end(), 0.0f);
        uint threads = kind == Q4_K && rows > 64 ? 256 : 128, tall = threads / 2;
        run_groups(wide * ((rows + tall - 1) / tall), threads, [&](uint group, uint t) {
            if (kind == Q4_K) {
                block_matmul_units_q4_k(w.data(), scales.data(), shorts, qs.data(), got.data(), bias.data(), b, dims, count,
                                        uint2{group % wide, group / wide}, t, threads, t / 32);
                return;
            }
            auto units = kind == 0 ? block_matmul_units<0> : kind == 1 ? block_matmul_units<1> : block_matmul_units<2>;
            units(w.data(), scales.data(), sums.data(), qs.data(), got.data(), bias.data(), b, dims, count,
                  uint2{group % wide, group / wide}, t, t / 32);
        });
        snprintf(label, sizeof label, "block_matmul_units %s, %u rows", names[kind], rows);
        failures += compare(label, got, want);
        // Emulating the lanes' shuffles is too slow for many outputs.
        if (count < 1000) {
            std::fill(got.begin(), got.end(), 0.0f);
            run_groups((count + 3) / 4, 128, [&](uint group, uint t) {
                if (kind == Q4_K)
                    block_matmul_lanes_q4_k(w.data(), scales.data(), shorts, qs.data(), got.data(), bias.data(), b, dims,
                                            count, group, t / 32, 4, t % 32);
                else
                    block_matmul_lanes_f32(w.data(), scales.data(), sums.data(), qs.data(), got.data(), bias.data(), b, dims,
                                           count, group, t / 32, 4, t % 32);
            });
            snprintf(label, sizeof label, "block_matmul_lanes %s", names[kind]);
            failures += compare(label, got, want);
        }
        int ids[] = {3, 0, 36, 3};
        View vi{};
        vi.ndim = 1; vi.shape[0] = 4; vi.strides[0] = 1; vi.dense = 1;
        atomic_int errors[3] = {0, 0, 0};
        uint width = k, total = 4 * k;
        int table_rows = n;
        std::vector<float> rows_out(total);
        for (uint i = 0; i < total; i++)
            gather_blocks_f32(w.data(), ids, rows_out.data(), errors, b, vi, width, table_rows, total, i);
        snprintf(label, sizeof label, "gather_blocks %s", names[kind]);
        failures += compare(label, rows_out, gathered);
    }
    return failures;
}
