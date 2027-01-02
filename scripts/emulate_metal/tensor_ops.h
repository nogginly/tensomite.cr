// Just enough of Metal 4's tensors and matmul2d for the matrix units' kernels to
// run on the CPU: products x · yᵀ of tensors held in threadgroup memory, whose
// results are shared among the 32 threads of a SIMD group. Include it after
// `current_thread` is defined.
#include <cstdint>

template <typename T, int N>
struct array {
    T v[N];
    T operator[](int i) const { return v[i]; }
};
template <typename T, int... N> struct extents {};
struct tensor_inline {};
struct execution_simdgroup {};

template <typename T, typename Extents, typename Tag>
struct tensor {
    T* data;
    array<int, 2> strides;
    tensor(T* data, Extents, array<int, 2> strides) : data(data), strides(strides) {}
};

namespace mpp::tensor_ops {
struct matmul2d_descriptor {
    enum class mode { multiply, multiply_accumulate };
    int m, n, k;
    bool transpose_left, transpose_right, relaxed;
    mode kind;
};

// A thread's share of an M x N result: every 32nd value. Metal's own layout
// differs, so a kernel must ask for its places.
template <typename T, int M, int N>
struct cooperative_tensor {
    T held[M * N / 32];
    T& operator[](int i) { return held[i]; }
    array<int, 2> get_multidimensional_index(int i) const {
        int flat = i * 32 + int(current_thread % 32);
        return {{flat % N, flat / N}};
    }
};

template <matmul2d_descriptor D, typename Scope>
struct matmul2d {
    static_assert(!D.transpose_left && D.transpose_right && D.kind == matmul2d_descriptor::mode::multiply);
    static_assert(D.k % 16 == 0, "the matrix units take depths in multiples of 16");
    template <typename A, typename B, typename T>
    cooperative_tensor<T, D.m, D.n> get_destination_cooperative_tensor() const { return {}; }
    template <typename A, typename B, typename T>
    void run(A a, B b, cooperative_tensor<T, D.m, D.n>& out) const {
        for (int i = 0; i < D.m * D.n / 32; i++) {
            auto place = out.get_multidimensional_index(i);
            T sum = 0;
            for (int s = 0; s < D.k; s++)
                sum += T(a.data[place[1] * a.strides[1] + s * a.strides[0]]) * T(b.data[place[0] * b.strides[1] + s * b.strides[0]]);
            out[i] = sum;
        }
    }
};
}
