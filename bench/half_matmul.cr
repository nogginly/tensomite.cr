# Times matrix products in F32, BF16 and F16 on GPT-2 small's matrix-vector
# shapes and one prefill shape, as decoding and prefill use them.
#
#     crystal run --release -Dcuda bench/half_matmul.cr -- cuda
#     crystal run --release bench/half_matmul.cr -- metal
#     crystal run --release bench/half_matmul.cr -- blas
#
# Each timing realises 20 independent products at once and takes the median of
# 9 runs. Both operands, and the product, are in the dtype timed.
require "../src/tensomite"
require "../src/tensomite/blas"
{% if flag?(:darwin) && flag?(:aarch64) %}
  require "../src/tensomite/metal"
{% end %}
{% if flag?(:cuda) %}
  require "../src/tensomite/cuda"
{% end %}

include Tensomite

PRODUCTS = 20
RUNS     =  9

SHAPES = {
  "attention q·k·v, 768 → 2304" => {1, 768, 2304},
  "MLP up, 768 → 3072"          => {1, 768, 3072},
  "MLP down, 3072 → 768"        => {1, 3072, 768},
  "logits, 768 → 50257"         => {1, 768, 50257},
  "prefill MLP up, 64 rows"     => {64, 768, 3072},
}

def random(device : Device, shape : Array(Int32), seed : Int32, dtype : DType) : Tensor
  rng = Random.new(seed)
  Tensor.from(Array(Float32).new(shape.product(1)) { rng.rand(-1f32...1f32) }, shape, device).to(dtype).realize
end

# Returns the median milliseconds of realising PRODUCTS products of *x* by *w*.
def time_products(x : Array(Tensor), w : Tensor) : Float64
  times = Array(Float64).new(RUNS) do
    start = Time.instant
    Tensor.cat(x.map(&.matmul(w)), 0).realize
    (Time.instant - start).total_milliseconds
  end
  times.sort[RUNS // 2]
end

devices = {"blas" => -> { BLAS.default.as(Device) }}
{% if flag?(:darwin) && flag?(:aarch64) %}
  devices["metal"] = -> { Metal.default.as(Device) }
{% end %}
{% if flag?(:cuda) %}
  devices["cuda"] = -> { CUDA.default.as(Device) }
{% end %}
device = devices[ARGV[0]? || "blas"]?.try(&.call) || abort "usage: bench/half_matmul.cr [#{devices.keys.join("|")}]"

dtypes = [DType::F32, DType::BF16, DType::F16]
puts "shape|" + dtypes.map { |dtype| "#{dtype} ms" }.join("|") + "|BF16 vs F32"
puts "-----|" + dtypes.map { "---" }.join("|") + "|---"
SHAPES.each do |name, (m, k, n)|
  times = dtypes.map do |dtype|
    x = Array.new(PRODUCTS) { |i| random(device, [m, k], i, dtype) }
    w = random(device, [k, n], 99, dtype)
    time_products(x, w)
  end
  puts "#{name}|" + times.map { |time| "%.3f" % time }.join("|") + "|%.2f×" % (times[0] / times[1])
end
