# Times the products of decoding one SmolLM2-135M token on CUDA, on the GPU
# alone, split, in two passes and in warps, with F32 and BF16 weights in both
# layouts: [k, n] contiguous, and [n, k] transposed, as `Llama` loads them.
#
#     crystal run --release -Dcuda bench/decode_matmul_cuda.cr
#
# Each product cycles through at least SPAN bytes of weights, so that they come
# from memory rather than the GPU's cache. Each cell is µs per product and GB/s
# of weights read.
require "../src/tensomite/cuda"

include Tensomite

SPAN   = 256 * 1024 * 1024
ROUNDS = 4

# The products of a decoded token, as {name, k, n}.
SHAPES = [
  {"q·k·v", 576, 960},
  {"attention out", 576, 576},
  {"mlp gate·up", 576, 3072},
  {"mlp down", 1536, 576},
  {"logits", 576, 49152},
]

def matrix(device : Device, shape : Array(Int32), seed : Int32, dtype : DType) : Tensor
  rng = Random.new(seed)
  Tensor.from(Array(Float32).new(shape.product(1)) { rng.rand(-1f32...1f32) }, shape, device).to(dtype).realize
end

abort "no CUDA GPU" unless CUDA.available?
cuda = CUDA.default
modes = [CUDA::MatMulMode::Split, CUDA::MatMulMode::TwoPass, CUDA::MatMulMode::Warps]

puts "#{cuda.name}; µs per product, and GB/s of weights read"
puts
puts "product|dtype|layout|" + modes.join("|")
puts "-------|-----|------|" + modes.map { |mode| "-" * mode.to_s.size }.join("|")
{DType::F32, DType::BF16}.each do |dtype|
  SHAPES.each do |(name, k, n)|
    x = matrix(cuda, [1, k], 1, dtype)
    count = Math.max(3, (SPAN / dtype.bytes_for(k * n)).ceil.to_i)
    {"[k,n]", "[n,k]ᵀ"}.each do |layout|
      transposed = layout != "[k,n]"
      weights = Array.new(count) { |i| matrix(cuda, transposed ? [n, k] : [k, n], i + 2, dtype) }
      product = ->(weight : Tensor) { transposed ? x.linear(weight) : x.matmul(weight) }
      cells = modes.map do |mode|
        cuda.matmul_mode = mode
        weights.each { |weight| product.call(weight).realize }
        profile = CUDA::Profile.new(per_kernel: true)
        cuda.profile = profile
        ROUNDS.times { weights.each { |weight| product.call(weight).realize } }
        cuda.profile = nil
        seconds = profile.kernels["MatMul"][1] / (ROUNDS * count)
        "%.1f, %.0f" % {seconds * 1e6, dtype.bytes_for(k * n) / seconds / 1e9}
      end
      puts "#{name} [1,#{k}]·[#{k},#{n}]|#{dtype}|#{layout}|#{cells.join('|')}"
    end
  end
end
cuda.matmul_mode = CUDA::MatMulMode::Auto
