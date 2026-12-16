# Times the products of decoding one SmolLM2-135M token on Metal, on the GPU
# alone, in each matmul mode, with F32 and BF16 weights.
#
#     crystal run --release bench/decode_matmul_metal.cr
#
# Weights are stored as `Tensor#linear` takes them, [n, k], and each product
# cycles through LAYERS of them, so that they come from memory rather than the
# GPU's cache. Each cell is µs per product and GB/s of weights read. Apple
# Silicon only.
require "../src/tensomite"
{% if flag?(:darwin) && flag?(:aarch64) %}
  require "../src/tensomite/metal"
{% end %}

include Tensomite

LAYERS = 30
ROUNDS =  8

# The products of a decoded token, as {name, k, n}.
SHAPES = [
  {"q·k·v", 576, 960},
  {"attention out", 576, 576},
  {"mlp gate·up", 576, 3072},
  {"mlp down", 1536, 576},
]

def matrix(device : Device, shape : Array(Int32), seed : Int32, dtype : DType) : Tensor
  rng = Random.new(seed)
  Tensor.from(Array(Float32).new(shape.product(1)) { rng.rand(-1f32...1f32) }, shape, device).to(dtype).realize
end

{% if flag?(:darwin) && flag?(:aarch64) %}
  abort "no Metal GPU" unless Metal.available?
  metal = Metal.default
  modes = [Metal::MatMulMode::Split, Metal::MatMulMode::Tiled, Metal::MatMulMode::TiledTwoPass, Metal::MatMulMode::Serial]

  puts "#{metal.name}; µs per product, and GB/s of weights read"
  puts
  puts "product|dtype|" + modes.join("|")
  puts "-------|-----|" + modes.map { |mode| "-" * mode.to_s.size }.join("|")
  {DType::F32, DType::BF16}.each do |dtype|
    SHAPES.each do |(name, k, n)|
      x = matrix(metal, [1, k], 1, dtype)
      weights = Array.new(LAYERS) { |i| matrix(metal, [n, k], i + 2, dtype) }
      cells = modes.map do |mode|
        metal.matmul_mode = mode
        weights.each { |weight| x.linear(weight).realize }
        profile = Metal::Profile.new(per_kernel: true)
        metal.profile = profile
        ROUNDS.times { weights.each { |weight| x.linear(weight).realize } }
        metal.profile = nil
        seconds = profile.kernels["MatMul"][1] / (ROUNDS * LAYERS)
        "%.1f, %.0f" % {seconds * 1e6, dtype.bytes_for(k * n) / seconds / 1e9}
      end
      puts "#{name} [1,#{k}]·[#{k},#{n}]|#{dtype}|#{cells.join('|')}"
    end
  end
  metal.matmul_mode = Metal::MatMulMode::Auto
{% else %}
  puts "bench/decode_matmul_metal.cr measures Metal, which needs macOS on Apple Silicon"
{% end %}
