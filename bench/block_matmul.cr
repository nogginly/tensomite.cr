# Times quantised products on a GPU, on the GPU alone: the shapes of Ministral 3
# 3B's layers, by the number of rows, then its output head for one row and four,
# as decoding computes it. Each is run one thread per output, on lanes, on
# tiles, on the GPU's matrix units, and as `Auto` chooses.
#
#     crystal run --release bench/block_matmul.cr -- metal [q8_0|q4_0|q4_1|q4_k]
#     crystal run --release -Dcuda bench/block_matmul.cr -- cuda [q8_0|q4_0|q4_1|q4_k]
#
# With `q4_k`, the shapes are Muse Glimmer's instead.
#
# Each cell is µs per product, with the pass that quantises the activations, and
# the billions of multiply-adds a second that makes.
require "../src/tensomite"
{% if flag?(:darwin) && flag?(:aarch64) %}
  require "../src/tensomite/metal"
{% end %}
{% if flag?(:cuda) %}
  require "../src/tensomite/cuda"
{% end %}

include Tensomite

ROUNDS = 5
MODES  = [BlockMatMulMode::Thread, BlockMatMulMode::Lanes, BlockMatMulMode::Tiled, BlockMatMulMode::Units, BlockMatMulMode::Auto]
ROWS   = [1, 4, 8, 16, 24, 32, 64, 128, 512]

# The products, as {name, k, n, rows}.
SHAPES = [
  {"query", 3072, 4096, ROWS},
  {"key, value", 3072, 1024, ROWS},
  {"attention out", 4096, 3072, ROWS},
  {"mlp in", 3072, 9216, ROWS},
  {"mlp down", 9216, 3072, ROWS},
  {"head", 3072, 131_072, [1, 4]},
]

# Muse Glimmer's products.
WIDE_ROWS   = [1, 4, 8, 16, 32, 64, 128, 512]
WIDE_SHAPES = [
  {"mlp in", 6656, 39_936, WIDE_ROWS},
  {"mlp down", 19_968, 6656, WIDE_ROWS},
  {"head", 6656, 131_072, [1]},
]

# Returns a weight in *format*, its `Q4_K` blocks 8,191 bytes at a time the same.
def weight_in(format : DType, device : Device, shape : Array(Int32)) : Tensor
  return matrix(device, shape, 1).quantize(format).realize unless format.q4_k?
  rng = Random.new(1)
  drawn = Bytes.new(8191) { rng.rand(UInt8) }
  bytes = Memory.allocate(format.bytes_for(shape.product(1_i64)))
  # Bytes 1 and 3 of a block end its scales: 0x14 makes each about 0.001.
  bytes.size.times { |i| bytes.pointer[i] = {1, 3}.includes?(i % 144) ? 0x14_u8 : drawn.unsafe_fetch(i % 8191) }
  Tensor.from_blocks(bytes, shape, format, device)
end

# Returns a matrix of values in [-1, 1): 8,191 random ones, repeated.
def matrix(device : Device, shape : Array(Int32), seed : Int32) : Tensor
  rng = Random.new(seed)
  drawn = Array(Float32).new(8191) { rng.rand(-1f32...1f32) }
  Tensor.from(Array(Float32).new(shape.product(1)) { |i| drawn.unsafe_fetch(i % 8191) }, shape, device).realize
end

# Returns the seconds of GPU time a run of the block takes on *device*, whose
# profiles are *profile*'s class.
def gpu_seconds(device : D, profile : P, &) : Float64 forall D, P
  yield
  device.profile = profile
  ROUNDS.times { yield }
  device.profile = nil
  profile.kernels.sum { |_, (_, seconds)| seconds } / ROUNDS
end

def table(device : D, format : DType, profile : P.class) : Nil forall D, P
  puts "#{device.name}, #{format}; µs per product, and G multiply-adds/s"
  puts
  puts "product|rows|#{MODES.join('|')}"
  puts "-------|----|#{MODES.map { |mode| "-" * mode.to_s.size }.join('|')}"
  (format.q4_k? ? WIDE_SHAPES : SHAPES).each do |(name, k, n, counts)|
    weight = weight_in(format, device, [n, k])
    counts.each do |rows|
      x = matrix(device, [rows, k], 2)
      cells = MODES.map do |mode|
        device.block_mode = mode
        seconds = gpu_seconds(device, profile.new(per_kernel: true)) { x.linear(weight).realize }
        "%.0f, %.0f" % {seconds * 1e6, rows.to_f * k * n / seconds / 1e9}
      end
      puts "#{name} [#{rows},#{k}]·[#{n},#{k}]ᵀ|#{rows}|#{cells.join('|')}"
    end
  end
end

format = DType.parse(ARGV[1]? || "q8_0")
case ARGV[0]?
when "metal"
  {% if flag?(:darwin) && flag?(:aarch64) %}
    table(Metal.default, format, Metal::Profile)
  {% else %}
    abort "Metal needs Apple Silicon"
  {% end %}
when "cuda"
  {% if flag?(:cuda) %}
    table(CUDA.default, format, CUDA::Profile)
  {% else %}
    abort "build with -Dcuda"
  {% end %}
else
  abort "usage: block_matmul metal|cuda [q8_0|q4_0|q4_1|q4_k]"
end
