# Times a prefill's quantised products on CUDA, on the GPU alone: the shapes of
# Ministral 3 3B's layers, by the number of rows, one thread per output, on
# lanes and on tiles.
#
#     crystal run --release -Dcuda bench/block_matmul_cuda.cr -- [q8_0|q4_0|q4_1]
#
# Each cell is µs per product, with the pass that quantises the activations, and
# the billions of multiply-adds a second that makes.
require "../src/tensomite"
require "../src/tensomite/cuda"

include Tensomite

ROUNDS = 5

# The products of a layer, as {name, k, n}.
SHAPES = [
  {"query", 3072, 4096},
  {"key, value", 3072, 1024},
  {"attention out", 4096, 3072},
  {"mlp in", 3072, 9216},
  {"mlp down", 9216, 3072},
]

def matrix(device : Device, shape : Array(Int32), seed : Int32) : Tensor
  rng = Random.new(seed)
  Tensor.from(Array(Float32).new(shape.product(1)) { rng.rand(-1f32...1f32) }, shape, device).realize
end

abort "no CUDA GPU" unless CUDA.available?
cuda = CUDA.default
format = DType.parse(ARGV[0]? || "q8_0")
modes = [BlockMatMulMode::Thread, BlockMatMulMode::Lanes, BlockMatMulMode::Tiled]

puts "#{cuda.name}, #{format}; µs per product, and G multiply-adds/s"
puts
puts "product|rows|#{modes.join('|')}"
puts "-------|----|#{modes.map { |mode| "-" * mode.to_s.size }.join('|')}"
SHAPES.each do |(name, k, n)|
  weight = matrix(cuda, [n, k], 1).quantize(format).realize
  {4, 8, 16, 32, 128, 512}.each do |rows|
    x = matrix(cuda, [rows, k], 2)
    cells = modes.map do |mode|
      cuda.block_mode = mode
      x.linear(weight).realize
      profile = CUDA::Profile.new(per_kernel: true)
      cuda.profile = profile
      ROUNDS.times { x.linear(weight).realize }
      cuda.profile = nil
      seconds = profile.kernels.sum { |_, (_, time)| time } / ROUNDS
      "%.0f, %.0f" % {seconds * 1e6, rows.to_f * k * n / seconds / 1e9}
    end
    puts "#{name} [#{rows},#{k}]·[#{n},#{k}]ᵀ|#{rows}|#{cells.join('|')}"
  end
end
