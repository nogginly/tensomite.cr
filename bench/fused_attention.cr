# Times decoding's attention on a GPU, on the GPU alone: a few query rows of
# each head against its cached keys and values, as three ops and as one fused
# op by how it divides the work (see `AttentionBlock`).
#
#     crystal run --release bench/fused_attention.cr -- metal
#     crystal run --release -Dcuda bench/fused_attention.cr -- cuda
#
# Each cell is µs per layer. `at memory speed` is the time to read the keys and
# values once at the rate the device adds up a large tensor. Each run steps
# through LAYERS layers' caches, so that no cache of the GPU's holds them all.
require "../src/tensomite"
{% if flag?(:darwin) && flag?(:aarch64) %}
  require "../src/tensomite/metal"
{% end %}
{% if flag?(:cuda) %}
  require "../src/tensomite/cuda"
{% end %}

include Tensomite

ROUNDS  = 10
LAYERS  =  8
THREADS = [128, 256, 512]

# The layers, as {name, key heads, queries a head, head width, positions}.
SHAPES = [
  {"Gemma 4 12B, windowed", 8, 2, 256, [256, 1040, 2048]},
  {"Qwen3 4B", 8, 4, 128, [256, 1024, 4096]},
  {"SmolLM2 1.7B", 32, 1, 64, [256, 1024, 4096]},
]

# Returns a tensor of values in [-1, 1): 8,191 random ones, repeated.
def noise(device : Device, shape : Array(Int32), seed : Int32) : Tensor
  rng = Random.new(seed)
  drawn = Array(Float32).new(8191) { rng.rand(-1f32...1f32) }
  Tensor.from(Array(Float32).new(shape.product(1)) { |i| drawn.unsafe_fetch(i % 8191) }, shape, device).realize
end

# Returns the µs of GPU time a run of the block takes on *device*, whose
# profiles are *profile*'s class.
def gpu_time(device : D, profile : P.class, &) : Float64 forall D, P
  yield
  kernels = profile.new(per_kernel: true)
  device.profile = kernels
  ROUNDS.times { yield }
  device.profile = nil
  kernels.kernels.sum { |_, (_, seconds)| seconds } / ROUNDS * 1e6
end

def table(device : D, profile : P.class) : Nil forall D, P
  read = noise(device, [1 << 26], 1)
  rate = read.size * 4.0 / gpu_time(device, profile) { read.sum.realize }
  blocks = AttentionBlock::QUERIES.reverse.flat_map { |queries| THREADS.map { |threads| AttentionBlock.new(queries, threads) } }
  puts "#{device.name}; µs per layer, by queries × threads a block; sums read #{(rate / 1000).round(0).to_i} GB/s"
  puts
  puts "layer|positions|at memory speed|three ops|#{blocks.map { |block| "#{block.queries}×#{block.threads}" }.join('|')}"
  puts "-----|---------|---------------|---------|#{blocks.map { "---" }.join('|')}"
  SHAPES.each do |(name, heads, rows, width, counts)|
    q = noise(device, [1, heads, rows, width], 2)
    counts.each do |positions|
      caches = Array.new(LAYERS) { |layer| {3, 4}.map { |seed| noise(device, [1, heads, positions, width], seed + 2 * layer) } }
      cells = [caches[0].sum(&.size) * 4.0 / rate, gpu_time(device, profile) { caches.each { |(k, v)| three_ops(q, k, v) } } / LAYERS]
      times = blocks.map do |block|
        next unless AttentionBlock.fits?(block.queries, rows, positions)
        device.attention_block = block
        gpu_time(device, profile) { caches.each { |(k, v)| Tensor.attention(q, k, v, scale: 0.0625).realize } } / LAYERS
      end
      device.attention_block = nil
      puts "#{name}|#{positions}|#{(cells + times).map { |time| time.try(&.round(0).to_i) || "" }.join('|')}"
      GC.collect
    end
  end
end

def three_ops(q : Tensor, k : Tensor, v : Tensor) : Tensor
  q.matmul(k.transpose).softmax(scale: 0.0625).matmul(v).realize
end

case ARGV.first?
when "metal"
  {% if flag?(:darwin) && flag?(:aarch64) %}
    table(Metal.default, Metal::Profile)
  {% else %}
    abort "Metal needs macOS on Apple Silicon"
  {% end %}
when "cuda"
  {% if flag?(:cuda) %}
    abort "no CUDA GPU" unless CUDA.available?
    table(CUDA.default, CUDA::Profile)
  {% else %}
    abort "CUDA needs a build with -Dcuda"
  {% end %}
else
  abort "usage: fused_attention.cr metal|cuda"
end
