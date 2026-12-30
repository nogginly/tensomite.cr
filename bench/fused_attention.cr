# Times decoding's attention on a GPU, on the GPU alone: a few query rows of
# each head against its cached keys and values, as three ops and as one fused
# op.
#
#     crystal run --release bench/fused_attention.cr -- metal
#     crystal run --release -Dcuda bench/fused_attention.cr -- cuda
#
# Each cell is µs per layer. `picked` is what `Tensor.attention` chooses. Each
# run steps through LAYERS layers' caches, so that no cache of the GPU's holds
# them all.
require "../src/tensomite"
{% if flag?(:darwin) && flag?(:aarch64) %}
  require "../src/tensomite/metal"
{% end %}
{% if flag?(:cuda) %}
  require "../src/tensomite/cuda"
{% end %}

include Tensomite

ROUNDS =         10
LAYERS =          8
SCALE  = 0.0625_f32

# The layers, as {name, key heads, queries a head, head width}.
SHAPES = [
  {"Qwen3 4B", 8, 4, 128},
  {"SmolLM2 1.7B", 32, 1, 64},
  {"SmolLM2 135M", 3, 3, 64},
  {"Muse Glimmer 30B", 2, 16, 128},
]
POSITIONS = [64, 256, 384, 512, 768, 1024, 4096]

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
  puts "#{device.name}; µs per layer"
  puts
  puts "layer|positions|three ops|fused|picked"
  puts "-----|---------|---------|-----|------"
  SHAPES.each do |(name, heads, rows, width)|
    q = noise(device, [1, heads, rows, width], 2)
    POSITIONS.each do |positions|
      caches = Array.new(LAYERS) { |layer| {3, 4}.map { |seed| noise(device, [1, heads, positions, width], seed + 2 * layer) } }
      cells = [
        gpu_time(device, profile) { caches.each { |(k, v)| three_ops(q, k, v).realize } },
        gpu_time(device, profile) { caches.each { |(k, v)| fused(q, k, v).realize } },
      ]
      picked = Tensor.attention(q, *caches[0], scale: SCALE).node.op.try(&.attention?) ? "fused" : "three ops"
      puts "#{name}|#{positions}|#{cells.map { |time| (time / LAYERS).round(0).to_i }.join('|')}|#{picked}"
      GC.collect
    end
  end
end

def three_ops(q : Tensor, k : Tensor, v : Tensor) : Tensor
  q.matmul(k.transpose).softmax(scale: SCALE).matmul(v)
end

def fused(q : Tensor, k : Tensor, v : Tensor) : Tensor
  Tensor.lazy(Node.new(Op::Attention, [q, k, v], q.shape, q.dtype, q.device, scale: SCALE))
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
