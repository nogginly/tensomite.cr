# Times causal attention, forward and backward, as band ops (`Tensor.attention`
# with `causal: true`) and as the composite under a causal mask, at growing
# lengths, with each one's peak device memory: what fused training attention
# (G-07, #163) saves, op by op. Band ops run where the device fuses them;
# elsewhere both rows are the composite.
#
#     crystal run --release bench/band_attention.cr                 # CPU
#     crystal run --release bench/band_attention.cr -- metal
#     crystal run --release -Dcuda bench/band_attention.cr -- cuda
#     crystal run --release -Dcuda bench/band_attention.cr -- cuda 1024   # with a window
#
# Each case is realised WARMUP times, then RUNS times; the table gives the
# median milliseconds and the peak of live bytes over the timed runs.
require "../src/tensomite"
require "../src/tensomite/blas"
{% if flag?(:darwin) && flag?(:aarch64) %}
  require "../src/tensomite/metal"
{% end %}
{% if flag?(:cuda) %}
  require "../src/tensomite/cuda"
{% end %}

include Tensomite

WARMUP =  2
RUNS   =  5
BATCH  =  4
HEADS  =  4
WIDTH  = 64

device = case ARGV.first?
         when "blas" then BLAS.default.as(Device)
         when "metal"
           {% if flag?(:darwin) && flag?(:aarch64) %}
             Metal.default.as(Device)
           {% else %}
             abort "Metal needs macOS on Apple Silicon"
           {% end %}
         when "cuda"
           {% if flag?(:cuda) %}
             abort "no CUDA GPU" unless CUDA.available?
             CUDA.default.as(Device)
           {% else %}
             abort "CUDA needs a build with -Dcuda"
           {% end %}
         else CPU.default.as(Device)
         end
window = ARGV[1]?.try(&.to_i)
lengths = ARGV.first?.in?("metal", "cuda") ? [256, 512, 1024, 2048] : [128, 256, 512]

# Returns a tensor of *shape* on *device*, with values in [-1, 1) from *seed*.
def random(device : Device, shape : Array(Int32), seed : Int32) : Tensor
  rng = Random.new(seed)
  Tensor.from(Array(Float32).new(shape.product) { rng.rand(-1f32...1f32) }, shape, device)
end

# Returns the median milliseconds of the block and the peak live bytes over its runs.
def measure(device : Device, & : -> Nil) : {Float64, Int64}
  WARMUP.times { yield }
  device.reset_peak
  times = Array.new(RUNS) do
    start = Time.instant
    yield
    (Time.instant - start).total_milliseconds
  end
  {times.sort[RUNS // 2], device.peak_live_bytes}
end

puts "#{device.class.name.split("::").last}: [#{BATCH}, #{HEADS}, T, #{WIDTH}] F32, causal#{window ? ", window #{window}" : ""}, median of #{RUNS}"
puts "band ops: #{device.fuses_band_attention?(WIDTH, WIDTH) ? "yes" : "no, both rows are the composite"}"
puts
puts "T|form|forward ms|forward and backward ms|peak MB"
puts "-|----|----------|-----------------------|-------"
lengths.each do |length|
  shape = [BATCH, HEADS, length, WIDTH]
  q, k, v = (1..3).map { |seed| random(device, shape, seed) }
  weights = random(device, shape, 4)
  mask = Tensor.causal_mask(length, length, device, window: window)
  scale = 1 / Math.sqrt(WIDTH)
  {"band", "composite"}.each do |form|
    attend = -> do
      if form == "band"
        Tensor.attention(q, k, v, scale: scale, causal: true, window: window)
      else
        Tensor.attention(q, k, v, scale: scale, mask: mask)
      end
    end
    forward, _ = measure(device) { attend.call.realize }
    both, peak = measure(device) do
      grads = Tensomite.grad((attend.call * weights).sum, [q, k, v])
      Tensor.realize(grads)
      GC.collect
    end
    puts "#{length}|#{form}|#{forward.round(2)}|#{both.round(2)}|#{(peak / 1e6).round(0)}"
  end
end
