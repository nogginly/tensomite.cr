# Times causal attention, forward and backward, as band ops (`Tensor.attention`
# with `causal: true`), as FlashAttention-2 (`form: :flash`) and as the
# composite under a causal mask, at growing lengths, with each one's peak
# device memory: what fused training attention (G-07, #163) saves, op by op.
# Band and flash ops run where the device fuses them; elsewhere band rows are
# the composite and flash rows the band.
#
#     crystal run --release bench/band_attention.cr                 # CPU
#     crystal run --release bench/band_attention.cr -- metal
#     crystal run --release -Dcuda bench/band_attention.cr -- cuda
#     crystal run --release -Dcuda bench/band_attention.cr -- cuda 1024   # with a window
#     crystal run --release bench/band_attention.cr -- metal --profile 2048
#
# With `--profile T`, on Metal or CUDA, it runs each form's forward and
# backward pass once at length T and prints the GPU milliseconds of each op.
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
profile_at = ARGV.index("--profile").try { |i| ARGV[i + 1].to_i }
window = ARGV[1]?.try { |arg| arg.starts_with?("--") ? nil : arg.to_i }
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

FORMS = {"band", "flash", "composite"}

# Returns the attention of *q*, *k* and *v* as band ops, flash or the composite.
def attend(form : String, q : Tensor, k : Tensor, v : Tensor, mask : Tensor, window : Int32?) : Tensor
  scale = 1 / Math.sqrt(WIDTH)
  case form
  when "band"  then Tensor.attention(q, k, v, scale: scale, causal: true, window: window)
  when "flash" then Tensor.attention(q, k, v, scale: scale, causal: true, window: window, form: :flash)
  else              Tensor.attention(q, k, v, scale: scale, mask: mask)
  end
end

# Prints each op's GPU milliseconds for one forward and backward pass of each
# form at *length*, from the device's per-kernel profile.
def profile(device : Device, length : Int32, window : Int32?) : Nil
  shape = [BATCH, HEADS, length, WIDTH]
  q, k, v = (1..3).map { |seed| random(device, shape, seed) }
  weights = random(device, shape, 4)
  mask = Tensor.causal_mask(length, length, device, window: window).realize
  FORMS.each do |form|
    pass = -> do
      output = attend(form, q, k, v, mask, window)
      Tensor.realize([output] + Tensomite.grad((output * weights).sum, [q, k, v]))
    end
    pass.call
    kernels = profiled(device) { pass.call }
    puts
    puts "#{form}, T = #{length}: #{(kernels.sum { |_, (_, seconds)| seconds } * 1000).round(2)} ms"
    puts
    puts "op|count|ms"
    puts "--|-----|--"
    kernels.to_a.sort_by! { |_, (_, seconds)| -seconds }.each do |name, (count, seconds)|
      puts "#{name}|#{count}|#{(seconds * 1000).round(3)}"
    end
  end
end

# Returns the count and GPU seconds of each op run by the block.
def profiled(device : Device, & : -> Nil) : Hash(String, {Int32, Float64})
  {% if flag?(:darwin) && flag?(:aarch64) %}
    if device.is_a?(Metal)
      device.profile = Metal::Profile.new(per_kernel: true)
      yield
      return device.profile.not_nil!.kernels.tap { device.profile = nil }
    end
  {% end %}
  {% if flag?(:cuda) %}
    if device.is_a?(CUDA)
      device.profile = CUDA::Profile.new(per_kernel: true)
      yield
      return device.profile.not_nil!.kernels.tap { device.profile = nil }
    end
  {% end %}
  abort "--profile needs Metal or CUDA"
end

puts "#{device.class.name.split("::").last}: [#{BATCH}, #{HEADS}, T, #{WIDTH}] F32, causal#{window ? ", window #{window}" : ""}, median of #{RUNS}"
puts "band ops: #{device.fuses_band_attention?(WIDTH, WIDTH) ? "yes" : "no, band rows are the composite"}"
puts "flash op: #{device.fuses_flash_attention?(WIDTH, WIDTH) ? "yes" : "no, flash rows are the band's"}"
puts
if profile_at
  profile(device, profile_at, window)
  exit
end
puts "T|form|forward ms|forward and backward ms|peak MB"
puts "-|----|----------|-----------------------|-------"
lengths.each do |length|
  shape = [BATCH, HEADS, length, WIDTH]
  q, k, v = (1..3).map { |seed| random(device, shape, seed) }
  weights = random(device, shape, 4)
  mask = Tensor.causal_mask(length, length, device, window: window).realize
  FORMS.each do |form|
    forward, _ = measure(device) { attend(form, q, k, v, mask, window).realize }
    both, peak = measure(device) do
      grads = Tensomite.grad((attend(form, q, k, v, mask, window) * weights).sum, [q, k, v])
      Tensor.realize(grads)
      GC.collect
    end
    puts "#{length}|#{form}|#{forward.round(2)}|#{both.round(2)}|#{(peak / 1e6).round(0)}"
  end
end
