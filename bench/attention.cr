# Times training steps of a small, randomly initialised GPT-2 at growing
# contexts and reports each one's peak device memory: the baseline for fused
# training attention (G-07, #163), whose aim is memory that grows with the
# context, not with its square. Run it before and after, on the same device.
#
#     crystal run --release bench/attention.cr -- blas
#     crystal run --release bench/attention.cr -- metal
#     crystal run --release -Dcuda bench/attention.cr -- cuda
#     crystal run --release bench/attention.cr -- cuda 4 256,512,1024   # batch, contexts
#     crystal run --release bench/attention.cr -- metal --band         # band attention
#     crystal run --release bench/attention.cr -- metal --flash        # FlashAttention-2
#
# Each context runs WARMUP steps, then RUNS; the table gives the median step,
# tokens a second, the peak of live device bytes over the timed steps
# (`Device#peak_live_bytes`), and the attention weights the composite keeps for
# the backward pass, `layers × batch × heads × context²` floats.
require "../src/tensomite"
require "../src/tensomite/blas"
{% if flag?(:darwin) && flag?(:aarch64) %}
  require "../src/tensomite/metal"
{% end %}
{% if flag?(:cuda) %}
  require "../src/tensomite/cuda"
{% end %}

include Tensomite

WARMUP =    2
RUNS   =    5
LAYERS =    4
HEADS  =    4
WIDTH  =  256
VOCAB  = 8192

form = ARGV.delete("--flash") ? AttentionForm::Flash : ARGV.delete("--band") ? AttentionForm::Band : AttentionForm::Composite
device = case ARGV.first?
         when "cpu" then CPU.default.as(Device)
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
         else BLAS.default.as(Device)
         end
batch = (ARGV[1]? || "4").to_i
contexts = (ARGV[2]? || "256,512,1024,2048").split(",").map(&.to_i)

config = GPT2::Config.new(LAYERS, HEADS, WIDTH, contexts.max, VOCAB)
model = GPT2.new(config, Builder.new(device: device, rng: Random.new(1), attention_form: form))
optimizer = AdamW.new(model.params, lr: 1e-4)
rng = Random.new(2)

puts "#{device.class.name.split("::").last}: GPT-2 of #{LAYERS} layers, #{HEADS} heads, width #{WIDTH}, vocabulary #{VOCAB}; batch #{batch}; #{model.attention_form.to_s.downcase} attention; median of #{RUNS} steps"
puts
puts "context|ms a step|tokens/s|peak GB|weights kept GB"
puts "-------|---------|--------|-------|---------------"
contexts.each do |context|
  step = -> do
    ids = Tensor.from(Array.new(batch * context) { rng.rand(VOCAB) }, [batch, context], device)
    targets = Tensor.from(Array.new(batch * context) { rng.rand(VOCAB) }, [batch * context], device)
    optimizer.step(model.call(ids).cross_entropy(targets))
    GC.collect
  end
  WARMUP.times { step.call }
  device.reset_peak
  times = Array.new(RUNS) do
    started = Time.instant
    step.call
    (Time.instant - started).total_milliseconds
  end
  ms = times.sort[RUNS // 2]
  kept = form.composite? ? LAYERS.to_i64 * batch * HEADS * context * context * 4 : 0_i64
  puts "#{context}|#{ms.round(1)}|#{(batch * context / (ms / 1000)).round(0)}|#{(device.peak_live_bytes / 1e9).round(2)}|#{(kept / 1e9).round(2)}"
end
