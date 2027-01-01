# Measures what coarser activations cost a quantised model's predictions: one
# scale to 128 activations or to 256, as ggml's CPU code has for Q4_K, against
# the library's one to 32:
#
#     scripts/fetch_shakespeare.sh
#     crystal run --release -Dcuda bench/coarse_activations.cr -- --model MODEL.gguf
#     crystal run --release bench/coarse_activations.cr -- --model models/qwen3 --quantize Q4_0 --float
#
# The text is cut into windows, each run from position 0 each way. The products
# are the library's: only the pass that quantises their activations changes, to
# give four or eight neighbouring groups of 32 the same scale.
#
# - "nats/token" is the cross-entropy of the text's own next tokens, and
#   "top token right" how often the likeliest token is the text's.
# - "KL" is the mean divergence of a way's predictions from the reference's: the
#   unquantised model's with `--float`, which loads it too, or else those with
#   the library's activations.
#
# The model is a Llama-family directory or GGUF file, or a Muse Glimmer GGUF
# file, whose widths are multiples of 256. It runs on CUDA when built for it, or
# else on the host.
require "option_parser"
require "../src/tensomite"
require "../src/tensomite/blas"
{% if flag?(:cuda) %}
  require "../src/tensomite/cuda"
{% end %}
require "./profile_load"

include Tensomite

module Coarse
  # How many activations share a scale: 32, 128 or 256.
  class_property values = 32

  KERNEL = <<-CUDA

    // As quantize_rows_q8_f32, with one scale to each SHARED values.
    extern "C" __global__ void quantize_rows_SHARED(const float* x, float* scales, float* sums, signed char* qs,
                                                    View vx, unsigned int blocks) {
        unsigned int t = thread_index(), i = t / 8, first = t * 4 / SHARED * SHARED;
        if (i >= blocks) return;
        float amax = 0.0f;
        for (unsigned int j = 0; j < SHARED; j++) amax = fmaxf(amax, fabsf(x[offset_of(vx, first + j)]));
        float d = amax / 127.0f, id = d == 0.0f ? 0.0f : 1.0f / d;
        for (unsigned int j = t * 4; j < t * 4 + 4; j++) qs[j] = (signed char)int(roundf(x[offset_of(vx, j)] * id));
        if (t % 8 != 0) return;
        int total = 0;
        for (unsigned int j = i * 32; j < i * 32 + 32; j++) total += int(roundf(x[offset_of(vx, j)] * id));
        scales[i] = round_to_half(d);
        sums[i] = round_to_half(float(total) * d);
    }
    CUDA
end

module Tensomite
  module Quant
    private def fast_quantize(x : Float32*, scales : Slice(Float32), sums : Slice(Float32), totals : Slice(Int32), qs : Slice(Int8), with_sums : Bool) : Nil
      shared = Coarse.values
      return previous_def if shared == 32
      raise "#{qs.size} activations are no multiple of 256" unless qs.size % 256 == 0
      values = Slice.new(x, qs.size)
      scales.size.times do |block|
        d = values[block * 32 // shared * shared, shared].max_of(&.abs) / 127.0_f32
        id = d == 0 ? 0.0_f32 : 1.0_f32 / d
        (block * 32...block * 32 + 32).each { |j| qs[j] = (values[j] * id).round(:ties_away).to_i8! }
        totals[block] = qs[block * 32, 32].sum(0, &.to_i32)
        scales[block] = F16.new(d).to_f32
        sums[block] = F16.new(totals[block].to_f32 * d).to_f32 if with_sums
      end
    end
  end

  {% if flag?(:cuda) %}
    class CUDA
      def self.compile(source : String, arch : Int32, name : String = "kernels.cu") : String
        previous_def(name == "kernels.cu" ? source + {128, 256}.join { |values| Coarse::KERNEL.gsub("SHARED", values) } : source, arch, name)
      end

      class Kernels
        def [](name : String) : Void*
          previous_def(Coarse.values != 32 && name == "quantize_rows_q8_f32" ? "quantize_rows_#{Coarse.values}" : name)
        end
      end
    end
  {% end %}
end

# The scores of one way of computing, a value to each window.
class Scores
  getter losses = [] of Float64, right = [] of Float64, divergences = [] of Float64

  # Adds the window whose next tokens are *targets*, with predictions *log_q*.
  def add(log_q : Tensor, targets : Tensor, reference : Tensor) : Nil
    picked, best = log_q.pick(targets).to_a(Float32), log_q.max(-1).to_a(Float32)
    losses << -picked.sum(0.0, &.to_f) / picked.size
    right << picked.zip(best).count { |value, top| value == top } / picked.size
    divergences << (reference.exp * (reference - log_q)).sum(-1).mean.to_a(Float32)[0].to_f
  end

  def row : String
    "%.4f|%.2f%%|%.5f" % {mean(losses), mean(right) * 100, mean(divergences)}
  end

  # Returns the mean of *other*'s losses less these, and its standard error
  # over the windows.
  def worse(other : Scores) : {Float64, Float64}
    gaps = other.losses.zip(losses).map { |theirs, mine| theirs - mine }
    spread = gaps.sum { |gap| (gap - mean(gaps)) ** 2 } / (gaps.size - 1)
    {mean(gaps), Math.sqrt(spread / gaps.size)}
  end

  private def mean(values : Array(Float64)) : Float64
    values.sum / values.size
  end
end

def compare(model : M, float : M?, tokens : Array(Int32), start : Int32?, context : Int32, windows : Int32, device : Device) : Nil forall M
  scores = {32 => Scores.new, 128 => Scores.new, 256 => Scores.new}
  windows.times do |window|
    text = tokens[window * context, context]
    inputs = Tensor.from((start ? [start] + text : text)[0...-1], [1, start ? context : context - 1], device)
    targets = Tensor.from(start ? text : text[1..], [inputs.size], device)
    ways = scores.keys.map do |values|
      Coarse.values = values
      model.call(inputs).log_softmax.realize
    end
    Coarse.values = 32
    reference = float ? float.call(inputs).log_softmax.realize : ways[0]
    scores.values.zip(ways) { |score, log_q| score.add(log_q, targets, reference) }
    GC.collect
  end
  puts "#{windows} windows of #{context} tokens; KL from #{float ? "the unquantised model" : "one scale to 32"}"
  puts
  puts "one scale to|nats/token|top token right|KL|worse by, nats/token|standard error"
  puts "------------|----------|---------------|--|--------------------|--------------"
  scores.each do |values, score|
    puts "#{values}|#{score.row}|#{scores[32].worse(score).join('|', &.format(decimal_places: 4))}"
  end
end

model_path, text_path = nil.as(String?), "data/shakespeare/input.txt"
context, windows, float = 512, 32, false
quantize = nil.as(DType?)
OptionParser.parse do |parser|
  parser.banner = "Usage: coarse_activations --model PATH [options]"
  parser.on("--model PATH", "Llama-family directory or GGUF file, or Muse Glimmer GGUF file") { |path| model_path = path }
  parser.on("--text FILE", "Text to measure on (#{text_path})") { |path| text_path = path }
  parser.on("--context N", "Tokens per window (#{context})") { |value| context = value.to_i }
  parser.on("--windows N", "Windows to measure (#{windows})") { |value| windows = value.to_i }
  parser.on("--quantize TYPE", "Quantise to Q8_0, Q4_0 or Q4_1 first") { |value| quantize = DType.parse(value) }
  parser.on("--float", "Measure KL from the model before `--quantize`") { float = true }
end

path = model_path
abort "--model is needed" unless path
device = {% if flag?(:cuda) %} CUDA.default {% else %} BLAS.default {% end %}
start = nil.as(Int32?)
if path.ends_with?(".gguf")
  file = GGUF.open(path)
  bpe = BPE.from_gguf(file)
  start = file.metadata["tokenizer.ggml.bos_token_id"]?.try(&.as_i) if file.metadata["tokenizer.ggml.add_bos_token"]?.try(&.raw) == true
else
  bpe = BPE.from_json(File.join(path, "tokenizer.json"))
end
tokens = bpe.encode(File.read(text_path), special: false)
abort "#{text_path} has only #{tokens.size} tokens" if tokens.size < windows * context

macro compare_as(type)
  model = {{ type }}.load(path, device)
  reference = {{ type }}.load(path, device) if float
  if dtype = quantize
    model.quantize(dtype, embeddings: true)
  end
  compare(model, reference, tokens, start, context, windows, device)
end

if ProfileBench.family(path) == "muse"
  compare_as MuseGlimmer
else
  compare_as Llama
end
