# Compares a model loaded in F32, BF16 and F16 on one device: the bytes its
# weights take, how far its logits over a passage stray from F32's (the mean
# KL divergence from F32's distributions, and how often the top token agrees),
# and its prefill and decode speed.
#
#     crystal run --release bench/half_models.cr -- blas models/gpt2
#     crystal run --release bench/half_models.cr -- metal models/smollm2-135m-instruct
#     crystal run --release -Dcuda bench/half_models.cr -- cuda models/gpt2
#
# The directory holds a Hugging Face model: GPT-2 (`vocab.json`, `merges.txt`)
# or a Llama-family model (`config.json` with `"model_type": "llama"`,
# `tokenizer.json`), each with `model.safetensors`.
require "json"
require "../src/tensomite"
require "../src/tensomite/blas"
{% if flag?(:darwin) && flag?(:aarch64) %}
  require "../src/tensomite/metal"
{% end %}
{% if flag?(:cuda) %}
  require "../src/tensomite/cuda"
{% end %}

include Tensomite

PASSAGE = "The river rose all night, and by morning the low road to the mill was under water. " \
          "The miller's daughter walked the long way round, over the hill, carrying the ledger her father had left on the table. " \
          "At the top she stopped to look back at the village, where smoke from a dozen chimneys leaned east in the wind."
DECODE = 32
RUNS   =  5

devices = {"cpu" => -> { CPU.default.as(Device) }, "blas" => -> { BLAS.default.as(Device) }}
{% if flag?(:darwin) && flag?(:aarch64) %}
  devices["metal"] = -> { Metal.default.as(Device) }
{% end %}
{% if flag?(:cuda) %}
  devices["cuda"] = -> { CUDA.default.as(Device) }
{% end %}
usage = "usage: bench/half_models.cr [#{devices.keys.join("|")}] MODEL_DIR"
device = devices[ARGV[0]? || ""]?.try(&.call) || abort usage
dir = ARGV[1]? || abort usage

config = File.join(dir, "config.json")
json = File.exists?(config) ? JSON.parse(File.read(config)) : nil
llama = json.try(&.["model_type"]?).try(&.as_s) == "llama"
tokenizer = llama ? BPE.from_json(File.join(dir, "tokenizer.json")) : BPE.from_files(File.join(dir, "vocab.json"), File.join(dir, "merges.txt"))
ids = tokenizer.encode(PASSAGE)
heads = json.try(&.["n_head"]?).try(&.as_i) || 12

# Returns the model in *dtype*.
load = ->(dtype : DType) do
  if llama
    Llama.load(dir, device, dtype).as(Generative)
  else
    GPT2.load(File.join(dir, "model.safetensors"), heads, device, dtype).as(Generative)
  end
end

# Returns the median seconds of *runs* calls of *work*, after one to warm up.
def median(runs : Int32, &work : -> Float64) : Float64
  work.call
  Array.new(runs) { work.call }.sort[runs // 2]
end

# Returns each row of *logits* as probabilities, in Float64.
def distributions(logits : Array(Float32), vocab : Int32) : Array(Array(Float64))
  logits.each_slice(vocab).map do |row|
    top = row.max.to_f64
    weights = row.map { |value| Math.exp(value.to_f64 - top) }
    total = weights.sum
    weights.map { |weight| weight / total }
  end.to_a
end

puts "#{File.basename(dir)} on #{ARGV[0]}, #{ids.size} tokens of text"
puts
puts "dtype|weights MB|mean KL from F32|top-1 agrees|prefill ms|decode tokens/s"
puts "-----|---|---|---|---|---"
reference = nil.as(Array(Array(Float64))?)
[DType::F32, DType::BF16, DType::F16].each do |dtype|
  model = load.call(dtype)
  bytes = model.as(Module).params.sum(0_i64) { |param| param.value.dtype.bytes_for(param.value.size).to_i64 }
  logits = model.forward(ids, model.new_cache)
  vocab = logits.shape[-1]
  probabilities = distributions(logits.to_a(Float32), vocab)
  reference ||= probabilities
  kl = probabilities.zip(reference).sum { |(q, p)| p.zip(q).sum { |(a, b)| a > 0 ? a * (Math.log(a) - Math.log(Math.max(b, 1e-300))) : 0.0 } } / probabilities.size
  agrees = probabilities.zip(reference).count { |(q, p)| q.index!(q.max) == p.index!(p.max) }
  prefill = median(RUNS) do
    start = Time.instant
    model.forward(ids, model.new_cache)
    (Time.instant - start).total_seconds
  end
  GC.collect
  decode = median(RUNS) do
    cache = model.new_cache
    model.forward(ids, cache)
    start = Time.instant
    DECODE.times { |i| model.forward([i], cache) }
    (Time.instant - start).total_seconds
  end
  puts "%s|%.0f|%.5f|%d of %d|%.1f|%.1f" % {dtype, bytes / 1e6, kl, agrees, probabilities.size, prefill * 1000, DECODE / decode}
end
