# Prints a SHA-256 digest of a model's logits on each device: a prefill of up to
# 64 tokens, then 8 tokens decoded one at a time. Two builds that print the same
# digests compute the same bits. The model is GPT-2's safetensors file, or a
# Llama-family model's directory, loaded in `--dtype` (F32 by default).
#
#     crystal run --release bench/gpt2_digest.cr -- path/to/model.safetensors [heads]
#     crystal run --release bench/gpt2_digest.cr -- models/smollm2-135m-instruct --dtype BF16
#
# Built with `-Dcuda`, it adds CUDA.
require "digest/sha256"
require "../src/tensomite"
require "../src/tensomite/blas"
{% if flag?(:darwin) && flag?(:aarch64) %}
  require "../src/tensomite/metal"
{% end %}
{% if flag?(:cuda) %}
  require "../src/tensomite/cuda"
{% end %}

include Tensomite

args = ARGV.dup
dtype = DType::F32
if at = args.index("--dtype")
  dtype = DType.parse(args[at + 1]? || abort "--dtype needs a value")
  args.delete_at(at, 2)
end
path = args[0]? || abort "usage: bench/gpt2_digest.cr MODEL.safetensors [HEADS] | LLAMA_DIR [--dtype TYPE]"
heads = (args[1]? || "12").to_i
llama = File.directory?(path)

devices = [{"CPU", CPU.default.as(Device)}, {"BLAS", BLAS.default.as(Device)}]
{% if flag?(:darwin) && flag?(:aarch64) %}
  devices << {"Metal", Metal.default.as(Device)} if Metal.available?
{% end %}
{% if flag?(:cuda) %}
  devices << {"CUDA", CUDA.default.as(Device)} if CUDA.available?
{% end %}

# Returns the digest of *model*'s logits over the prefill and decoded tokens.
def logits_digest(model : GPT2 | Llama) : String
  prompt = Array.new(Math.min(64, model.config.context - 8)) { |i| (i * 37) % model.config.vocab }
  cache = model.new_cache
  digest = Digest::SHA256.new
  logits = model.forward(prompt, cache)
  8.times do |i|
    values = logits.to_a(Float32)
    digest.update(Slice.new(values.to_unsafe.as(UInt8*), values.size * 4))
    logits = model.forward([(i * 101) % model.config.vocab], cache)
  end
  digest.hexfinal
end

devices.each do |label, device|
  digest = llama ? logits_digest(Llama.load(path, device, dtype)) : logits_digest(GPT2.load(path, heads, device).to(dtype))
  puts "#{label}: #{digest}"
end
