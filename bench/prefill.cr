# Times a long prompt's prefill (`Generative#forward_last`) in pieces of several
# sizes (`#prefill_rows`), with each one's peak of live memory beyond the model
# and its cache, then 32 tokens decoded after it, on a Llama-family, Gemma 4 or Muse Glimmer
# GGUF file, or a Llama-family directory. `whole` has every layer's cache hold
# every position, where a layer with a window otherwise holds only the latest:
#
#     crystal run --release bench/prefill.cr -- MODEL                       # BLAS, 4096 tokens
#     crystal run --release bench/prefill.cr -- MODEL metal 4096
#     crystal run --release -Dcuda bench/prefill.cr -- MODEL cuda 16384 whole
require "../src/tensomite"
require "../src/tensomite/blas"
{% if flag?(:darwin) && flag?(:aarch64) %}
  require "../src/tensomite/metal"
{% end %}
{% if flag?(:cuda) %}
  require "../src/tensomite/cuda"
{% end %}
include Tensomite

path = ARGV[0]? || abort "usage: prefill MODEL [blas|metal|cuda] [TOKENS] [whole]"
tokens = (ARGV[2]? || "4096").to_i
whole = ARGV[3]? == "whole"

device = case kind = ARGV[1]? || "blas"
         when "blas" then BLAS.default.as(Device)
         when "metal"
           {% if flag?(:darwin) && flag?(:aarch64) %}
             Metal.default.as(Device)
           {% else %}
             abort "Metal needs macOS on Apple Silicon"
           {% end %}
         when "cuda"
           {% if flag?(:cuda) %}
             CUDA.default.as(Device)
           {% else %}
             abort "CUDA needs -Dcuda"
           {% end %}
         else abort "unknown device #{kind}"
         end

DECODED = 32

# Runs the bench on *model*, named *name*, with a prompt of *tokens* tokens.
def bench(model, name : String, tokens : Int32, whole : Bool, device : Device) : Nil
  prompt = Array.new(tokens) { |i| (i * 7919 + 1000) % model.config.vocab }
  model.forward_last(prompt.first(64), model.new_cache(64))
  GC.collect
  weights = device.live_bytes
  cache = model.new_cache(tokens + DECODED, whole: whole)
  model.forward_last(prompt.first(64), cache)
  held = device.live_bytes

  puts "#{name}, #{tokens} tokens on #{device.class}, a cache of #{(held - weights) >> 20} MiB"
  puts "rows  seconds  tokens/s  peak MiB  decoded/s"
  [1024, 512, 256, 128].each do |rows|
    model.prefill_rows = rows
    cache.reset
    device.reset_peak
    start = Time.instant
    model.forward_last(prompt, cache).to_a(Float32)
    seconds = (Time.instant - start).total_seconds
    peak = (device.peak_live_bytes - held) >> 20
    start = Time.instant
    DECODED.times { |i| model.forward_last([prompt[i]], cache).to_a(Float32) }
    puts "%4d  %7.2f  %8.0f  %8d  %9.1f" % [rows, seconds, tokens / seconds, peak, DECODED / (Time.instant - start).total_seconds]
  end
end

name = File.basename(path)
case path.ends_with?(".gguf") && GGUF.open(path).metadata["general.architecture"]?.try(&.as_s)
when "gemma4"       then bench(Gemma.load(path, device), name, tokens, whole, device)
when "muse-glimmer" then bench(MuseGlimmer.load(path, device), name, tokens, whole, device)
else                     bench(Llama.load(path, device), name, tokens, whole, device)
end
