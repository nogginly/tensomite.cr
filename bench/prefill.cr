# Times a long prompt's prefill (`Generative#forward_last`) in pieces of several
# sizes (`#prefill_rows`), with each one's peak of live memory beyond the model
# and its cache, on a Llama-family GGUF file or directory:
#
#     crystal run --release bench/prefill.cr -- MODEL                       # BLAS, 4096 tokens
#     crystal run --release bench/prefill.cr -- MODEL metal 4096
#     crystal run --release -Dcuda bench/prefill.cr -- MODEL cuda 16384
require "../src/tensomite"
require "../src/tensomite/blas"
{% if flag?(:darwin) && flag?(:aarch64) %}
  require "../src/tensomite/metal"
{% end %}
{% if flag?(:cuda) %}
  require "../src/tensomite/cuda"
{% end %}
include Tensomite

path = ARGV[0]? || abort "usage: prefill MODEL [blas|metal|cuda] [TOKENS]"
tokens = (ARGV[2]? || "4096").to_i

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

model = Llama.load(path, device)
prompt = Array.new(tokens) { |i| (i * 7919 + 1000) % model.config.vocab }
cache = model.new_cache(tokens)
model.forward_last(prompt.first(64), cache)
GC.collect
held = device.live_bytes

puts "#{File.basename(path)}, #{tokens} tokens on #{device.class}"
puts "rows  seconds  tokens/s  peak MiB"
[1024, 512, 256, 128].each do |rows|
  model.prefill_rows = rows
  cache.reset
  device.reset_peak
  start = Time.instant
  model.forward_last(prompt, cache).to_a(Float32)
  seconds = (Time.instant - start).total_seconds
  puts "%4d  %7.2f  %8.0f  %8d" % [rows, seconds, tokens / seconds, (device.peak_live_bytes - held) >> 20]
end
