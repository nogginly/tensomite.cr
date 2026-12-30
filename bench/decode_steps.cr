# Times each token decoded after a long prompt, to tell a stall in the first few
# from a slowdown of them all, with the buffer pool as the prompt leaves it and
# emptied after it, on a GPU:
#
#     crystal run --release bench/decode_steps.cr -- MODEL [PROMPT] [DECODE]
#     crystal run --release -Dcuda bench/decode_steps.cr -- MODEL [PROMPT] [DECODE]
#
# MODEL is a Llama-family, Gemma 4 or Muse Glimmer directory or GGUF file. The
# prompt is 4,096 tokens unless given, and 64 are decoded.
require "../src/tensomite"
require "./profile_load"
{% if flag?(:darwin) && flag?(:aarch64) %}
  require "../src/tensomite/metal"
{% end %}
{% if flag?(:cuda) %}
  require "../src/tensomite/cuda"
{% end %}

include Tensomite

class Tensomite::BufferPool(T)
  # Empties the pool, yielding the memory it held.
  def empty(& : T, Index ->) : Nil
    @free.each { |bytesize, shelf| shelf.items.each { |memory| yield memory, bytesize } }
    @free.clear
    @held = 0_i64
  end
end

{% if flag?(:darwin) && flag?(:aarch64) %}
  class Tensomite::Metal
    # Frees the memory in the pool.
    def empty_pool : Nil
      buffer_pool.empty { |mtl, _| release(mtl) }
    end

    # Returns the bytes this process has allocated on the GPU.
    def allocated : Int64
      ObjC.send(UInt64, @device, "currentAllocatedSize").to_i64
    end
  end
{% end %}
{% if flag?(:cuda) %}
  class Tensomite::CUDA
    # :ditto:
    def empty_pool : Nil
      buffer_pool.empty { |pointer, bytesize| free(pointer, bytesize) }
    end

    # Returns the bytes in live buffers and in the pool.
    def allocated : Int64
      live_bytes + buffer_pool.held
    end
  end
{% end %}

SHOWN = [1, 2, 3, 4, 8, 16, 32, 64, 128]

# Prints a row of ms: tokens SHOWN of *decode* after *length* others, the
# median of the later half, and GB allocated and in the pool at the start.
def row(model : M, device, name : String, length : Int32, decode : Int32, empty : Bool) : Nil forall M
  vocab = model.config.vocab
  cache = model.new_cache(length + decode)
  model.forward_last(Array.new(length) { |i| (i * 37) % vocab }, cache)
  GC.collect
  device.sync
  device.empty_pool if empty
  allocated, pooled = device.allocated / 1e9, device.buffer_pool.held / 1e9
  misses = device.buffer_pool.misses
  times = Array.new(decode) do |i|
    start = Time.instant
    model.forward([i % vocab], cache)
    (Time.instant - start).total_milliseconds
  end
  misses = device.buffer_pool.misses - misses
  later = times[decode // 2..].sort
  cells = SHOWN.select(&.<= decode).map { |token| times[token - 1].round(1) }
  puts "#{name}|#{cells.join('|')}|#{later[later.size // 2].round(1)}|#{(times.sum / decode).round(1)}|#{misses}|#{allocated.round(1)}|#{pooled.round(1)}"
  STDOUT.flush
end

def profile(model : M, device, length : Int32, decode : Int32) : Nil forall M
  shown = SHOWN.select(&.<= decode)
  puts "ms per token on #{device.name}"
  puts
  puts "after|#{shown.map { |token| "token #{token}" }.join('|')}|later median|mean|pool misses|GB allocated|GB pooled"
  puts "-----|#{shown.map { "---" }.join('|')}|---|---|---|---|---"
  row(model, device, "64", 64, decode, empty: false)
  2.times { row(model, device, length.to_s, length, decode, empty: false) }
  2.times { row(model, device, "#{length}, pool emptied", length, decode, empty: true) }
  row(model, device, "64 again", 64, decode, empty: false)
end

path = ARGV[0]? || abort "usage: decode_steps MODEL [PROMPT] [DECODE]"
length, decode = (ARGV[1]? || "4096").to_i, (ARGV[2]? || "64").to_i
{% if flag?(:darwin) && flag?(:aarch64) %}
  device = Metal.default
  ProfileBench.profile_model(path, 12, device, nil.as(DType?), length, decode)
{% elsif flag?(:cuda) %}
  device = CUDA.default
  ProfileBench.profile_model(path, 12, device, nil.as(DType?), length, decode)
{% else %}
  abort "bench/decode_steps.cr needs a GPU: macOS on Apple Silicon, or -Dcuda"
{% end %}
