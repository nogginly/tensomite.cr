# Times the first prefills of a model after it loads on CUDA, one by one:
#
#     crystal run --release -Dcuda bench/first_prefills_cuda.cr -- PATH --prefill 512
require "../src/tensomite"
require "../src/tensomite/cuda"
require "./profile_load"

include Tensomite

def profile(model : M, cuda : CUDA, prefill : Int32) : Nil forall M
  prompt = Array.new(prefill) { |i| (i * 37) % model.config.vocab }
  puts "Prefills of #{prefill} tokens, in order (#{cuda.name}):"
  puts
  puts "prefill|ms|waiting for the GPU|allocating|buffers not from the pool"
  puts "-------|--|-------------------|----------|-------------------------"
  16.times do |i|
    cuda.profile = profile = CUDA::Profile.new
    began = Time.instant
    model.forward_last(prompt, model.new_cache(prefill))
    wall = (Time.instant - began).total_seconds
    puts "#{i + 1}|%.1f|%.1f|%.1f|#{profile.pool_misses}" % {wall * 1e3, profile.wait * 1e3, profile.alloc * 1e3}
  end
end

abort "no CUDA GPU" unless CUDA.available?
path, heads, prefill, quantize = ProfileBench.arguments
prefill || abort ProfileBench::USAGE
cuda = CUDA.default
ProfileBench.profile_model(path, heads, cuda, quantize, prefill)
