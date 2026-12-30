# Breaks down where a model's time goes on CUDA, per decoded token or per
# prefill: GPT-2, a Llama-family model, Gemma 4 or Muse Glimmer, quantised or not.
#
#     crystal run --release -Dcuda bench/profile_decode_cuda.cr -- path/to/gpt2/model.safetensors [heads] [--prefill N]
#     crystal run --release -Dcuda bench/profile_decode_cuda.cr -- models/smollm2-135m-instruct-gguf/SmolLM2-135M-Instruct-Q4_0.gguf
#     crystal run --release -Dcuda bench/profile_decode_cuda.cr -- models/smollm2-1.7b-instruct --quantize Q4_0
#
# `--quantize TYPE` quantises the matrices and embeddings with tensomite's own
# quantiser after loading; `--dtype BF16` or `--dtype F16` loads the model in
# that dtype instead.
#
# Without `--prefill`: 32 decoded tokens, or `--decode N`, after a prompt of 64
# tokens, or `--prompt N`. With it: four prefills of N tokens, each into an empty cache.
# Each workload runs twice:
#
# 1. As normal: the wall time split into launching kernels, allocating, copying
#    to and from the host, waiting for the GPU, host ops, and everything else
#    (graph building and scheduling).
# 2. Per kernel: each op timed on the GPU alone between two events, which slows
#    the wall time but shows the GPU time per op. A prefill's ops are listed by
#    shape, first by op whatever the shape, then by op and shape.
#
# The GPU time of the second run, against the wall time of the first, shows how
# much of a token the GPU spends working, and how much waiting for the host.
require "../src/tensomite"
require "../src/tensomite/cuda"
require "./profile_load"

include Tensomite

path, heads, prefill, quantize = ProfileBench.arguments
prompt = ProfileBench.option("--prompt").try(&.to_i) || ProfileBench::PROMPT
decode = ProfileBench.option("--decode").try(&.to_i) || ProfileBench::DECODE

# Warms the model up, then profiles it as normal and per kernel, and prints the report.
def profile(model : M, cuda : CUDA, prefill : Int32?, prompt : Int32, decode : Int32) : Nil forall M
  runs = prefill ? ProfileBench::PREFILLS : decode
  unit = prefill ? "prefill of #{prefill} tokens" : "decoded token after #{prompt}"
  ProfileBench.run(model, prefill, prompt, decode) { }
  normal = CUDA::Profile.new
  wall = ProfileBench.run(model, prefill, prompt, decode) { |measuring| cuda.profile = measuring ? normal : nil }
  timed = CUDA::Profile.new(per_kernel: true, shapes: true)
  ProfileBench.run(model, prefill, prompt, decode) { |measuring| cuda.profile = measuring ? timed : nil }
  CUDA::Profile.report(STDOUT, cuda.name, unit, runs, wall, normal, timed)
  puts "\nprefill tokens/s: #{(prefill * runs / wall).round(1)}" if prefill
end

abort "no CUDA GPU" unless CUDA.available?
cuda = CUDA.default
ProfileBench.profile_model(path, heads, cuda, quantize, prefill, prompt, decode)
