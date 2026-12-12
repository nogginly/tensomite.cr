# Loads a pretrained model and continues a prompt, greedily and then sampled,
# printing the sampled text as it is generated. Pass a GPT-2 directory (with
# model.safetensors, vocab.json, merges.txt) or a Llama-family directory or GGUF
# file, and optionally a device: cpu or blas (the default).
#
#     lib/tensomite/scripts/fetch_gpt2.sh models/gpt2
#     crystal run --release example.cr -- models/gpt2 "The meaning of life is"
#
# In a project that depends on the tensomite shard, the requires below find it
# in `lib/tensomite`. To run this file inside the tensomite repository, copy it
# to the repository root and change the requires to "./src/tensomite" and
# "./src/tensomite/blas".
require "tensomite"
require "tensomite/blas"

include Tensomite

# Prints *model*'s greedy continuation of *prompt*, then streams a sampled one.
def continue(model, bpe : BPE, prompt : String, stop : Array(Int32))
  ids = bpe.encode(prompt, special: false)
  puts "greedy: #{prompt}#{bpe.decode(model.generate(ids, 24, stop: stop))}"

  # A token can end partway through a character, so bytes wait until they decode.
  print "sampled: #{prompt}"
  pending = IO::Memory.new
  model.generate(ids, 40, Sampler.new(temperature: 0.8, top_k: 40, seed: 1), stop) do |token|
    pending.write(bpe.decode_bytes([token]))
    text = String.new(pending.to_slice)
    next unless text.valid_encoding?
    print text
    pending.clear
  end
  puts
end

path = ARGV[0]? || abort "usage: example MODEL [PROMPT] [cpu|blas]"
prompt = ARGV[1]? || "Once upon a time"
device = case ARGV[2]? || "blas"
         when "cpu"  then CPU.default
         when "blas" then BLAS.default
         else             abort "unknown device #{ARGV[2]}"
         end

if path.ends_with?(".gguf")
  file = GGUF.open(path)
  bpe = BPE.from_gguf(file)
  continue(Llama.load(file, device), bpe, prompt, [bpe.id?("<|im_end|>"), bpe.id?("<|endoftext|>")].compact)
elsif File.exists?(File.join(path, "tokenizer.json"))
  bpe = BPE.from_json(File.join(path, "tokenizer.json"))
  continue(Llama.load(path, device), bpe, prompt, [bpe.id?("<|im_end|>"), bpe.id?("<|endoftext|>")].compact)
else
  config = File.join(path, "config.json")
  heads = File.exists?(config) ? JSON.parse(File.read(config))["n_head"].as_i : 12
  bpe = BPE.from_files(File.join(path, "vocab.json"), File.join(path, "merges.txt"))
  continue(GPT2.load(File.join(path, "model.safetensors"), heads: heads, device: device), bpe, prompt, [bpe.id?("<|endoftext|>")].compact)
end
