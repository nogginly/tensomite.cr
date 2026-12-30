require "./spec_helper"
require "json"

private def logits_fixture : {Array(Int32), Array(Array(Float32))}
  json = JSON.parse(File.read("#{__DIR__}/fixtures/tiny_llama/logits.json"))
  {json["prompt_ids"].as_a.map(&.as_i), json["logits"].as_a.map(&.as_a.map(&.as_f.to_f32))}
end

# Writes a copy of the GGUF file at *path* with *metadata* in place of its own,
# and yields it opened.
private def with_metadata(path : String, metadata : Hash(String, JSON::Any), &)
  source = GGUF.open(path)
  copy = File.tempname("tensomite", ".gguf")
  GGUF.write(copy, source.names.to_h { |name| {name, source[name]} }, metadata)
  yield GGUF.open(copy)
ensure
  File.delete?(copy) if copy
end

# Returns *metadata*, a Llama's, as a Ministral 3's: the same values under
# `mistral3`'s keys.
private def as_mistral3(metadata : Hash(String, JSON::Any)) : Hash(String, JSON::Any)
  metadata.transform_keys(&.sub(/^llama\./, "mistral3."))
    .merge({"general.architecture" => JSON::Any.new("mistral3")})
end

describe GGUF do
  dir = "#{__DIR__}/fixtures/tiny_llama"
  file = GGUF.open("#{dir}/model.gguf")

  it "reads metadata and tensor shapes, outermost first" do
    file.metadata["general.architecture"].should eq "llama"
    file.metadata["llama.block_count"].as_i.should eq 2
    file.metadata["llama.rope.freq_base"].as_f.should eq 10_000.0
    file.metadata["tokenizer.ggml.tokens"].as_a.size.should eq 400
    file.entries["token_embd.weight"].shape.should eq [400, 32]
    file.entries["blk.0.attn_k.weight"].shape.should eq [16, 32]
    file.entries["blk.0.attn_k.weight"].kind.should eq GGUF::Kind::F32
  end

  it "reads tensors on every device, F16 as F16" do
    safetensors = SafeTensors.open("#{dir}/model.safetensors")
    half = GGUF.open("#{dir}/model-f16.gguf")
    expected = safetensors["model.layers.0.self_attn.v_proj.weight"].to_a(Float32)
    DEVICES.each do |device|
      file["blk.0.attn_v.weight", device].to_a(Float32).should eq expected
      value = half["blk.0.attn_v.weight", device]
      value.dtype.should eq DType::F16
      value.to(DType::F32).to_a(Float32).should eq expected.map { |element| F16.new(element).to_f32 }
    end
  end

  it "rejects files that are not GGUF" do
    expect_raises(Error, /not a GGUF/) { GGUF.open("#{dir}/model.safetensors") }
  end
end

describe "BPE.from_gguf" do
  it "encodes as the tokenizer.json it was written from" do
    from_json = BPE.from_json("#{__DIR__}/fixtures/tokenizer/tokenizer.json")
    from_gguf = BPE.from_gguf(GGUF.open("#{__DIR__}/fixtures/tiny_llama/model.gguf"))
    from_gguf.specials.should eq from_json.specials
    JSON.parse(File.read("#{__DIR__}/fixtures/tokenizer/expected.json"))["texts"].as_a.each do |text|
      from_gguf.encode(text.as_s).should eq from_json.encode(text.as_s)
    end
  end

  {"tekken"     => {"tokenizer.ggml.model" => "gpt2", "tokenizer.ggml.pre" => "tekken"},
   "inkling2"   => {"tokenizer.ggml.model" => "gpt2", "tokenizer.ggml.pre" => "inkling2"},
   "characters" => {"tokenizer.ggml.model" => "gemma4"}}.each do |name, kind|
    it "encodes as the #{name} tokenizer.json when the file names its kind" do
      dir = "#{__DIR__}/fixtures/#{name}"
      json = JSON.parse(File.read("#{dir}/tokenizer.json"))
      specials = json["added_tokens"].as_a.map(&.["id"].as_i)
      vocab = json["model"]["vocab"].as_h.transform_values(&.as_i).to_a.sort_by!(&.last)
      any = ->(values : Array(String)) { JSON::Any.new(values.map { |value| JSON::Any.new(value) }) }
      metadata = kind.transform_values { |value| JSON::Any.new(value) }.merge({
        "tokenizer.ggml.tokens"     => any.call(vocab.map(&.first)),
        "tokenizer.ggml.token_type" => JSON::Any.new(vocab.map { |_, id| JSON::Any.new(id.in?(specials) ? 3_i64 : 1_i64) }),
        "tokenizer.ggml.merges"     => any.call(json["model"]["merges"].as_a.map(&.as_a.join(' ', &.as_s))),
      })
      expected = JSON.parse(File.read("#{dir}/expected.json"))
      with_metadata("#{__DIR__}/fixtures/quant/blocks.gguf", metadata) do |file|
        bpe = BPE.from_gguf(file)
        expected["texts"].as_a.zip(expected["ids"].as_a) do |text, ids|
          bpe.encode(text.as_s).should eq ids.as_a.map(&.as_i)
        end
      end
    end
  end

  it "rejects a pre-tokeniser it does not know" do
    path = "#{__DIR__}/fixtures/tiny_llama/model.gguf"
    metadata = GGUF.open(path).metadata.merge({"tokenizer.ggml.pre" => JSON::Any.new("llama-bpe")})
    with_metadata(path, metadata) do |file|
      expect_raises(Error, /pre-tokeniser llama-bpe is not supported/) { BPE.from_gguf(file) }
    end
  end
end

describe "Llama from GGUF" do
  dir = "#{__DIR__}/fixtures/tiny_llama"
  prompt, reference = logits_fixture

  (DEVICES + GPUS).each do |device|
    it "gives the safetensors model's logits, to the bit, at F32 on #{device.class}" do
      from_gguf = Llama.load("#{dir}/model.gguf", device)
      from_safetensors = Llama.load(dir, device)
      from_gguf.config.layers.should eq 2
      from_gguf.config.tied.should be_false
      expected = from_safetensors.forward(prompt, from_safetensors.new_cache).to_a(Float32)
      from_gguf.forward(prompt, from_gguf.new_cache).to_a(Float32).should eq expected
    end
  end

  it "stays close to PyTorch at F16" do
    model = Llama.load("#{dir}/model-f16.gguf")
    logits = model.forward(prompt, model.new_cache).to_a(Float32)
    width = model.config.vocab
    error = reference.each_with_index.max_of { |row, i| row.each_with_index.max_of { |value, j| (logits[i * width + j] - value).abs } }
    error.should be < 2e-2
  end

  it "reads a mistral3 file by that architecture's keys" do
    path = "#{dir}/model.gguf"
    with_metadata(path, as_mistral3(GGUF.open(path).metadata)) do |file|
      from_mistral3, from_llama = Llama.load(file), Llama.load(path)
      from_mistral3.config.should eq from_llama.config
      expected = from_llama.forward(prompt, from_llama.new_cache).to_a(Float32)
      from_mistral3.forward(prompt, from_mistral3.new_cache).to_a(Float32).should eq expected
    end
  end

  it "reads a qwen3 file, whose rows are in Hugging Face's order, and its tokeniser" do
    qwen = "#{__DIR__}/fixtures/tiny_qwen3"
    file = GGUF.open("#{qwen}/model.gguf")
    from_gguf, from_safetensors = Llama.load(file), Llama.load(qwen)
    from_gguf.config.head_width.should eq 16
    from_gguf.config.qk_norm.should be_true
    ids = [1, 7, 30, 200, 2, 9]
    expected = from_safetensors.forward(ids, from_safetensors.new_cache).to_a(Float32)
    from_gguf.forward(ids, from_gguf.new_cache).to_a(Float32).should eq expected
    json = JSON.parse(File.read("#{qwen}/expected.json"))
    bpe = BPE.from_gguf(file)
    json["texts"].as_a.zip(json["ids"].as_a) { |text, want| bpe.encode(text.as_s).should eq want.as_a.map(&.as_i) }
  end

  it "reads YaRN and query scaling" do
    path = "#{dir}/model.gguf"
    yarn = {
      "mistral3.rope.scaling.type"                    => JSON::Any.new("yarn"),
      "mistral3.rope.scaling.factor"                  => JSON::Any.new(16.0),
      "mistral3.rope.scaling.original_context_length" => JSON::Any.new(16384_i64),
      "mistral3.rope.scaling.yarn_log_multiplier"     => JSON::Any.new(1.0),
      "mistral3.attention.temperature_scale"          => JSON::Any.new(0.1),
    }
    metadata = as_mistral3(GGUF.open(path).metadata).merge(yarn)
    with_metadata(path, metadata) do |file|
      Llama.config(file).rope_scaling.should eq RotaryEmbedding::Yarn.new(16.0, 16384, query_beta: 0.1)
    end
    metadata.delete("mistral3.rope.scaling.yarn_log_multiplier")
    with_metadata(path, metadata) do |file|
      scaling = Llama.config(file).rope_scaling || raise "no scaling"
      scaling.amplitude.should be_close(1.2772588722239781, 1e-12)
    end
  end

  it "rejects other rotary scalings, query scaling alone, and other architectures" do
    path = "#{dir}/model.gguf"
    metadata = as_mistral3(GGUF.open(path).metadata)
    with_metadata(path, metadata.merge({"mistral3.rope.scaling.type" => JSON::Any.new("linear")})) do |file|
      expect_raises(Error, /rope scaling linear is not supported/) { Llama.load(file) }
    end
    with_metadata(path, metadata.merge({"mistral3.attention.temperature_scale" => JSON::Any.new(0.1)})) do |file|
      expect_raises(Error, /query scaling without YaRN/) { Llama.load(file) }
    end
    with_metadata(path, metadata.merge({"general.architecture" => JSON::Any.new("gemma3")})) do |file|
      expect_raises(Error, /holds a gemma3 model/) { Llama.load(file) }
    end
  end
end

describe "M10: SmolLM2-135M-Instruct from GGUF" do
  path = ENV["TENSOMITE_SMOLLM2_GGUF"]? || ""
  if File.exists?(path)
    json = JSON.parse(File.read("#{__DIR__}/fixtures/smollm2/logits.json"))
    prompt = json["prompt_ids"].as_a.map(&.as_i)
    greedy = json["greedy"].as_a.map(&.as_i)
    file = GGUF.open(path)

    it "tokenises the ChatML prompt as Hugging Face does" do
      BPE.from_gguf(file).encode(json["prompt"].as_s).should eq prompt
    end

    it "answers greedily as PyTorch does from the BF16 weights" do
      model = Llama.load(file, BLAS.default)
      model.generate(prompt, 20).should eq greedy.first(20)
    end
    q8_0 = path.sub(/-f16\.gguf$/, "-Q8_0.gguf")
    if File.exists?(q8_0)
      it "answers greedily at Q8_0 as PyTorch does at F32" do
        model = Llama.load(q8_0, BLAS.default)
        model.generate(prompt, 20).should eq greedy.first(20)
      end
    end
  else
    pending "needs TENSOMITE_SMOLLM2_GGUF, an F16 GGUF of SmolLM2-135M-Instruct (see scripts/fetch_smollm2_gguf.sh)"
  end
end

describe "M15: Ministral 3 from GGUF" do
  path = ENV["TENSOMITE_MINISTRAL_GGUF"]? || ""
  if File.exists?(path)
    file = GGUF.open(path)

    it "tokenises as Hugging Face's tokenizers and Mistral's own do" do
      expected = JSON.parse(File.read("#{__DIR__}/fixtures/ministral/expected.json"))
      bpe = BPE.from_gguf(file)
      expected["texts"].as_a.zip(expected["ids"].as_a) do |text, ids|
        bpe.encode(text.as_s).should eq ids.as_a.map(&.as_i)
      end
    end

    it "holds every tensor the model needs and no others" do
      blocks = (0...26).flat_map { |i| Llama::GGUF_BLOCK.values.reject(/_norm.weight$/).push("attn_norm.weight", "ffn_norm.weight").map { |name| "blk.#{i}.#{name}" } }
      file.names.to_set.should eq (blocks + ["token_embd.weight", "output_norm.weight"]).to_set
    end

    it "answers greedily as llama.cpp does" do
      model, bpe = Llama.load(file, BLAS.default), BPE.from_gguf(file)
      prompt = bpe.encode("<s>[INST]What is the capital of France? Answer in one sentence.[/INST]")
      answer = model.generate(prompt, 20, stop: [bpe.specials["</s>"]])
      bpe.decode(answer).should eq "The capital of France is **Paris**.</s>"
    end
  else
    pending "needs TENSOMITE_MINISTRAL_GGUF, Ministral 3 3B's Q8_0 GGUF (see scripts/fetch_ministral_gguf.sh)"
  end
end

describe "M15: Qwen3 4B" do
  fixture = "#{__DIR__}/fixtures/qwen3"
  check = ->(model : Llama, bpe : BPE) do
    expected = JSON.parse(File.read("#{fixture}/expected.json"))
    expected["texts"].as_a.zip(expected["ids"].as_a) { |text, ids| bpe.encode(text.as_s).should eq ids.as_a.map(&.as_i) }
    logits = JSON.parse(File.read("#{fixture}/logits.json"))
    prompt = bpe.encode(logits["prompt"].as_s)
    prompt.should eq logits["prompt_ids"].as_a.map(&.as_i)
    model.generate(prompt, logits["greedy"].size).should eq logits["greedy"].as_a.map(&.as_i)
  end

  path = ENV["TENSOMITE_QWEN3_GGUF"]? || ""
  if File.exists?(path)
    it "tokenises and answers greedily at Q8_0 as transformers does from the BF16 weights" do
      file = GGUF.open(path)
      check.call(Llama.load(file, BLAS.default), BPE.from_gguf(file))
    end
  else
    pending "needs TENSOMITE_QWEN3_GGUF, Qwen3 4B's Q8_0 GGUF (see scripts/fetch_qwen3_gguf.sh)"
  end

  dir = ENV["TENSOMITE_QWEN3_DIR"]? || ""
  if File.exists?("#{dir}/model.safetensors.index.json")
    it "tokenises and answers greedily from shards, quantised to Q8_0 here, as transformers does" do
      file = SafeTensors.open("#{dir}/model.safetensors.index.json")
      config = Llama::Config.from_json(File.read("#{dir}/config.json"))
      model = Llama.new(config, Builder.new(device: BLAS.default, init: Init.placeholder))
      file.names.to_set.should eq model.named_params.keys.to_set
      # One tensor at a time, so that the whole model is never held in F32.
      model.named_params.each do |name, param|
        value = file[name, BLAS.default].to(DType::F32).realize.detach
        param.value = value.shape.size == 2 ? value.quantize(DType::Q8_0) : value
      end
      check.call(model.merge_projections, BPE.from_json("#{dir}/tokenizer.json"))
    end
  else
    pending "needs TENSOMITE_QWEN3_DIR, Qwen3 4B's directory (see scripts/fetch_qwen3.sh)"
  end
end
