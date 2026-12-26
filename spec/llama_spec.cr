require "./spec_helper"
require "json"
require "file_utils"

# Reference outputs from scripts/make_fixtures.py: PyTorch's Llama run on the
# same weights and Hugging Face's tokenizers on the same tokeniser.
private record LlamaExpected, prompt : String, prompt_ids : Array(Int32), logit_rows : Array(Int32),
  logits : Array(Array(Float32)), greedy : Array(Int32) do
  def self.read(path : String) : LlamaExpected
    json = JSON.parse(File.read(path))
    ints = ->(any : JSON::Any) { any.as_a.map(&.as_i) }
    new(json["prompt"].as_s, ints.call(json["prompt_ids"]), ints.call(json["logit_rows"]),
      json["logits"].as_a.map { |row| row.as_a.map(&.as_f.to_f32) }, ints.call(json["greedy"]))
  end

  # Returns the largest absolute difference between the expected rows and *logits*.
  def error(logits : Tensor) : Float32
    width = logits.shape[1]
    values = logits.to_a(Float32)
    logit_rows.zip(logits_expected).max_of do |row, want|
      want.each_with_index.max_of { |value, col| (values[row * width + col] - value).abs }
    end
  end

  private def logits_expected : Array(Array(Float32))
    logits
  end
end

# Runs *ids* one position at a time and returns the logits of every position.
private def decode_one_by_one(model : Llama, ids : Array(Int32)) : Array(Float32)
  cache = model.new_cache(ids.size)
  ids.flat_map { |id| model.forward([id], cache).to_a(Float32) }
end

# Returns the tiny Ministral with its configuration as the block changes it.
private def tiny_ministral(&) : Llama
  dir = "#{__DIR__}/fixtures/tiny_ministral"
  config = yield Llama::Config.from_json(File.read("#{dir}/config.json"))
  Llama.new(config, Builder.new).load("#{dir}/model.safetensors", transposed: Llama::TRANSPOSED)
end

describe "Llama on the tiny Ministral 3 reference model" do
  dir = "#{__DIR__}/fixtures/tiny_ministral"
  expected = LlamaExpected.read("#{dir}/logits.json")

  it "reads YaRN and query scaling from config.json" do
    Llama.load(dir).config.rope_scaling.should eq RotaryEmbedding::Yarn.new(8.0, 16, query_beta: 0.1)
  end

  it "departs from the reference without YaRN, or without query scaling" do
    plain = tiny_ministral(&.copy_with(rope_scaling: nil))
    expected.error(plain.forward(expected.prompt_ids, plain.new_cache)).should be > 1e-2
    unscaled = tiny_ministral(&.copy_with(rope_scaling: RotaryEmbedding::Yarn.new(8.0, 16)))
    expected.error(unscaled.forward(expected.prompt_ids, unscaled.new_cache)).should be > 1e-2
  end

  (DEVICES + GPUS).each do |device|
    describe "on #{device.class}" do
      model = Llama.load(dir, device)

      it "matches the reference logits within 1e-4, past the original context" do
        expected.error(model.forward(expected.prompt_ids, model.new_cache)).should be < 1e-4
      end

      it "decodes greedily like the reference" do
        model.generate(expected.prompt_ids, expected.greedy.size).should eq expected.greedy
      end

      it "scales queries in BF16 as in F32, within its precision" do
        half = Llama.load(dir, device, dtype: DType::BF16)
        expected.error(half.forward(expected.prompt_ids, half.new_cache)).should be < 0.5
      end

      it "gives packed rows on both sides of the original context their own logits" do
        ids = expected.prompt_ids
        rows = [ids.first(10), ids, ids.first(17)]
        alone = rows.flat_map { |row| model.forward(row, model.new_cache).to_a(Float32) }
        packed = model.forward(rows, model.new_batch_cache(3)).to_a(Float32)
        if device.shape_invariant?
          packed.should eq alone
        else
          packed.zip(alone) { |got, want| got.should be_close(want, 1e-4 * Math.max(1f32, want.abs)) }
        end
      end

      if device.shape_invariant?
        it "gives bit-identical logits in prefill and in one-by-one decode" do
          prefill = model.forward(expected.prompt_ids, model.new_cache).to_a(Float32)
          decode_one_by_one(model, expected.prompt_ids).should eq prefill
        end
      end
    end
  end
end

describe "Llama on the tiny Qwen3 reference model" do
  dir = "#{__DIR__}/fixtures/tiny_qwen3"
  expected = LlamaExpected.read("#{dir}/logits.json")

  it "reads query and key norms from config.json, and refuses a sliding window" do
    json = File.read("#{dir}/config.json")
    Llama::Config.from_json(json).qk_norm.should be_true
    sliding = JSON.parse(json).as_h.merge({"use_sliding_window" => JSON::Any.new(true)})
    expect_raises(Error, /use_sliding_window/) { Llama::Config.from_json(sliding.to_json) }
  end

  (DEVICES + GPUS).each do |device|
    describe "on #{device.class}" do
      model = Llama.load(dir, device)

      it "matches the reference logits within 1e-4, from shards" do
        expected.error(model.forward(expected.prompt_ids, model.new_cache)).should be < 1e-4
      end

      it "decodes greedily like the reference" do
        model.generate(expected.prompt_ids, expected.greedy.size).should eq expected.greedy
      end

      it "gives a batch's rows their own logits" do
        rows = [expected.prompt_ids.first(9), expected.prompt_ids.first(3)]
        alone = rows.flat_map { |ids| model.forward_last(ids, model.new_cache).to_a(Float32) }
        together = model.forward_last(rows, model.new_batch_cache(rows: 2, capacity: 16)).to_a(Float32)
        together.zip(alone).max_of { |a, b| (a - b).abs }.should be < 1e-4
      end

      it "gives an uncached pass, in each attention form, the reference logits" do
        ids = Tensor.from(expected.prompt_ids, [1, expected.prompt_ids.size], device)
        AttentionForm.each do |form|
          model.attention_form = form
          expected.error(model.forward(ids)).should be < 1e-4
        end
      end

      if device.shape_invariant?
        it "gives bit-identical logits in prefill and in one-by-one decode" do
          whole = model.forward(expected.prompt_ids, model.new_cache).to_a(Float32)
          decode_one_by_one(model, expected.prompt_ids).should eq whole
        end
      end
    end
  end

  it "leaves out a head the file holds but the configuration ties to the embeddings" do
    copy = File.tempname("tied")
    FileUtils.mkdir(copy)
    FileUtils.cp("#{dir}/config.json", copy)
    file = SafeTensors.open("#{dir}/model.safetensors.index.json")
    tensors = file.names.to_h { |name| {name, file[name]} }
    SafeTensors.write("#{copy}/model.safetensors", tensors.merge({"lm_head.weight" => tensors["model.embed_tokens.weight"]}))
    model = Llama.load(copy)
    expected.error(model.forward(expected.prompt_ids, model.new_cache)).should be < 1e-4
  ensure
    FileUtils.rm_rf(copy) if copy
  end

  it "stays within rounding when quantised to Q8_0" do
    model = Llama.load(dir).quantize(DType::Q8_0)
    expected.error(model.forward(expected.prompt_ids, model.new_cache)).should be < 0.5
  end

  it "trains: the loss's gradient reaches both norms" do
    model = Llama.load(dir)
    ids = Tensor.from(expected.prompt_ids, [1, expected.prompt_ids.size])
    norms = model.named_params.select { |name, _| name.matches?(/[qk]_norm/) }.values
    norms.size.should eq 4
    Tensomite.grad(model.forward(ids).sum, norms.map(&.value)).each { |grad| grad.to_a(Float32).any?(&.!=(0)).should be_true }
  end
end

describe "Generative#forward_last on a long prompt" do
  config = Llama::Config.new(layers: 2, heads: 4, kv_heads: 2, width: 32, hidden: 64, head_width: 8, context: 1024, vocab: 50)
  long = Array.new(150) { |i| i * 31 % 50 }

  (DEVICES + GPUS).each do |device|
    model = Llama.new(config, Builder.new(device: device, rng: Random.new(5)))
    model.prefill_rows = 64
    same = ->(got : Array(Float32), want : Array(Float32)) do
      if device.shape_invariant?
        got.should eq want
      else
        got.zip(want) { |a, b| a.should be_close(b, 1e-4 * Math.max(1f32, b.abs)) }
      end
    end

    it "gives the last row of the prompt run whole, on #{device.class}" do
      whole = model.forward(long, model.new_cache(200)).to_a(Float32).last(50)
      cache = model.new_cache(200)
      same.call(model.forward_last(long, cache).to_a(Float32), whole)
      cache.length.should eq 150
      after = model.forward(long + [7], model.new_cache(200)).to_a(Float32).last(50)
      same.call(model.forward_last([7], cache).to_a(Float32), after)
    end

    it "gives each row of a batch its own, whatever their lengths, on #{device.class}" do
      rows = [long, [] of Int32, long.first(3), long.first(64), long.first(65)]
      cache = model.new_batch_cache(5, capacity: 200)
      got = model.forward_last(rows, cache).to_a(Float32)
      same.call(got, rows.reject(&.empty?).flat_map { |row| model.forward_last(row, model.new_cache(200)).to_a(Float32) })
      (0...5).map { |row| cache.length(row) }.should eq [150, 0, 3, 64, 65]
    end
  end

  model = Llama.new(config, Builder.new(rng: Random.new(5)))

  it "keeps its scores to a budget, and layers' scratch memory to one layer's" do
    peaks = [1, 4].map do |layers|
      deep = Llama.new(config.copy_with(layers: layers), Builder.new)
      cache = deep.new_cache(600)
      deep.forward_last([1], cache)
      GC.collect
      before = deep.device.live_bytes
      deep.device.reset_peak
      deep.forward_last(Array.new(500, 3), cache)
      deep.device.peak_live_bytes - before
    end
    peaks[1].should be < 1.5 * peaks[0]
  end

  it "refuses a prompt too long for the cache before running any of it" do
    cache = model.new_cache(100)
    model.prefill_rows = 64
    expect_raises(ShapeError, /150 positions exceed the 100/) { model.forward_last(long, cache) }
    cache.length.should eq 0
    batch = model.new_batch_cache(2, capacity: 100)
    expect_raises(ShapeError, /150 positions exceed the 100/) { model.forward_last([[1], long], batch) }
    batch.length(0).should eq 0
  end

  it "keeps a growing cache's keys and values, and weights still to be computed" do
    pending = Llama.new(config, Builder.new(rng: Random.new(5)))
    pending.named_params.each_value { |param| param.value = param.value * 1.0_f32 }
    cache = Generative::Cache.new(config.layers)
    want = model.new_cache(200)
    [long.first(5), [3], [4]].each do |ids|
      pending.forward_last(ids, cache).to_a(Float32).should eq model.forward_last(ids, want).to_a(Float32)
    end
  end
end

describe "Llama on the tiny reference model" do
  dir = "#{__DIR__}/fixtures/tiny_llama"
  expected = LlamaExpected.read("#{dir}/logits.json")
  bpe = BPE.from_json("#{__DIR__}/fixtures/tokenizer/tokenizer.json")

  it "reads its configuration from config.json" do
    Llama.load(dir).config.should eq Llama::Config.new(
      layers: 2, heads: 4, kv_heads: 2, width: 32, hidden: 64, head_width: 8, context: 64, vocab: 400,
      rope_theta: 10_000.0, eps: 1e-5, tied: false)
  end

  it "tokenises the ChatML prompt like the reference" do
    bpe.encode(expected.prompt).should eq expected.prompt_ids
  end

  (DEVICES + GPUS).each do |device|
    describe "on #{device.class}" do
      model = Llama.load(dir, device)

      it "matches the reference logits within 1e-4" do
        expected.error(model.forward(expected.prompt_ids, model.new_cache)).should be < 1e-4
      end

      it "decodes greedily like the reference" do
        model.generate(expected.prompt_ids, expected.greedy.size).should eq expected.greedy
      end

      it "gives the last position's logits alone, with the full forward's last row" do
        full = model.forward(expected.prompt_ids, model.new_cache).to_a(Float32)
        last = model.forward_last(expected.prompt_ids, model.new_cache)
        last.shape.should eq [1, model.config.vocab]
        row = full[-model.config.vocab..]
        if device.shape_invariant?
          last.to_a(Float32).should eq row
        else
          last.to_a(Float32).zip(row) { |got, want| got.should be_close(want, 1e-4 * Math.max(1f32, want.abs)) }
        end
      end

      if device.shape_invariant?
        it "gives bit-identical logits in prefill and in one-by-one decode" do
          prefill = model.forward(expected.prompt_ids, model.new_cache).to_a(Float32)
          decode_one_by_one(model, expected.prompt_ids).should eq prefill
        end

        it "gives a batch's logits, row by row, as each sequence's own prefill" do
          ids = expected.prompt_ids.first(8)
          batch = model.call(Tensor.from(ids + ids.reverse, [2, 8], device)).to_a(Float32)
          batch.should eq [ids, ids.reverse].flat_map { |row| model.forward(row, model.new_cache).to_a(Float32) }
        end
      end
    end
  end

  it "names its parameters as the weights file does" do
    names = Llama.load(dir).named_params.keys
    names.should eq SafeTensors.open("#{dir}/model.safetensors").names.sort_by { |name| names.index(name) || -1 }
    names.first.should eq "model.embed_tokens.weight"
    names.should contain "lm_head.weight"
  end

  it "stops generating after a stop token" do
    model = Llama.load(dir)
    stop = expected.greedy[3]
    model.generate(expected.prompt_ids, 20, stop: [stop]).should eq expected.greedy[0..3]
  end

  it "trains: the loss's gradient reaches every parameter" do
    model = Llama.load(dir)
    ids = Tensor.from(expected.prompt_ids.first(9), [1, 9])
    loss = model.call(ids.slice(1, 0, 8)).cross_entropy(ids.slice(1, 1, 9).reshape([8]).contiguous)
    grads = Tensomite.grad(loss, model.params.map(&.value))
    grads.each { |grad| grad.to_a(Float32).any?(&.!=(0)).should be_true }
  end

  it "raises when positions exceed the context" do
    model = Llama.load(dir)
    expect_raises(ShapeError) { model.forward(Array.new(65, 1), model.new_cache) }
  end

  it "rejects configurations it would run wrongly" do
    config = JSON.parse(File.read("#{dir}/config.json")).as_h
    config["rope_scaling"] = JSON.parse(%({"rope_type": "llama3", "factor": 8.0}))
    expect_raises(Error, /rope_scaling/) { Llama::Config.from_json(config.to_json) }
  end
end

describe "M9 exit: SmolLM2-135M-Instruct" do
  dir = ENV["TENSOMITE_SMOLLM2_DIR"]? || ""
  if File.exists?("#{dir}/model.safetensors")
    expected = LlamaExpected.read("#{__DIR__}/fixtures/smollm2/logits.json")
    bpe = BPE.from_json("#{dir}/tokenizer.json")

    it "tokenises the ChatML prompt like the reference" do
      bpe.encode(expected.prompt).should eq expected.prompt_ids
    end

    (DEVICES + GPUS).each do |device|
      describe "on #{device.class}" do
        model = Llama.load(dir, device)

        it "matches the reference logits within 2e-3" do
          expected.error(model.forward(expected.prompt_ids, model.new_cache(64))).should be < 2e-3
        end

        it "answers greedily like the reference" do
          model.generate(expected.prompt_ids, expected.greedy.size).should eq expected.greedy
        end

        if device.shape_invariant?
          it "gives bit-identical logits in prefill and in one-by-one decode" do
            ids = expected.prompt_ids
            prefill = model.forward(ids, model.new_cache(ids.size)).to_a(Float32)
            cache = model.new_cache(ids.size)
            decoded = [] of Float32
            ids.each { |id| decoded = model.forward([id], cache).to_a(Float32) }
            decoded.should eq prefill[-model.config.vocab..]
          end
        end
      end
    end
  else
    pending "needs TENSOMITE_SMOLLM2_DIR (see scripts/fetch_smollm2.sh)"
  end
end
