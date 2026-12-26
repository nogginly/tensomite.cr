require "./spec_helper"
require "./support/model_helper"
require "file_utils"

private GEMMA = "#{__DIR__}/fixtures/tiny_gemma"

# Returns the tiny Gemma 4 with its configuration as the block changes it.
private def tiny_gemma(&) : Gemma
  config = yield Gemma::Config.from_json(File.read("#{GEMMA}/config.json"))
  Gemma.new(config, Builder.new).load("#{GEMMA}/model.safetensors", prefix: "model.", transposed: Gemma::TRANSPOSED)
end

describe "Gemma on the tiny reference model" do
  expected = ModelExpected.read("#{GEMMA}/logits.json")
  config_json = JSON.parse(File.read("#{GEMMA}/config.json")).as_h

  it "reads both kinds of layer from config.json" do
    config = Gemma.load(GEMMA).config
    config.kinds.should eq [true, false, true, false]
    config.windowed.should eq Gemma::Kind.new(8, 2, 10_000.0, 4)
    config.global.should eq Gemma::Kind.new(16, 1, 1_000_000.0, 2, shared_values: true)
    {config.window, config.cap}.should eq({8, 4.0})
    Gemma::Config.from_json({"text_config" => config_json}.to_json).should eq config
  end

  it "refuses configurations it would run wrongly" do
    {"enable_moe_block" => "true", "num_kv_shared_layers" => "2", "hidden_size_per_layer_input" => "256",
     "use_bidirectional_attention" => %("all"), "tie_word_embeddings" => "false", "hidden_activation" => %("silu"),
     "per_layer_config" => %({"1": {"head_dim": 16}})}.each do |key, value|
      changed = config_json.merge({key => JSON.parse(value)}).to_json
      expect_raises(Error, /#{key.split('_').last}|bidirectional|embeddings/) { Gemma::Config.from_json(changed) }
    end
  end

  it "departs from the reference with another window, without the cap, or with every pair turning" do
    changes = {
      "a longer window"  => tiny_gemma { |config| config.copy_with(window: config.window + 1) },
      "a shorter window" => tiny_gemma { |config| config.copy_with(window: config.window - 1) },
      "no cap"           => tiny_gemma(&.copy_with(cap: nil)),
      "every pair"       => tiny_gemma { |config| config.copy_with(global: config.global.copy_with(pairs: 8)) },
    }
    changes.each do |change, model|
      error = expected.error(model.forward(expected.prompt_ids, model.new_cache))
      fail "#{change} gives the reference logits" unless error > 1e-3
    end
  end

  (DEVICES + GPUS).each do |device|
    describe "on #{device.class}" do
      model = Gemma.load(GEMMA, device)

      it "matches the reference logits within 1e-4, past the window" do
        expected.prompt_ids.size.should be > 3 * model.config.window
        expected.error(model.forward(expected.prompt_ids, model.new_cache)).should be < 1e-4
      end

      it "decodes greedily like the reference" do
        model.generate(expected.prompt_ids, expected.greedy.size).should eq expected.greedy
      end

      it "gives an uncached pass, in each attention form, the reference logits" do
        ids = Tensor.from(expected.prompt_ids, [1, expected.prompt_ids.size], device)
        AttentionForm.each do |form|
          model.attention_form = form
          expected.error(model.forward(ids)).should be < 1e-4
        end
      end

      it "gives a batch's rows, within and past the window, their own logits" do
        rows = [expected.prompt_ids.first(5), expected.prompt_ids, expected.prompt_ids.last(12)]
        alone = rows.flat_map { |ids| model.forward(ids, model.new_cache).to_a(Float32) }
        cache = model.new_batch_cache(3, capacity: 40)
        together = model.forward(rows, cache).to_a(Float32)
        after = model.forward_last([[7], [7], [7]], cache).to_a(Float32)
        want = rows.flat_map { |ids| model.forward_last(ids + [7], model.new_cache).to_a(Float32) }
        if device.shape_invariant?
          together.should eq alone
          after.should eq want
        else
          (together + after).zip(alone + want).max_of { |a, b| (a - b).abs }.should be < 1e-4
        end
      end

      it "gives the GGUF file's model the same logits, to the bit" do
        from_gguf = Gemma.load("#{GEMMA}/model.gguf", device)
        from_gguf.config.copy_with(eps: 1e-6).should eq model.config
        got = from_gguf.forward(expected.prompt_ids, from_gguf.new_cache).to_a(Float32)
        got.should eq model.forward(expected.prompt_ids, model.new_cache).to_a(Float32)
      end

      it "computes in BF16 within its precision" do
        half = Gemma.load(GEMMA, device, dtype: DType::BF16)
        expected.error(half.forward(expected.prompt_ids, half.new_cache)).should be < 0.5
      end

      if device.shape_invariant?
        it "gives bit-identical logits in prefill and in one-by-one decode" do
          whole = model.forward(expected.prompt_ids, model.new_cache).to_a(Float32)
          decode_one_by_one(model, expected.prompt_ids).should eq whole
        end
      end
    end
  end

  it "stays within rounding when quantised to Q8_0" do
    model = Gemma.load(GEMMA).quantize(DType::Q8_0)
    expected.error(model.forward(expected.prompt_ids, model.new_cache)).should be < 0.5
  end

  it "reads the text model of a file that holds other parts" do
    copy = File.tempname("gemma")
    FileUtils.mkdir(copy)
    FileUtils.cp("#{GEMMA}/config.json", copy)
    file = SafeTensors.open("#{GEMMA}/model.safetensors")
    tensors = file.names.to_h { |name| {name.sub("model.", "model.language_model."), file[name]} }
    SafeTensors.write("#{copy}/model.safetensors", tensors.merge({"model.vision_embedder.pos_embedding" => Tensor.from([1f32], [1])}))
    model = Gemma.load(copy)
    expected.error(model.forward(expected.prompt_ids, model.new_cache)).should be < 1e-4
  ensure
    FileUtils.rm_rf(copy) if copy
  end

  it "refuses a GGUF file of another architecture" do
    expect_raises(Error, /llama model, not a gemma4/) { Gemma.load("#{__DIR__}/fixtures/tiny_llama/model.gguf") }
  end

  it "trains: the loss's gradient reaches every parameter" do
    model = Gemma.load(GEMMA)
    ids = Tensor.from(expected.prompt_ids.first(13), [1, 13])
    loss = model.call(ids.slice(1, 0, 12)).cross_entropy(ids.slice(1, 1, 13).reshape([12]).contiguous)
    Tensomite.grad(loss, model.params.map(&.value)).each { |grad| grad.to_a(Float32).any?(&.!=(0)).should be_true }
  end
end

describe "M15: Gemma 4 12B" do
  path = ENV["TENSOMITE_GEMMA4_GGUF"]? || ""
  if File.exists?(path)
    # The file's weights are rounded to 4 bits and the reference's are not, so a
    # token the reference chose by a small margin may lose here by a small one.
    it "chooses the tokens transformers does in BF16, on #{(GPUS + [BLAS.default]).first.class}" do
      json = JSON.parse(File.read("#{__DIR__}/fixtures/gemma4/greedy.json"))
      file = GGUF.open(path)
      prompt = BPE.from_gguf(file).encode(json["prompt"].as_s)
      prompt.should eq json["prompt_ids"].as_a.map(&.as_i)
      greedy, gaps = json["greedy"].as_a.map(&.as_i), json["gaps"].as_a.map(&.as_f)
      model = Gemma.load(file, (GPUS + [BLAS.default]).first)

      logits = model.forward(prompt + greedy[..-2], model.new_cache(64)).to_a(Float32)
      greedy.each_with_index do |id, i|
        row = logits[(prompt.size - 1 + i) * model.config.vocab, model.config.vocab]
        (row.max - row[id]).should be <= (gaps[i] < 1 ? 1 : 0)
      end

      sure = gaps.index!(&.<(1))
      model.generate(prompt, sure).should eq greedy.first(sure)
    end
  else
    pending "needs TENSOMITE_GEMMA4_GGUF, Gemma 4 12B's Q4_0 GGUF (see scripts/fetch_gemma4_gguf.sh)"
  end
end
