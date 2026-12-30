require "./spec_helper"
require "./support/model_helper"
require "json"

private MUSE = "#{__DIR__}/fixtures/tiny_muse_glimmer"

# Returns the tiny Muse Glimmer with its configuration as the block changes it,
# its projections apart.
private def tiny_muse(&) : MuseGlimmer
  loaded = MuseGlimmer.load("#{MUSE}/model.gguf")
  model = MuseGlimmer.new(yield(loaded.config), Builder.new)
  values = loaded.named_params
  model.named_params.each { |name, param| param.value = values[name].value.contiguous }
  model
end

describe "Muse Glimmer on the tiny reference model" do
  expected = ModelExpected.read("#{MUSE}/logits.json")

  it "reads its configuration and tokeniser" do
    file = GGUF.open("#{MUSE}/model.gguf")
    config = MuseGlimmer.config(file)
    config.kinds.should eq [true, true, true, false]
    {config.heads, config.kv_heads, config.head_width, config.window}.should eq({4, 1, 16, 8})
    {config.theta, config.query_scale, config.logit_scale, config.cap}.should eq({10_000.0, 3.87, 0.5, 4.0})
    BPE.from_gguf(file).encode(expected.prompt).should eq expected.prompt_ids
  end

  it "departs from the reference with any one of its parts changed" do
    changes = {
      "a longer window"         => tiny_muse { |config| config.copy_with(window: config.window + 1) },
      "a shorter window"        => tiny_muse { |config| config.copy_with(window: config.window - 1) },
      "rotated global layers"   => tiny_muse { |config| config.copy_with(kinds: [true] * 4, window: 128) },
      "no cap"                  => tiny_muse(&.copy_with(cap: nil)),
      "queries left unscaled"   => tiny_muse(&.copy_with(query_scale: 1.0)),
      "logits scaled otherwise" => tiny_muse(&.copy_with(logit_scale: 1.0)),
    }
    changes.each do |change, model|
      error = expected.error(model.forward(expected.prompt_ids, model.new_cache))
      fail "#{change} gives the reference logits" unless error > 1e-3
    end
    model = tiny_muse(&.itself)
    expected.error(model.forward(expected.prompt_ids, model.new_cache)).should be < 1e-4
  end

  (DEVICES + GPUS).each do |device|
    describe "on #{device.class}" do
      model = MuseGlimmer.load("#{MUSE}/model.gguf", device)

      it "matches the reference logits within 1e-4, past the window" do
        expected.prompt_ids.size.should be > 2 * model.config.window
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
        cache = model.new_batch_cache(3, capacity: expected.prompt_ids.size + 1)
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

      it "computes in BF16 within its precision" do
        half = MuseGlimmer.load("#{MUSE}/model.gguf", device, dtype: DType::BF16)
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

  it "gives the same logits, to the bit, with its projections joined or apart" do
    joined, apart = MuseGlimmer.load("#{MUSE}/model.gguf"), tiny_muse(&.itself)
    got = joined.forward(expected.prompt_ids, joined.new_cache).to_a(Float32)
    got.should eq apart.forward(expected.prompt_ids, apart.new_cache).to_a(Float32)
  end

  it "stays within rounding when quantised to Q8_0" do
    model = MuseGlimmer.load("#{MUSE}/model.gguf").quantize(DType::Q8_0)
    expected.error(model.forward(expected.prompt_ids, model.new_cache)).should be < 0.5
  end

  it "refuses a GGUF file of another architecture, and key norms it would ignore" do
    expect_raises(Error, /llama model, not a muse-glimmer/) { MuseGlimmer.load("#{__DIR__}/fixtures/tiny_llama/model.gguf") }
    source = GGUF.open("#{MUSE}/model.gguf")
    copy = File.tempname("muse", ".gguf")
    changed = {"blk.1.attn_k_norm.weight" => Tensor.full([16], 2)}
    GGUF.write(copy, source.names.to_h { |name| {name, changed[name]? || source[name]} }, source.metadata)
    expect_raises(Error, /key norms' weights/) { MuseGlimmer.load(copy) }
  ensure
    File.delete?(copy) if copy
  end

  it "trains: the loss's gradient reaches every parameter" do
    model = tiny_muse(&.itself)
    ids = Tensor.from(expected.prompt_ids.first(13), [1, 13])
    loss = model.call(ids.slice(1, 0, 12)).cross_entropy(ids.slice(1, 1, 13).reshape([12]).contiguous)
    Tensomite.grad(loss, model.params.map(&.value)).each { |grad| grad.to_a(Float32).any?(&.!=(0)).should be_true }
  end
end

describe "M15: Muse Glimmer 1.5 30B" do
  path = ENV["TENSOMITE_MUSE_GGUF"]? || ""
  if File.exists?(path)
    # Here activations are rounded to 8 bits and the reference's are not, so a
    # token the reference chose by a small margin may lose here by a small one.
    it "chooses the tokens transformers does from the same weights, on #{(GPUS + [BLAS.default]).first.class}" do
      json = JSON.parse(File.read("#{__DIR__}/fixtures/muse_glimmer/greedy.json"))
      file = GGUF.open(path)
      prompt = BPE.from_gguf(file).encode(json["prompt"].as_s)
      prompt.should eq json["prompt_ids"].as_a.map(&.as_i)
      greedy, gaps = json["greedy"].as_a.map(&.as_i), json["gaps"].as_a.map(&.as_f)
      model = MuseGlimmer.load(file, (GPUS + [BLAS.default]).first)

      logits = model.forward(prompt + greedy[..-2], model.new_cache(64)).to_a(Float32)
      greedy.each_with_index do |id, i|
        row = logits[(prompt.size - 1 + i) * model.config.vocab, model.config.vocab]
        (row.max - row[id]).should be <= (gaps[i] < 1 ? 1 : 0)
      end

      sure = gaps.index(&.<(1)) || greedy.size
      model.generate(prompt, sure).should eq greedy.first(sure)
    end
  else
    pending "needs TENSOMITE_MUSE_GGUF, Muse Glimmer 1.5 30B's Q4_K GGUF (see scripts/fetch_muse_glimmer_gguf.sh)"
  end
end
