require "./spec_helper"
require "./support/model_helper"

private GEMMA = "#{__DIR__}/fixtures/tiny_gemma"

# Returns the tiny Gemma 4 with room for 512 positions.
private def with_context(device : Device) : Gemma
  config = Gemma::Config.from_json(File.read("#{GEMMA}/config.json")).copy_with(context: 512)
  Gemma.new(config, Builder.new(device: device)).load("#{GEMMA}/model.safetensors", prefix: "model.", transposed: Gemma::TRANSPOSED)
end

# Returns *cache*'s new keys and values for *count* positions, each filled with its
# own number from *start*, after appending them.
private def append(cache, start, count) : Array(Float32)
  values = Tensor.from((start...start + count).map(&.to_f32), [1, 1, count, 1])
  keys, seen = cache.append(values, values * 10)
  held = [cache.keys, cache.values].map(&.as(Tensor))
  Tensor.realize([keys, seen] + held)
  seen.to_a(Float32).should eq keys.to_a(Float32).map(&.*(10))
  held[1].to_a(Float32).should eq held[0].to_a(Float32).map(&.*(10))
  keys.to_a(Float32)
end

describe "CausalSelfAttention::Cache with a window" do
  it "holds the window and the slack, and gives each append the positions it sees" do
    cache = CausalSelfAttention::Cache.new(1000, window: 40, slack: 6)
    append(cache, 0, 100).should eq (0..99).to_a
    {cache.held, cache.length}.should eq({100, 100})
    append(cache, 100, 6).should eq (0..105).to_a
    append(cache, 106, 4).should eq (64..109).to_a
    append(cache, 110, 1).should eq (64..110).to_a
    {cache.held, cache.length}.should eq({47, 111})
    cache.keys.as(Tensor).to_a(Float32).should eq (64..110).to_a
    append(cache, 111, 300).should eq (64..410).to_a
    {cache.held, cache.length}.should eq({110, 411})
    append(cache, 411, 1).should eq (320..411).to_a
  end

  it "takes an append longer than its buffers first" do
    cache = CausalSelfAttention::Cache.new(1000, window: 4, slack: 2)
    append(cache, 0, 200).should eq (0..199).to_a
    append(cache, 200, 1).should eq (192..200).to_a
  end

  it "refuses positions past its capacity, and holds them all when they are few" do
    cache = CausalSelfAttention::Cache.new(80, window: 4, slack: 2)
    append(cache, 0, 79)
    expect_raises(ShapeError, /holds 80 positions, not 81/) { append(cache, 79, 2) }
    CausalSelfAttention::Cache.new(70, window: 4, slack: 2).window.should be_nil
    expect_raises(ArgumentError) { CausalSelfAttention::Cache.new(6, window: 0) }
  end

  it "rewinds as far as it holds what the next position sees" do
    cache = CausalSelfAttention::Cache.new(1000, window: 4, slack: 64)
    append(cache, 0, 130)
    append(cache, 130, 10)
    cache.held.should eq 76
    (0..141).select { |length| cache.rewinds?(length) }.should eq (67..140).to_a
    expect_raises(ShapeError, /cannot rewind to 66 of 140/) { cache.rewind(66) }
    cache.rewind(131)
    append(cache, 500, 1).should eq [128, 129, 130, 500]
    cache.length.should eq 132
  end

  it "rewinds to any position without a window" do
    [CausalSelfAttention::Cache.new, CausalSelfAttention::Cache.new(10)].each do |cache|
      append(cache, 0, 5)
      cache.rewind(2)
      append(cache, 7, 1).should eq [0, 1, 7]
      cache.rewind(0)
      append(cache, 8, 1).should eq [8]
    end
  end
end

describe "Gemma's cache" do
  ids = ModelExpected.read("#{GEMMA}/logits.json").prompt_ids
  ids = (ids * 10).first(300)

  (DEVICES + GPUS).each do |device|
    describe "on #{device.class}" do
      model = with_context(device)
      model.prefill_rows = 5
      whole = model.forward(ids, model.new_cache(whole: true)).to_a(Float32)
      same = ->(got : Array(Float32), want : Array(Float32)) do
        got.size.should eq want.size
        device.shape_invariant? ? got.should(eq want) : got.zip(want).max_of { |a, b| (a - b).abs }.should(be < 1e-4)
      end

      it "gives the logits of one that holds every position, however the ids are cut" do
        [[300], [1] * 300, [5] * 60, [3, 140, 1, 1, 13, 2, 90, 50]].each do |counts|
          cache, start = model.new_cache, 0
          got = counts.flat_map { |count| model.forward(ids[start, count], cache).to_a(Float32).tap { start += count } }
          same.call(got, whole)
          cache.layers.max_of(&.held).should eq 300
          cache.layers[0].held.should be <= 8 + 5 + 64
        end
      end

      it "runs a long prompt in pieces, then decodes" do
        cache = model.new_cache
        same.call(model.forward_last(ids.first(299), cache).to_a(Float32), whole[-2 * model.config.vocab, model.config.vocab])
        same.call(model.forward_last(ids.last(1), cache).to_a(Float32), whole.last(model.config.vocab))
      end

      it "goes on from an earlier position after a rewind" do
        cache = model.new_cache(whole: true)
        model.forward_last(ids, cache)
        cache.rewind(230)
        got = ids[230..].flat_map { |id| model.forward([id], cache).to_a(Float32) }
        same.call(got, whole[230 * model.config.vocab..])
      end

      it "starts again after a reset" do
        cache = model.new_cache
        model.forward_last(ids, cache)
        cache.reset
        same.call(model.forward(ids, cache).to_a(Float32), whole)
      end
    end
  end

  it "keeps no more than a few layers' copies at once while its windows move" do
    config = Gemma::Config.from_json(File.read("#{GEMMA}/config.json")).copy_with(context: 512, kinds: [true] * 40)
    device = CPU.new
    model = Gemma.new(config, Builder.new(device: device))
    model.prefill_rows = 5
    cache = model.new_cache
    model.forward_last(ids.first(77), cache)
    cache.layers[0].held.should eq 77
    GC.collect
    held = device.live_bytes
    device.reset_peak
    model.forward([1], cache)
    cache.layers[0].held.should eq 14
    copies = 40 * 2 * 4 * 14 * config.windowed.kv_heads * config.windowed.head_width
    (device.peak_live_bytes - held).should be < copies // 4
  end

  it "refuses a rewind its windows cannot make, and changes nothing" do
    model = with_context(CPU.default)
    model.prefill_rows = 5
    cache = model.new_cache
    model.forward_last(ids, cache)
    expect_raises(ShapeError, /cannot rewind to 30 of 300/) { cache.rewind(30) }
    {cache.length, cache.layers.map(&.length)}.should eq({300, [300] * 4})
  end

  it "holds every position of a model without windows" do
    model = Llama.load("#{__DIR__}/fixtures/tiny_llama")
    model.new_cache.layers.compact_map(&.window).should be_empty
  end
end
