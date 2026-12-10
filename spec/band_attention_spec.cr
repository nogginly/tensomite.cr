require "./spec_helper"

describe "Tensor.causal_mask with a window" do
  it "leaves each row the window before its diagonal" do
    mask = Tensor.causal_mask(3, 4, window: 1).to_a(Float32)
    inf = -Float32::INFINITY
    mask.should eq [0f32, 0f32, inf, inf, inf, 0f32, 0f32, inf, inf, inf, 0f32, 0f32]
  end

  it "is the causal mask without one" do
    Tensor.causal_mask(3, 5, window: nil).to_a(Float32).should eq Tensor.causal_mask(3, 5).to_a(Float32)
  end
end

describe AttentionBand do
  it "places grouped rows at shared positions after the past" do
    band = AttentionBand.new(3, 2)
    band.keys(0, 5).should eq({0, 2})
    band.keys(2, 5).should eq({2, 4})
    band.keys(5, 5).should eq({2, 4})
    AttentionBand.new(3).keys(4, 3).should eq({0, 1})
  end
end

describe "Tensor.attention with causal" do
  [CPU.default, SimDiscrete.default].each do |device|
    context "on #{device.class}" do
      it "has the composite's bits, forward and gradient, with and without a window" do
        q, k, v = band_qkv(device, 2, 3, 37, 8, 1)
        [nil, 0, 5, 36, 100].each do |window|
          band_results(q, k, v, true, window).should eq band_results(q, k, v, false, window)
        end
      end

      it "has the composite's bits for grouped heads stacked as rows" do
        q = Tensor.from(random_values(2 * 2 * 3 * 10 * 4, 2), [2, 2, 3 * 10, 4], device)
        k = Tensor.from(random_values(2 * 2 * 10 * 4, 3), [2, 2, 10, 4], device)
        v = Tensor.from(random_values(2 * 2 * 10 * 6, 4), [2, 2, 10, 6], device)
        [nil, 3].each do |window|
          band_results(q, k, v, true, window, 3).should eq band_results(q, k, v, false, window, 3)
        end
      end

      it "has the composite's bits for queries after cached positions" do
        q = Tensor.from(random_values(3 * 5 * 8, 5), [3, 5, 8], device)
        k = Tensor.from(random_values(3 * 12 * 8, 6), [3, 12, 8], device)
        v = Tensor.from(random_values(3 * 12 * 8, 7), [3, 12, 8], device)
        [nil, 4].each { |window| band_results(q, k, v, true, window).should eq band_results(q, k, v, false, window) }
      end

      it "keeps no scores: the output is a band op" do
        q, k, v = band_qkv(device, 1, 2, 16, 8, 8)
        output = Tensor.attention(q, k, v, scale: 0.5, causal: true)
        output.node.op.should eq Op::BandAttention
        output.node.srcs[3].node.op.should eq Op::BandStats
        output.node.srcs[3].shape.should eq [1, 2, 16, 2]
      end
    end
  end

  it "is the composite on BLAS, whose matmul adds in its own order" do
    q, k, v = band_qkv(BLAS.default, 2, 2, 20, 8, 9)
    Tensor.attention(q, k, v, scale: 0.5, causal: true).node.op.should_not eq Op::BandAttention
    band_results(q, k, v, true, 6).should eq band_results(q, k, v, false, 6)
  end

  it "has gradients that match finite differences" do
    check_gradients([[2, 6, 4], [2, 6, 4], [2, 6, 3]]) do |(q, k, v)|
      Tensor.attention(q, k, v, scale: 0.5, causal: true, window: 2)
    end
  end

  it "refuses a mask with causal, a window without it, and too few keys" do
    q = Tensor.from(random_values(16, 1), [4, 4])
    expect_raises(ArgumentError, /mask or causal/) { Tensor.attention(q, q, q, scale: 1, causal: true, mask: Tensor.causal_mask(4, 4)) }
    expect_raises(ArgumentError, /window needs causal/) { Tensor.attention(q, q, q, scale: 1, window: 2) }
    expect_raises(ShapeError, /at least as many keys/) { Tensor.attention(q, q.slice(0, 0, 2), q.slice(0, 0, 2), scale: 1, causal: true) }
  end
end

# Returns the output and the gradients of *x* and of every parameter of
# *attention*, called by the block on *x* under *mask*, as flat arrays.
private def module_results(attention : Module, x : Tensor, & : Tensor -> Tensor) : Array(Array(Float32))
  output = yield x
  weights = Tensor.from(random_values(output.size, 98), output.shape, x.device)
  grads = Tensomite.grad((output * weights).sum, [x] + attention.params.map(&.value))
  [output.to_a(Float32)] + grads.map(&.to_a(Float32))
end

# Returns the ops of *tensor*'s graph.
private def graph_ops(tensor : Tensor, seen = Set(Node).new) : Set(Op)
  ops = Set(Op).new
  return ops unless seen.add?(tensor.node)
  tensor.node.op.try { |op| ops << op }
  tensor.node.srcs.each { |src| ops.concat(graph_ops(src, seen)) }
  ops
end

describe "attention modules under a band" do
  [CPU.default, SimDiscrete.default].each do |device|
    context "on #{device.class}" do
      x = Tensor.from(random_values(2 * 19 * 32, 11), [2 * 19, 32], device)

      it "give CausalSelfAttention the mask's bits, forward and gradient" do
        attention = CausalSelfAttention.new(32, 4, rng: Random.new(3), device: device)
        [nil, 4].each do |window|
          band = module_results(attention, x) { |input| attention.call(input, AttentionBand.new(19, window)) }
          mask = module_results(attention, x) { |input| attention.call(input, Tensor.causal_mask(19, 19, device, window: window)) }
          band.should eq mask
        end
      end

      it "give GroupedQueryAttention the mask's bits, forward and gradient" do
        attention = GroupedQueryAttention.new(32, 4, 2, rng: Random.new(4), device: device)
        rope = RotaryEmbedding.new(8, 32, device: device)
        [nil, 4].each do |window|
          band = module_results(attention, x) { |input| attention.call(input, AttentionBand.new(19, window), rope) }
          mask = module_results(attention, x) { |input| attention.call(input, Tensor.causal_mask(19, 19, device, window: window), rope) }
          band.should eq mask
        end
      end

      it "fall back to the mask under dropout on the weights" do
        attention = CausalSelfAttention.new(32, 4, rng: Random.new(5), device: device)
        band = attention.call(x, AttentionBand.new(19), dropout: Dropout.new(0.2, seed: 7_u64)).to_a(Float32)
        mask = attention.call(x, Tensor.causal_mask(19, 19, device), dropout: Dropout.new(0.2, seed: 7_u64)).to_a(Float32)
        band.should eq mask
      end
    end
  end

  it "train GPT-2 and Llama through band ops when their attention form is Band" do
    ids = Tensor.from(Array.new(2 * 12) { |i| i % 50 }, [2, 12])
    gpt2 = GPT2.new(GPT2::Config.new(layers: 1, heads: 4, width: 32, context: 16, vocab: 50), Builder.new(rng: Random.new(1)))
    config = Llama::Config.new(layers: 1, heads: 4, kv_heads: 2, width: 32, hidden: 48, head_width: 8, context: 16, vocab: 50)
    llama = Llama.new(config, Builder.new(rng: Random.new(2), attention_form: :band))
    llama.attention_form.should eq AttentionForm::Band
    composite = {gpt2.call(ids), llama.tap(&.attention_form = :composite).call(ids)}
    composite.each { |logits| graph_ops(logits).should_not contain Op::BandAttention }
    gpt2.attention_form = :band
    llama.attention_form = :band
    band = {gpt2.call(ids), llama.call(ids)}
    band.each { |logits| graph_ops(logits).should contain Op::BandAttention }
    band.zip(composite) { |banded, masked| banded.to_a(Float32).should eq masked.to_a(Float32) }
    graph_ops(gpt2.call(ids, dropout: Dropout.new(0.1, seed: 1_u64))).should_not contain Op::BandAttention
  end
end
