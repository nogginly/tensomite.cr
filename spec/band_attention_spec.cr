require "./spec_helper"

# Returns queries, keys and values `[batch, heads, length, width]` as
# `CausalSelfAttention` makes them: thirds of one `[batch * length, 3 *
# heads * width]` array, each split into heads, so strided.
def band_qkv(device : Device, batch : Int32, heads : Int32, length : Int32, width : Int32, seed : Int32) : Array(Tensor)
  joined = Tensor.from(random_values(batch * length * 3 * heads * width, seed), [batch * length, 3 * heads * width], device)
  (0..2).map do |part|
    joined.slice(1, part * heads * width, (part + 1) * heads * width)
      .reshape([batch, length, heads, width]).permute([0, 2, 1, 3])
  end
end

# Returns the outputs and the gradients of q, k and v, as flat arrays, of
# attention under *band*, fused when *causal* and as the composite with the
# band's mask otherwise, for a loss of the output times fixed weights.
def band_results(q : Tensor, k : Tensor, v : Tensor, causal : Bool, window : Int32? = nil, group : Int32 = 1) : Array(Array(Float32))
  scale = 1 / Math.sqrt(q.shape[-1])
  output = if causal
             Tensor.attention(q, k, v, scale: scale, causal: true, window: window, group: group)
           else
             length = q.shape[-2] // group
             mask = Tensor.causal_mask(length, k.shape[-2], q.device, window: window)
             mask = mask.expand([group, length, k.shape[-2]]).reshape([group * length, k.shape[-2]]) if group > 1
             Tensor.attention(q, k, v, scale: scale, mask: mask)
           end
  weights = Tensor.from(random_values(output.size, 99), output.shape, q.device)
  grads = Tensomite.grad((output * weights).sum, [q, k, v])
  [output.to_a(Float32)] + grads.map(&.to_a(Float32))
end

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
