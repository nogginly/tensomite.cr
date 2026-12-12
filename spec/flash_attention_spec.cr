require "./spec_helper"

describe "Tensor.attention with form: :flash" do
  [CPU.default, SimDiscrete.default].each do |device|
    context "on #{device.class}" do
      it "matches the composite within rounding, forward and gradient, with and without a window" do
        q, k, v = band_qkv(device, 2, 3, 37, 8, 1)
        [nil, 0, 5, 36, 100].each do |window|
          flash = band_results(q, k, v, true, window, form: AttentionForm::Flash)
          within_rounding(flash, band_results(q, k, v, false, window))
        end
      end

      it "matches the composite for grouped heads stacked as rows" do
        q = Tensor.from(random_values(2 * 2 * 3 * 10 * 4, 2), [2, 2, 3 * 10, 4], device)
        k = Tensor.from(random_values(2 * 2 * 10 * 4, 3), [2, 2, 10, 4], device)
        v = Tensor.from(random_values(2 * 2 * 10 * 6, 4), [2, 2, 10, 6], device)
        [nil, 3].each do |window|
          within_rounding(band_results(q, k, v, true, window, 3, AttentionForm::Flash), band_results(q, k, v, false, window, 3))
        end
      end

      it "matches the composite for queries after cached positions" do
        q = Tensor.from(random_values(3 * 5 * 8, 5), [3, 5, 8], device)
        k = Tensor.from(random_values(3 * 12 * 8, 6), [3, 12, 8], device)
        v = Tensor.from(random_values(3 * 12 * 8, 7), [3, 12, 8], device)
        [nil, 4].each do |window|
          within_rounding(band_results(q, k, v, true, window, form: AttentionForm::Flash), band_results(q, k, v, false, window))
        end
      end

      it "matches the composite where the maximum keeps rising" do
        values = (0...64 * 4).map { |i| (i // 4).to_f32 / 8 }
        q = Tensor.from(Array.new(64 * 4, 1f32), [64, 4], device)
        k = Tensor.from(values, [64, 4], device)
        v = Tensor.from(random_values(64 * 4, 8), [64, 4], device)
        within_rounding(band_results(q, k, v, true, form: AttentionForm::Flash), band_results(q, k, v, false))
      end

      it "gives the same bits run after run" do
        q, k, v = band_qkv(device, 2, 2, 29, 8, 9)
        first = band_results(q, k, v, true, 7, form: AttentionForm::Flash)
        band_results(q, k, v, true, 7, form: AttentionForm::Flash).should eq first
      end

      it "sweeps once forward and reuses the band's gradient ops" do
        q, k, v = band_qkv(device, 1, 2, 16, 8, 10)
        output = Tensor.attention(q, k, v, scale: 0.5, causal: true, form: :flash)
        output.shape.should eq [1, 2, 16, 8]
        output.node.op.should eq Op::FlashAttention
        output.node.shape.should eq [1, 2, 16, 10]
        grads = Tensomite.grad(output.sum, [q, k, v])
        ops = grads.flat_map { |grad| flash_graph_ops(grad).to_a }.to_set
        ops.should contain Op::BandQueryGrad
        ops.should contain Op::BandKeyValueGrad
        ops.should_not contain Op::BandStats
        ops.should_not contain Op::BandRowGrad
      end
    end
  end

  it "has gradients that match finite differences" do
    check_gradients([[2, 6, 4], [2, 6, 4], [2, 6, 3]]) do |(q, k, v)|
      Tensor.attention(q, k, v, scale: 0.5, causal: true, window: 2, form: :flash)
    end
  end

  it "is the band's or the composite's in those forms" do
    q, k, v = band_qkv(CPU.default, 1, 2, 12, 8, 11)
    Tensor.attention(q, k, v, scale: 0.5, causal: true, form: :band).node.op.should eq Op::BandAttention
    composite = Tensor.attention(q, k, v, scale: 0.5, causal: true, form: :composite)
    flash_graph_ops(composite).should_not contain Op::BandAttention
    band_results(q, k, v, true, 3, form: AttentionForm::Composite).should eq band_results(q, k, v, false, 3)
  end

  it "falls back to the composite on BLAS" do
    q, k, v = band_qkv(BLAS.default, 1, 2, 12, 8, 12)
    flash_graph_ops(Tensor.attention(q, k, v, scale: 0.5, causal: true, form: :flash)).should_not contain Op::FlashAttention
    band_results(q, k, v, true, 3, form: AttentionForm::Flash).should eq band_results(q, k, v, false, 3)
  end

  it "refuses a form without causal" do
    q = Tensor.from(random_values(16, 1), [4, 4])
    expect_raises(ArgumentError, /form needs causal/) { Tensor.attention(q, q, q, scale: 1, form: :flash) }
  end
end

# Returns the ops of *tensor*'s graph.
private def flash_graph_ops(tensor : Tensor, seen = Set(Node).new) : Set(Op)
  ops = Set(Op).new
  return ops unless seen.add?(tensor.node)
  tensor.node.op.try { |op| ops << op }
  tensor.node.srcs.each { |src| ops.concat(flash_graph_ops(src, seen)) }
  ops
end
