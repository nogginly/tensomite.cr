require "./spec_helper"

private def tiny_gpt2(device : Device) : GPT2
  GPT2.new(GPT2::Config.new(layers: 2, heads: 4, width: 32, context: 64, vocab: 50), Builder.new(rng: Random.new(1), device: device))
end

private def tiny_llama(device : Device) : Llama
  config = Llama::Config.new(layers: 2, heads: 4, kv_heads: 2, width: 32, hidden: 48, head_width: 8, context: 64, vocab: 50)
  Llama.new(config, Builder.new(rng: Random.new(2), device: device)).merge_projections
end

# Returns the largest difference between *got* and *expected*, relative to
# *expected*'s largest magnitude.
private def relative_error(got : Array(Float32), expected : Array(Float32)) : Float32
  got.size.should eq expected.size
  scale = Math.max(expected.max_of(&.abs), 1e-6_f32)
  got.zip(expected).max_of { |(a, b)| (a - b).abs } / scale
end

IDS = [3, 14, 15, 9, 26, 5, 35, 8]

describe "Module#to(dtype)" do
  it "converts every float parameter and back" do
    model = tiny_gpt2(CPU.default)
    model.to(DType::BF16).params.map(&.value.dtype).uniq!.should eq [DType::BF16]
    model.to(DType::F32).params.map(&.value.dtype).uniq!.should eq [DType::F32]
  end

  it "rejects dtypes other than F32, BF16 and F16" do
    expect_raises(DTypeError, /not Q8_0/) { tiny_gpt2(CPU.default).to(DType::Q8_0) }
  end

  it "keeps a quantised module in F32" do
    model = tiny_gpt2(CPU.default).quantize(DType::Q8_0)
    expect_raises(DTypeError, /quantised weights computes in F32/) { model.to(DType::BF16) }
    model.to(DType::F32).should be model
  end
end

describe "Tensor#matmul into F32" do
  (DEVICES + GPUS).each do |device|
    {DType::BF16, DType::F16}.each do |dtype|
      it "keeps the F32 sums of #{dtype} operands on #{device.class}" do
        rng = Random.new(4)
        a = Tensor.from(Array(Float32).new(5 * 70) { rng.rand(-1f32...1f32) }, [5, 70], device).to(dtype)
        b = Tensor.from(Array(Float32).new(70 * 9) { rng.rand(-1f32...1f32) }, [70, 9], device).to(dtype)
        bias = Tensor.from(Array(Float32).new(9) { rng.rand(-1f32...1f32) }, [9], device).to(dtype)
        product = a.matmul(b, bias, dtype: DType::F32)
        product.dtype.should eq DType::F32
        expected = a.to(DType::F32).matmul(b.to(DType::F32), bias.to(DType::F32)).to_a(Float32)
        product.to_a(Float32).should eq expected
      end
    end
  end

  it "rejects any other dtype" do
    a = Tensor.zeros([2, 2])
    expect_raises(DTypeError, /not BF16/) { a.matmul(a, dtype: DType::BF16) }
    expect_raises(DTypeError, /not I32/) { a.to(DType::BF16).matmul(a.to(DType::BF16), dtype: DType::I32) }
  end

  it "passes 16-bit gradients back to its 16-bit operands" do
    a = Tensor.from([1f32, 2f32, 3f32, 4f32], [2, 2]).to(DType::BF16).realize.detach
    grads = Tensomite.grad(a.matmul(a, dtype: DType::F32).sum, [a])
    grads.first.dtype.should eq DType::BF16
    wide = Tensomite.grad(a.to(DType::F32).matmul(a.to(DType::F32)).sum, [a]).first
    grads.first.to(DType::F32).to_a(Float32).should eq wide.to(DType::F32).to_a(Float32)
  end
end

describe "Tensor.causal_mask in 16 bits" do
  it "holds the same zeros and -∞" do
    mask = Tensor.causal_mask(3, 4, dtype: DType::BF16)
    mask.dtype.should eq DType::BF16
    mask.to(DType::F32).to_a(Float32).should eq Tensor.causal_mask(3, 4).to_a(Float32)
  end
end

describe "Models in 16 bits" do
  (DEVICES + GPUS).each do |device|
    {DType::BF16, DType::F16}.each do |dtype|
      {"GPT2" => ->(d : Device) { tiny_gpt2(d).as(Generative) }, "Llama" => ->(d : Device) { tiny_llama(d).as(Generative) }}.each do |name, build|
        it "runs #{name} in #{dtype} on #{device.class}, with F32 logits near F32's and a #{dtype} cache" do
          expected = build.call(device).forward(IDS, build.call(device).new_cache).to_a(Float32)
          model = build.call(device)
          model.as(Module).to(dtype)
          model.compute_dtype.should eq dtype
          cache = model.new_cache
          logits = model.forward(IDS[0, 5], cache)
          logits.dtype.should eq DType::F32
          rest = IDS[5..].flat_map { |id| model.forward([id], cache).to_a(Float32) }
          relative_error(logits.to_a(Float32) + rest, expected).should be < 0.05
          cache.layers.first.keys.as(Tensor).dtype.should eq dtype
          batch = model.new_batch_cache(2)
          last = model.forward_last([IDS[0, 3], IDS[3, 4]], batch)
          last.dtype.should eq DType::F32
          last.shape.should eq [2, 50]
          alone = build.call(device).forward_last(IDS[3, 4], build.call(device).new_cache).to_a(Float32)
          relative_error(last.to_a(Float32)[50, 50], alone).should be < 0.05
        end
      end
    end
  end
end

describe "Loading in 16 bits" do
  dir = "#{__DIR__}/fixtures/tiny_llama"

  it "loads a Llama's F32 safetensors into BF16, near its F32 logits" do
    expected = Llama.load(dir).forward(IDS, Llama.load(dir).new_cache).to_a(Float32)
    model = Llama.load(dir, dtype: DType::BF16)
    model.params.map(&.value.dtype).uniq!.should eq [DType::BF16]
    relative_error(model.forward(IDS, model.new_cache).to_a(Float32), expected).should be < 0.05
  end

  it "loads a Llama's F16 GGUF in F16 with the file's bits, and in F32 as before" do
    file = GGUF.open("#{dir}/model-f16.gguf")
    half = Llama.load(file, dtype: DType::F16)
    half.params.map(&.value.dtype).uniq!.should eq [DType::F16]
    weight = half.named_params["model.embed_tokens.weight"].value
    weight.to(DType::F32).to_a(Float32).should eq file["token_embd.weight"].to(DType::F32).to_a(Float32)
    Llama.load(file).params.map(&.value.dtype).uniq!.should eq [DType::F32]
  end

  it "loads GPT-2 in F16 from its F32 safetensors" do
    path = "#{__DIR__}/fixtures/tiny_gpt2/model.safetensors"
    model = GPT2.load(path, heads: 2, dtype: DType::F16)
    model.params.map(&.value.dtype).uniq!.should eq [DType::F16]
    expected = GPT2.load(path, heads: 2).forward(IDS, GPT2.load(path, heads: 2).new_cache).to_a(Float32)
    relative_error(model.forward(IDS, model.new_cache).to_a(Float32), expected).should be < 0.05
  end
end

# A sequence that a small model learns part of in a few dozen steps.
LEARNABLE = Array.new(600) { |i| (i * i // 3 + i * 7) % 50 }

# The most a tiny GPT-2's training loss in 16 bits may differ from `F32`'s at any
# of 40 steps, while the loss falls from 3.9 to 2.2.
CURVE_TOLERANCE = 0.01

# Returns the loss at each of 40 steps of a tiny GPT-2 trained in *dtype*.
private def loss_curve(device : Device, dtype : DType) : Array(Float32)
  model = tiny_gpt2(device).to(dtype)
  optimizer = AdamW.new(model.params, lr: 3e-3)
  Array.new(40) do |step|
    starts = Array.new(2) { |row| (step * 37 + row * 131) % 500 }
    inputs = Tensor.from(starts.flat_map { |start| LEARNABLE[start, 16] }, [2, 16], device: device)
    targets = Tensor.from(starts.flat_map { |start| LEARNABLE[start + 1, 16] }, [32], device: device)
    optimizer.step(model.call(inputs).cross_entropy(targets))
  end
end

# Without `SimDiscrete`, which runs the CPU's kernels.
describe "Training in 16 bits" do
  (DEVICES + GPUS).reject(SimDiscrete).each do |device|
    it "follows F32's loss curve on #{device.class}" do
      wide = loss_curve(device, DType::F32)
      wide.last.should be < wide.first - 1
      [DType::BF16, DType::F16].each do |dtype|
        loss_curve(device, dtype).zip(wide) { |narrow, expected| narrow.should be_close(expected, CURVE_TOLERANCE) }
      end
    end
  end
end
