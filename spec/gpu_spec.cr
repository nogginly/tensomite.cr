require "./spec_helper"

# Returns a tensor of *shape* with seeded random values in [lo, hi) on *device*.
private def random(device : Device, shape : Array(Int32), seed : Int32, lo = -1f32, hi = 1f32) : Tensor
  rng = Random.new(seed)
  Tensor.from(Array(Float32).new(shape.product(1)) { rng.rand(lo...hi) }, shape, device)
end

# Returns the number of ops *device* has run on the host instead of its own kernels.
private def host_ops(device : Device) : Int32
  {% if flag?(:darwin) && flag?(:aarch64) %}
    return device.host_ops if device.is_a?(Metal)
  {% end %}
  {% if flag?(:cuda) %}
    return device.host_ops if device.is_a?(CUDA)
  {% end %}
  0
end

# Ops whose GPU results must equal the CPU's bit for bit: IEEE arithmetic and
# comparisons are exact whatever the device, and these GPU kernels add in the
# host's order. A sum is exact only over one chunk (16 elements) or less. Inputs cover dense, transposed,
# broadcast and sliced views.
EXACT = {
  "kernel"                                => ->(d : Device) { Kernels::SPEC_AXPB.call(random(d, [3, 4], 1), random(d, [4], 2), random(d, [3, 1], 3)) },
  "kernel with a scalar and a sliced row" => ->(d : Device) { Kernels::SPEC_AXPB.call(random(d, [2, 3, 4], 1), Tensor.scalar(1.5, DType::F32, d), random(d, [3, 4], 2).slice(0, 2, 3)) },
  "mul by a scalar"                       => ->(d : Device) { random(d, [3, 4, 5], 1) * Tensor.scalar(-0.75, DType::F32, d) },
  "dropout"                               => ->(d : Device) { random(d, [37, 41], 1).transpose.dropout(0.3, seed: 0x1234_5678_9abc_u64) },
  "add"                                   => ->(d : Device) { random(d, [5, 7], 1) + random(d, [7], 2) },
  "sub"                                   => ->(d : Device) { random(d, [7, 5], 1).transpose - random(d, [5, 1], 2) },
  "mul"                                   => ->(d : Device) { random(d, [5, 9], 1).slice(1, 2, 9) * random(d, [5, 7], 2) },
  "maximum"                               => ->(d : Device) { random(d, [3, 4, 5], 1).maximum(random(d, [4, 5], 2)) },
  "greater_equal"                         => ->(d : Device) { random(d, [6, 6], 1).greater_equal(random(d, [6, 6], 2).transpose) },
  "copy"                                  => ->(d : Device) { random(d, [4, 5, 6], 1).permute([2, 0, 1]).contiguous },
  "scalar"                                => ->(d : Device) { random(d, [5, 5], 1) * 0.5 - 2 },
  "sum"                                   => ->(d : Device) { random(d, [6, 7], 1).transpose.sum(1) },
  "short sum over all"                    => ->(d : Device) { random(d, [2, 2, 4], 1).slice(2, 1, 4).sum },
  "max"                                   => ->(d : Device) { random(d, [6, 7], 1).max(0, keepdims: true) },
  "max over all"                          => ->(d : Device) { random(d, [4, 6], 1).transpose.max },
  "max of long rows"                      => ->(d : Device) { random(d, [3, 1000], 1).max(1) },
  "max of a long column"                  => ->(d : Device) { random(d, [700, 3], 1).max(0) },
  "cat"                                   => ->(d : Device) { Tensor.cat([random(d, [2, 3], 1), random(d, [4, 3], 2)], 0) },
  "cat of views"                          => ->(d : Device) { Tensor.cat([random(d, [3, 2], 1).transpose, random(d, [2], 2).reshape([2, 1]).expand([2, 3])], 1) },
  "pick"                                  => ->(d : Device) { random(d, [5, 7], 1).transpose.pick(Tensor.from([4, 0, 2, 2, -1, 3, 1], [7], d), ignore: -1) },
  "place"                                 => ->(d : Device) { random(d, [6], 1).place(Tensor.from([2, -1, 0, 2, 4, 1], [6], d), 5, ignore: -1) },
  "gather"                                => ->(d : Device) { random(d, [5, 4], 1).gather(Tensor.from([4, 0, 2, 2], [4], d)) },
  "gather 2-D ids"                        => ->(d : Device) { random(d, [6, 3], 1).transpose.contiguous.transpose.gather(Tensor.from([5, 1, 0, 5], [2, 2], d)) },
  "write of a view"                       => ->(d : Device) { random(d, [4, 6], 1).write(random(d, [3, 4], 2).transpose, 1, 2) },
  "scatter_add"                           => ->(d : Device) {
    table = random(d, [5, 3], 1)
    Tensomite.grad((table.gather(Tensor.from([1, 3, 1, 4, 1], [5], d)) * random(d, [5, 3], 2)).sum, [table]).first
  },
  "scatter_add of one column" => ->(d : Device) {
    table = random(d, [40, 1], 1)
    Tensomite.grad((table.gather(Tensor.from([7, 0, 39, 7, 12, 7], [6], d)) * random(d, [6, 1], 2)).sum, [table]).first
  },
  "unview of expand" => ->(d : Device) {
    bias = random(d, [4], 1)
    Tensomite.grad(((random(d, [3, 4], 2) + bias) * random(d, [3, 4], 3)).sum, [bias]).first
  },
  "unview of two expanded axes" => ->(d : Device) {
    bias = random(d, [1, 4, 1], 1)
    Tensomite.grad(((random(d, [3, 4, 5], 2) + bias) * random(d, [3, 4, 5], 3)).sum, [bias]).first
  },
  "unview of slice and transpose" => ->(d : Device) {
    x = random(d, [4, 6], 1)
    Tensomite.grad((x.transpose.slice(0, 1, 5) * random(d, [4, 4], 2)).sum, [x]).first
  },
  "unview of a broadcast batch" => ->(d : Device) {
    x = random(d, [3, 1, 2], 1)
    Tensomite.grad((x.expand([3, 4, 2]).permute([1, 2, 0]) * random(d, [4, 2, 3], 2)).sum, [x]).first
  },
}

# Matrix products and long sums, which GPUs may split and so add in a different
# order (Decisions S and X). The inputs give sums of hundreds of terms, hence
# the wider bound.
SPLIT = {
  "sum over 36 elements"  => ->(d : Device) { random(d, [3, 4, 5], 1).slice(2, 1, 4).sum },
  "sum of long rows"      => ->(d : Device) { random(d, [3, 768], 1).sum(1) },
  "sum over all"          => ->(d : Device) { random(d, [50, 100], 1).transpose.sum },
  "mean of a long column" => ->(d : Device) { random(d, [500, 4], 1).mean(0) },
  "matmul"                => ->(d : Device) { random(d, [2, 5, 6], 1).matmul(random(d, [6, 3], 2)) },
  "matmul of transposes"  => ->(d : Device) { random(d, [6, 5], 1).transpose.matmul(random(d, [7, 6], 2).transpose) },
  "matrix by vector"      => ->(d : Device) { random(d, [1, 64], 1).matmul(random(d, [64, 33], 2)) },
  "broadcast batch"       => ->(d : Device) { random(d, [4, 5], 1).matmul(random(d, [3, 5, 2], 2)) },
  "attention shapes"      => ->(d : Device) { random(d, [2, 3, 8], 1).matmul(random(d, [2, 5, 8], 2).transpose) },
  "long k"                => ->(d : Device) { random(d, [3, 300], 1).matmul(random(d, [300, 40], 2)) },
  "matmul with a bias"    => ->(d : Device) { random(d, [3, 300], 1).matmul(random(d, [300, 40], 2), random(d, [40], 3)) },
}

# Ops whose GPU results may differ in the last bits: division and transcendental
# functions, whose rounding is the GPU maths library's (Decision K, level 3).
CLOSE = {
  "div"                                           => ->(d : Device) { random(d, [5, 7], 1) / random(d, [5, 7], 2, 0.5f32, 2f32) },
  "exp"                                           => ->(d : Device) { random(d, [5, 7], 1, -4f32, 4f32).exp },
  "log"                                           => ->(d : Device) { random(d, [7, 5], 1, 0.01f32, 10f32).transpose.log },
  "tanh"                                          => ->(d : Device) { random(d, [5, 7], 1, -3f32, 3f32).tanh },
  "sqrt"                                          => ->(d : Device) { random(d, [5, 7], 1, 0f32, 10f32).sqrt },
  "softmax"                                       => ->(d : Device) { random(d, [4, 9], 1, -5f32, 5f32).softmax },
  "layernorm"                                     => ->(d : Device) { random(d, [4, 8], 1).layernorm(random(d, [8], 2), random(d, [8], 3)) },
  "gelu"                                          => ->(d : Device) { random(d, [4, 8], 1, -3f32, 3f32).gelu },
  "sigmoid"                                       => ->(d : Device) { random(d, [4, 8], 1, -6f32, 6f32).sigmoid },
  "rsqrt"                                         => ->(d : Device) { random(d, [4, 8], 1, 0.1f32, 10f32).rsqrt },
  "square and relu"                               => ->(d : Device) { random(d, [4, 8], 1).square + random(d, [4, 8], 2).relu },
  "log_softmax"                                   => ->(d : Device) { random(d, [4, 9], 1, -5f32, 5f32).log_softmax },
  "long rows"                                     => ->(d : Device) { random(d, [3, 700], 1, -5f32, 5f32).softmax },
  "long layernorm"                                => ->(d : Device) { random(d, [3, 768], 1).layernorm(random(d, [768], 2), random(d, [768], 3)) },
  "cross_entropy ignoring rows, and its gradient" => ->(d : Device) {
    logits = random(d, [64, 10], 1)
    loss = logits.cross_entropy(Tensor.from(Array.new(64) { |i| i % 5 == 0 ? -1 : (i * 3) % 10 }, [64], d), ignore_index: -1)
    Tensor.cat([loss.reshape([1]), Tensomite.grad(loss, [logits]).first.reshape([640])], 0)
  },
  "cross_entropy's gradient" => ->(d : Device) {
    logits = random(d, [64, 10], 1)
    Tensomite.grad(logits.cross_entropy(Tensor.from(Array.new(64) { |i| (i * 7) % 10 }, [64], d)), [logits]).first
  },
  "kernel with exp, log and sqrt"            => ->(d : Device) { Kernels::SPEC_MIXED.call(random(d, [4, 5], 1), random(d, [5, 4], 2).transpose) },
  "gradient of a row broadcast over 12 rows" => ->(d : Device) {
    row = random(d, [7], 2)
    Tensomite.grad((random(d, [12, 7], 1) * row).sum, [row]).first
  },
  "gradient" => ->(d : Device) {
    w = random(d, [4, 3], 1)
    Tensomite.grad((random(d, [2, 4], 2).matmul(w).tanh * 3).sum, [w]).first
  },
}

describe "GPU devices against the CPU" do
  pending "no GPU on this machine" if GPUS.empty?

  GPUS.each do |gpu|
    describe gpu.class do
      it "builds causal attention as band ops where it fuses them, with the composite's bits" do
        q, k, v = (1..3).map { |seed| random(gpu, [2, 12, 8], seed) }
        fused = Tensor.attention(q, k, v, scale: 0.5, causal: true, window: 4)
        (fused.node.op == Op::BandAttention).should eq gpu.fuses_band_attention?(8, 8)
        composite = Tensor.attention(q, k, v, scale: 0.5, mask: Tensor.causal_mask(12, 12, gpu, window: 4))
        fused.to_a(Float32).should eq composite.to_a(Float32)
      end

      it "gives cross-entropy the composite's bits, loss and gradient, as fused ops" do
        cross_entropy_cases(gpu).each { |(fused, composite)| fused.should eq composite }
      end

      it "raises for a cross-entropy target out of range, forward and gradient" do
        logits = random(gpu, [3, 4], 1)
        targets = Tensor.from([0, 4, 1], [3], gpu)
        expect_raises(ExecutionError, /index 4 out of range/) { logits.cross_entropy(targets).realize }
        loss = (logits * 1f32).cross_entropy(targets, reduction: :none)
        grad = Tensomite.grad(loss.sum, [logits]).first
        expect_raises(ExecutionError, /index 4 out of range/) { grad.realize }
      end

      it "gives causal attention the composite's bits, forward and gradient" do
        q, k, v = band_qkv(gpu, 2, 2, 100, 8, 1)
        [nil, 0, 20, 70].each do |window|
          band_results(q, k, v, true, window).should eq band_results(q, k, v, false, window)
        end
      end

      it "gives grouped heads and cached positions the composite's bits" do
        q = Tensor.from(random_values(2 * 3 * 40 * 16, 2), [2, 3 * 40, 16], gpu)
        k = Tensor.from(random_values(2 * 50 * 16, 3), [2, 50, 16], gpu)
        v = Tensor.from(random_values(2 * 50 * 24, 4), [2, 50, 24], gpu)
        [nil, 9].each do |window|
          band_results(q, k, v, true, window, 3).should eq band_results(q, k, v, false, window, 3)
        end
      end

      it "gives causal attention the composite's bits for heads 128 wide" do
        q, k, v = band_qkv(gpu, 1, 1, 70, 128, 5)
        band_results(q, k, v, true, 33).should eq band_results(q, k, v, false, 33)
      end

      it "gives causal attention over more than 4,096 keys the composite's bits" do
        q = Tensor.from(random_values(3 * 4, 6), [3, 4], gpu)
        k = Tensor.from(random_values(4200 * 4, 7), [4200, 4], gpu)
        v = Tensor.from(random_values(4200 * 4, 8), [4200, 4], gpu)
        band_results(q, k, v, true).should eq band_results(q, k, v, false)
      end

      it "builds flash attention as one op where it fuses it" do
        q, k, v = (1..3).map { |seed| random(gpu, [2, 12, 8], seed) }
        flash = Tensor.attention(q, k, v, scale: 0.5, causal: true, window: 4, form: :flash)
        (flash.node.op == Op::FlashAttention).should eq gpu.fuses_flash_attention?(8, 8)
        within_rounding([flash.to_a(Float32)], [Tensor.attention(q, k, v, scale: 0.5, causal: true, window: 4).to_a(Float32)])
      end

      it "gives flash attention the composite's results within rounding, forward and gradient" do
        q, k, v = band_qkv(gpu, 2, 2, 100, 8, 1)
        [nil, 0, 20, 70].each do |window|
          within_rounding(band_results(q, k, v, true, window, form: AttentionForm::Flash), band_results(q, k, v, false, window))
        end
      end

      it "gives flash attention over grouped heads, cached positions and wide heads the composite's results within rounding" do
        q = Tensor.from(random_values(2 * 3 * 40 * 16, 2), [2, 3 * 40, 16], gpu)
        k = Tensor.from(random_values(2 * 50 * 16, 3), [2, 50, 16], gpu)
        v = Tensor.from(random_values(2 * 50 * 24, 4), [2, 50, 24], gpu)
        [nil, 9].each do |window|
          within_rounding(band_results(q, k, v, true, window, 3, AttentionForm::Flash), band_results(q, k, v, false, window, 3))
        end
        q, k, v = band_qkv(gpu, 1, 1, 70, 128, 5)
        within_rounding(band_results(q, k, v, true, 33, form: AttentionForm::Flash), band_results(q, k, v, false, 33))
      end

      it "gives flash attention a rising maximum and the same bits run after run" do
        q = Tensor.from(Array.new(80 * 4, 1f32), [80, 4], gpu)
        k = Tensor.from((0...80 * 4).map { |i| (i // 4).to_f32 / 8 }, [80, 4], gpu)
        v = Tensor.from(random_values(80 * 4, 8), [80, 4], gpu)
        first = band_results(q, k, v, true, form: AttentionForm::Flash)
        within_rounding(first, band_results(q, k, v, false))
        band_results(q, k, v, true, form: AttentionForm::Flash).should eq first
      end

      EXACT.each do |name, build|
        it "matches #{name} exactly" do
          actual = build.call(gpu)
          expected = build.call(CPU.default)
          actual.shape.should eq expected.shape
          actual.to_a(Float32).should eq expected.to_a(Float32)
        end
      end

      SPLIT.each do |name, build|
        it "matches #{name} within 1e-5 relative error" do
          actual = build.call(gpu).to_a(Float32)
          expected = build.call(CPU.default).to_a(Float32)
          actual.size.should eq expected.size
          actual.zip(expected) { |a, e| a.should be_close(e, 1e-5 * Math.max(1f32, e.abs)) }
        end
      end

      CLOSE.each do |name, build|
        it "matches #{name} within 1e-6 relative error" do
          actual = build.call(gpu).to_a(Float32)
          expected = build.call(CPU.default).to_a(Float32)
          actual.size.should eq expected.size
          actual.zip(expected) { |a, e| a.should be_close(e, 1e-6 * Math.max(1f32, e.abs)) }
        end
      end

      it "computes a scaled, masked softmax and its gradient exactly as its composite does" do
        x, w = random(gpu, [2, 3, 40, 40], 4), random(gpu, [2, 3, 40, 40], 5)
        mask = Tensor.causal_mask(40, 40, gpu)
        y = x.softmax(scale: 0.35, mask: mask)
        dx = Tensomite.grad((y * w).sum, [x]).first
        y.to_a(Float32).should eq (x * 0.35 + mask).softmax.to_a(Float32)
        dz = y * (w - (w * y).sum(-1, keepdims: true))
        dx.to_a(Float32).should eq (dz * 0.35).to_a(Float32)
        xt = x.transpose
        xt.softmax(scale: 0.35).to_a(Float32).should eq (xt * 0.35).softmax.to_a(Float32)
      end

      it "computes log_softmax's gradient exactly as its composite does, short rows and long" do
        [{[6, 40], 10}, {[3, 5000], 12}].each do |(shape, seed)|
          x, w = random(gpu, shape, seed), random(gpu, shape, seed + 1)
          y = x.log_softmax
          dx = Tensomite.grad((y * w).sum, [x]).first
          dx.to_a(Float32).should eq (w - y.exp * w.sum(-1, keepdims: true)).to_a(Float32)
        end
      end

      it "computes layernorm's gradients exactly as its composite does" do
        x, w, b, g = random(gpu, [6, 40], 6), random(gpu, [40], 7), random(gpu, [40], 8), random(gpu, [6, 40], 9)
        dx, dw = Tensomite.grad((x.layernorm(w, b) * g).sum, [x, w])
        centred = x - x.mean(-1, keepdims: true)
        std = ((centred * centred).mean(-1, keepdims: true) + 1e-5).sqrt
        normalised = centred / std
        scaled = g * w
        expected = (scaled - scaled.mean(-1, keepdims: true) - normalised * (scaled * normalised).mean(-1, keepdims: true)) / std
        composite_dw = Tensomite.grad(((normalised * w + b) * g).sum, [w]).first
        dx.to_a(Float32).should eq expected.to_a(Float32)
        dw.to_a(Float32).should eq composite_dw.to_a(Float32)
      end

      it "trains an attention model with AdamW as the CPU does" do
        # Five steps of embedding, attention, GELU MLP and cross-entropy, so that
        # every op of training a GPT, forward and backward, runs on the device.
        losses = ->(device : Device) do
          rng = Random.new(3)
          embedding = Embedding.new(11, 8, rng: rng, device: device)
          attention = CausalSelfAttention.new(8, 2, rng: rng, device: device)
          mlp = Sequential.new(Linear.new(8, 16, rng: rng, device: device), Activation.gelu, Linear.new(16, 11, rng: rng, device: device))
          optimizer = AdamW.new(embedding.params + attention.params + mlp.params, lr: 1e-2, weight_decay: 0.1)
          ids = Tensor.from([3, 1, 4, 1, 5, 9, 2, 6], [8], device)
          targets = Tensor.from([1, 4, 1, 5, 9, 2, 6, 5], [8], device)
          mask = Tensor.causal_mask(8, 8, device)
          Array.new(5) { optimizer.step(mlp.call(attention.call(embedding.call(ids), mask)).cross_entropy(targets)) }
        end
        expected = losses.call(CPU.default)
        expected.last.should be < expected.first
        losses.call(gpu).zip(expected) { |a, e| a.should be_close(e, 1e-5 * Math.max(1f32, e.abs)) }
      end

      it "picks cross_entropy's targets on the device, with no op on the host" do
        logits = random(gpu, [32, 50], 3)
        targets = Tensor.from(Array.new(32) { |i| i % 4 == 0 ? -1 : (i * 7) % 50 }, [32], gpu)
        before = host_ops(gpu)
        Tensomite.grad(logits.cross_entropy(targets, ignore_index: -1), [logits]).first.realize
        host_ops(gpu).should eq before
      end

      it "raises for a target out of range when realised" do
        logits = random(gpu, [2, 3], 3)
        expect_raises(ExecutionError, /index 3 out of range/) { logits.pick(Tensor.from([0, 3], [2], gpu)).realize }
      end

      it "sums an Unview of more than 16 repeats with the bits of its own Sum, within 1e-5 of the host" do
        x, row = random(gpu, [512, 40], 1), random(gpu, [40], 2)
        dx = Tensomite.grad((x * row).sum, [row]).first
        scalar = random(gpu, [1], 3)
        ds = Tensomite.grad((x * scalar.expand([512, 40])).sum, [scalar]).first
        dx.to_a(Float32).should eq x.sum(0).to_a(Float32)
        ds.to_a(Float32).should eq x.sum.reshape([1]).to_a(Float32)
        host = x.to(CPU.default).sum(0).to_a(Float32)
        dx.to_a(Float32).zip(host) { |a, e| a.should be_close(e, 1e-5 * Math.max(1f32, e.abs)) }
      end

      it "sums more than 4,096 elements in spans, keeping the bits when padded with zeros" do
        x = random(gpu, [10_000], 6)
        padded = Tensor.cat([x, Tensor.zeros([3_000], device: gpu)], 0)
        padded.sum.to_a(Float32).should eq x.sum.to_a(Float32)
        x.sum.to_a(Float32).first.should be_close(x.to(CPU.default).sum.to_a(Float32).first, 1e-3)
      end

      it "sums a row broadcast over 9,000 rows, three spans, with the bits of its own Sum" do
        x, row = random(gpu, [9_000, 40], 7), random(gpu, [40], 8)
        dx = Tensomite.grad((x * row).sum, [row]).first
        dx.to_a(Float32).should eq x.sum(0).to_a(Float32)
        host = x.to(CPU.default).sum(0).to_a(Float32)
        dx.to_a(Float32).zip(host) { |a, e| a.should be_close(e, 1e-3) }
      end

      it "sums a sliced scalar broadcast over a large tensor, as a per-layer scalar's gradient" do
        lambdas, x = random(gpu, [8], 4), random(gpu, [256, 64], 5)
        grads = Tensomite.grad((x * lambdas.slice(0, 3, 4)).sum, [lambdas]).first.to_a(Float32)
        grads[3].should eq x.sum.to_a(Float32).first
        (grads[0, 3] + grads[4, 4]).should eq Array.new(7, 0f32)
      end

      it "raises for an id out of range when realised" do
        table = Tensor.from(f32(1, 2, 3, 4), [2, 2], gpu)
        result = table.gather(Tensor.from([0, 2], [2], gpu))
        expect_raises(ExecutionError, /index 2 out of range for 2 rows/) { result.realize }
        (table * 2).to_a(Float32).should eq f32(2, 4, 6, 8)
      end

      it "raises for the first id out of range when scattering into one column" do
        rows = Tensor.from(f32(1, 2, 3, 4), [4, 1], gpu)
        result = rows.scatter_add_rows(Tensor.from([1, 5, 2, 9], [4], gpu), 3)
        expect_raises(ExecutionError, /index 5 out of range for 3 rows/) { result.realize }
      end

      it "reads data back through map, download and to" do
        t = Tensor.from(f32(1, 2, 3), [3], gpu) * 2
        t.to_a(Float32).should eq f32(2, 4, 6)
        t.to(CPU.default).to_a(Float32).should eq f32(2, 4, 6)
        Tensor.from(f32(5, 6), [2]).to(gpu).to_a(Float32).should eq f32(5, 6)
      end
    end
  end
end
