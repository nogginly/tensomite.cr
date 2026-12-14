require "./spec_helper"

# Returns *f* of *inputs* computed in *dtype*, beside *f* of the same values
# computed in `F32` and then rounded to *dtype*, both read back as `Float32`.
private def in_half(dtype : DType, device : Device, inputs : Array({Array(Float32), Array(Int32)}), & : Array(Tensor) -> Tensor) : {Array(Float32), Array(Float32)}
  narrow = inputs.map { |(values, shape)| Tensor.from(values, shape, device).to(dtype) }
  wide = narrow.map(&.to(DType::F32).detach)
  actual = yield narrow
  actual.dtype.should eq dtype
  expected = (yield wide).to(dtype)
  {actual.to(DType::F32).to_a(Float32), expected.to(DType::F32).to_a(Float32)}
end

private def same_bits(pair : {Array(Float32), Array(Float32)}) : Nil
  actual, expected = pair
  actual.map(&.unsafe_as(UInt32)).should eq expected.map(&.unsafe_as(UInt32))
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

# The GPUs whose devices have 16-bit kernels.
HALF_GPUS = GPUS.select { |gpu| {% if flag?(:cuda) %} gpu.is_a?(CUDA) {% else %} false {% end %} }

describe "16-bit compute" do
  {DType::BF16, DType::F16}.each do |dtype|
    (DEVICES + GPUS).each do |device|
      describe "#{dtype} on #{device.class}" do
        a = {random_values(12, 1), [3, 4]}
        b = {random_values(12, 2), [3, 4]}
        positive = {random_values(12, 3).map { |x| x.abs + 0.1_f32 }, [3, 4]}

        it "rounds each op's F32 result once" do
          same_bits(in_half(dtype, device, [a, b]) { |(x, y)| x + y })
          same_bits(in_half(dtype, device, [a, b]) { |(x, y)| x - y })
          same_bits(in_half(dtype, device, [a, b]) { |(x, y)| x * y })
          same_bits(in_half(dtype, device, [a, positive]) { |(x, y)| x / y })
          same_bits(in_half(dtype, device, [a, b]) { |(x, y)| x.maximum(y) })
          same_bits(in_half(dtype, device, [a, b]) { |(x, y)| x.greater_equal(y) })
          same_bits(in_half(dtype, device, [a]) { |(x)| x.exp })
          same_bits(in_half(dtype, device, [a]) { |(x)| x.tanh })
          same_bits(in_half(dtype, device, [positive]) { |(x)| x.log })
          same_bits(in_half(dtype, device, [positive]) { |(x)| x.sqrt })
          same_bits(in_half(dtype, device, [a]) { |(x)| x * 3 })
          same_bits(in_half(dtype, device, [a]) { |(x)| x.gelu })
          same_bits(in_half(dtype, device, [a]) { |(x)| x.silu })
          same_bits(in_half(dtype, device, [a]) { |(x)| x.dropout(0.25, seed: 7_u64) })
        end

        it "reduces in F32 and rounds once" do
          same_bits(in_half(dtype, device, [a]) { |(x)| x.sum(1) })
          same_bits(in_half(dtype, device, [a]) { |(x)| x.transpose.max(0) })
        end

        it "multiplies matrices with F32 sums, through views and with a bias" do
          bias = {random_values(3, 4), [3]}
          same_bits(in_half(dtype, device, [a, b]) { |(x, y)| x.matmul(y.transpose) })
          same_bits(in_half(dtype, device, [a, b, bias]) { |(x, y, c)| x.transpose.matmul(y.reshape([3, 4]).slice(1, 0, 3), c) })
        end

        it "runs the fused row ops in F32" do
          weight, bias = {random_values(4, 5), [4]}, {random_values(4, 6), [4]}
          same_bits(in_half(dtype, device, [a]) { |(x)| x.softmax(scale: 0.5) })
          same_bits(in_half(dtype, device, [a]) { |(x)| x.log_softmax })
          same_bits(in_half(dtype, device, [a, weight, bias]) { |(x, w, c)| x.layernorm(w, c) })
          same_bits(in_half(dtype, device, [a, weight]) { |(x, w)| x.rmsnorm(w) })
        end

        it "attends through the composite, near F32" do
          q, k, v = random_values(8, 7), random_values(12, 8), random_values(6, 9)
          wide = Tensor.attention(Tensor.from(q, [2, 4], device), Tensor.from(k, [3, 4], device), Tensor.from(v, [3, 2], device), scale: 0.5)
          narrow = Tensor.attention(Tensor.from(q, [2, 4], device).to(dtype), Tensor.from(k, [3, 4], device).to(dtype),
            Tensor.from(v, [3, 2], device).to(dtype), scale: 0.5)
          narrow.dtype.should eq dtype
          narrow.to(DType::F32).to_a(Float32).zip(wide.to_a(Float32)).each { |(x, y)| x.should be_close(y, 0.02) }
        end

        it "has gradients near F32's" do
          xs, ws = random_values(12, 10), random_values(12, 11)
          f = ->(x : Tensor, w : Tensor) { ((x * w).softmax.log + x.square).sum }
          wide = Tensor.from(xs, [3, 4], device)
          expected = Tensomite.grad(f.call(wide, Tensor.from(ws, [3, 4], device)), [wide]).first.to_a(Float32)
          narrow = Tensor.from(xs, [3, 4], device).to(dtype)
          grad = Tensomite.grad(f.call(narrow, Tensor.from(ws, [3, 4], device).to(dtype)), [narrow]).first
          grad.dtype.should eq dtype
          grad.to(DType::F32).to_a(Float32).zip(expected).each { |(x, y)| x.should be_close(y, 0.05 * Math.max(y.abs, 1.0)) }
        end
      end
    end

    HALF_GPUS.each do |gpu|
      it "runs #{dtype} ops on #{gpu.class}'s kernels, with the F32 kernels' sums" do
        before = host_ops(gpu)
        {[1, 256, 96], [3, 200, 70], [32, 128, 64], [40, 640, 48]}.each do |(m, k, n)|
          a, b = {random_values(m * k, m), [m, k]}, {random_values(k * n, n), [k, n]}
          same_bits(in_half(dtype, gpu, [a, b]) { |(x, y)| x.matmul(y) })
          bt = {random_values(n * k, k), [n, k]}
          same_bits(in_half(dtype, gpu, [a, bt]) { |(x, y)| x.matmul(y.transpose) })
          on_cpu = Tensor.from(a[0], a[1]).to(dtype).matmul(Tensor.from(b[0], b[1]).to(dtype)).to(DType::F32).to_a(Float32)
          on_gpu = Tensor.from(a[0], a[1], gpu).to(dtype).matmul(Tensor.from(b[0], b[1], gpu).to(dtype)).to(DType::F32).to_a(Float32)
          on_gpu.zip(on_cpu).each { |(x, y)| x.should be_close(y, 0.02 * Math.max(y.abs, 1.0)) }
        end
        table = Tensor.from(random_values(40, 12), [10, 4], gpu).to(dtype)
        ids = Tensor.from([3, 0, 9], [3], gpu)
        table.gather(ids).to(DType::F32).to_a(Float32).should eq table.to(DType::F32).gather(ids).to_a(Float32)
        x = {random_values(24, 13), [4, 6]}
        same_bits(in_half(dtype, gpu, [x]) { |(t)| t.softmax })
        same_bits(in_half(dtype, gpu, [x, x]) { |(t, u)| Tensor.cat([t, u.transpose.contiguous.reshape([4, 6])], 0) })
        host_ops(gpu).should eq before
      end
    end

    it "keeps the F32 sum where #{dtype} sums would stall" do
      ones = Tensor.from([1.0_f32] + [2.0_f32 ** -11] * 2048, [2049]).to(dtype)
      ones.sum.to(DType::F32).to_a(Float32).should eq [2.0_f32]
    end
  end
end
