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

        it "attends near F32" do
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

    GPUS.each do |gpu|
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

# Returns the kernels *device*, a GPU, launches or dispatches to compute *f*
# of *inputs*, which are computed first.
private def launches(device : Device, inputs : Array(Tensor), & : Array(Tensor) -> Tensor) : Int64
  inputs.each(&.realize)
  {% if flag?(:cuda) %}
    if device.is_a?(CUDA)
      before = device.context.launches
      (yield inputs).realize
      return device.context.launches - before
    end
  {% end %}
  {% if flag?(:darwin) && flag?(:aarch64) %}
    if device.is_a?(Metal)
      profile = device.profile = Metal::Profile.new
      begin
        (yield inputs).realize
      ensure
        device.profile = nil
      end
      return profile.dispatches.to_i64
    end
  {% end %}
  raise "no kernel count on #{device.class}"
end

# Yields once per matmul mode of *gpu* whose F32 and 16-bit products launch
# the same kernels, then restores its default.
private def each_matmul_mode(gpu : Device, & : ->) : Nil
  {% if flag?(:cuda) %}
    if gpu.is_a?(CUDA)
      CUDA::MatMulMode.values.each do |mode|
        gpu.matmul_mode = mode
        yield
      end
      gpu.matmul_mode = CUDA::MatMulMode::Auto
      return
    end
  {% end %}
  {% if flag?(:darwin) && flag?(:aarch64) %}
    if gpu.is_a?(Metal)
      # Atomic matmul is F32 only; 16-bit operands take Split.
      Metal::MatMulMode.values.reject(&.atomic?).each do |mode|
        gpu.matmul_mode = mode
        yield
      end
      gpu.matmul_mode = Metal::MatMulMode::Auto
      return
    end
  {% end %}
  yield
end

# Checks that *f* of *inputs* in *dtype* on *gpu* launches as many kernels
# as in `F32` and has the bits of the `F32` result rounded once.
private def native(dtype : DType, gpu : Device, inputs : Array({Array(Float32), Array(Int32)}), & : Array(Tensor) -> Tensor) : Nil
  narrow = inputs.map { |(values, shape)| Tensor.from(values, shape, gpu).to(dtype).realize }
  wide = narrow.map(&.to(DType::F32).detach)
  launches(gpu, narrow) { |tensors| yield tensors }.should eq launches(gpu, wide) { |tensors| yield tensors }
  same_bits(in_half(dtype, gpu, inputs) { |tensors| yield tensors })
end

describe "16-bit kernels on GPUs" do
  {DType::BF16, DType::F16}.each do |dtype|
    GPUS.each do |gpu|
      x = {random_values(24, 20), [4, 6]}
      y = {random_values(24, 21), [4, 6]}
      w = {random_values(30, 22), [6, 5]}
      row = {random_values(6, 23), [6]}
      bias = {random_values(5, 24), [5]}

      it "runs elementwise ops, fused kernels and row ops in #{dtype} with the F32 kernels' launches" do
        native(dtype, gpu, [x, y]) { |(a, b)| a + b }
        native(dtype, gpu, [x, y]) { |(a, b)| a.greater_equal(b) }
        native(dtype, gpu, [x]) { |(a)| a.exp }
        native(dtype, gpu, [x]) { |(a)| a.gelu }
        native(dtype, gpu, [x]) { |(a)| a.softmax }
        native(dtype, gpu, [x, y]) { |(a, b)| a.softmax(scale: 0.5, mask: b) }
        native(dtype, gpu, [x]) { |(a)| a.log_softmax }
        native(dtype, gpu, [x, row, row]) { |(a, b, c)| a.layernorm(b, c) }
        native(dtype, gpu, [x, row]) { |(a, b)| a.rmsnorm(b) }
        native(dtype, gpu, [x, y, x]) { |(a, c, s)| a.rope(c, s) }
      end

      it "multiplies matrices into #{dtype} or F32 with the F32 kernels' launches" do
        each_matmul_mode(gpu) do
          native(dtype, gpu, [x, w, bias]) { |(a, b, c)| a.matmul(b, c) }
          native(dtype, gpu, [x, w]) { |(a, b)| a.transpose.transpose.matmul(b) }
          narrow = [x, w, bias].map { |(values, shape)| Tensor.from(values, shape, gpu).to(dtype).realize }
          product = narrow[0].matmul(narrow[1], narrow[2], dtype: DType::F32)
          launches(gpu, narrow) { |(a, b, c)| a.matmul(b, c, dtype: DType::F32) }.should eq launches(gpu, narrow) { |(a, b, c)| a.matmul(b, c) }
          a, b, c = narrow.map(&.to(DType::F32))
          expected = a.matmul(b, c)
          same_bits({product.to_a(Float32), expected.to_a(Float32)})
        end
      end

      it "attends in #{dtype} in one kernel, with the F32 kernel's bits rounded once" do
        q, k, v = {random_values(16, 25), [2, 1, 8]}, {random_values(80, 26), [2, 5, 8]}, {random_values(80, 27), [2, 5, 8]}
        mask = {[0f32, 0f32, 0f32, -1f32, -Float32::INFINITY], [1, 5]}
        native(dtype, gpu, [q, k, v]) { |(a, b, c)| Tensor.attention(a, b, c, scale: 0.25) }
        native(dtype, gpu, [q, k, v, mask]) { |(a, b, c, m)| Tensor.attention(a, b, c, scale: 0.25, mask: m) }
        narrow = [q, k, v].map { |(values, shape)| Tensor.from(values, shape, gpu).to(dtype).realize }
        launches(gpu, narrow) { |(a, b, c)| Tensor.attention(a, b, c, scale: 0.25) }.should eq 1
      end

      it "attends packed queries in #{dtype} with fused attention's bits" do
        keys = {random_values(3 * 2 * 8 * 16, 28), [3, 2, 8, 16]}
        values = {random_values(3 * 2 * 8 * 16, 29), [3, 2, 8, 16]}
        queries = {random_values(3 * 4 * 16, 30), [3, 4, 16]}
        table = [2, 3, 5, 2, 4, 5, 0, 2, 3]
        native(dtype, gpu, [queries, keys, values]) { |(q, k, v)| Tensor.ragged_attention(q, k, v, table, scale: 0.25) }
      end
    end
  end
end
