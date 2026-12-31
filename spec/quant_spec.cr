require "./spec_helper"
require "json"

private def hex_bytes(hex : String) : Bytes
  Bytes.new(hex.size // 2) { |i| hex[2 * i, 2].to_u8(16) }
end

# Returns *count* `Q4_K` blocks of random bytes, their two scales within a
# weight's range.
private def random_q4_k(count : Int32, seed : Int32) : Memory
  rng = Random.new(seed)
  size = DType::Q4_K.block_bytes
  Memory.allocate(DType::Q4_K.bytes_for(count * DType::Q4_K.block_values)).tap do |blocks|
    blocks.size.times { |i| blocks.pointer[i] = rng.rand(UInt8) }
    count.times do |block|
      2.times do |i|
        bits = F16.new(rng.rand(1e-4..2e-2).to_f32).bits
        blocks.pointer[block * size + 2 * i] = (bits & 0xff).to_u8
        blocks.pointer[block * size + 2 * i + 1] = (bits >> 8).to_u8
      end
    end
  end
end

describe Quant do
  expected = JSON.parse(File.read("#{__DIR__}/fixtures/quant/expected.json"))
  rows = expected["rows"].as_a.map(&.as_a.map(&.as_f.to_f32))

  {DType::Q8_0, DType::Q4_0, DType::Q4_1}.each do |dtype|
    reference = expected[dtype.to_s]

    it "quantises to #{dtype} as ggml's reference does, byte for byte" do
      rows.each_with_index do |row, i|
        Quant.quantize(dtype, Slice.new(row.to_unsafe, row.size)).should eq hex_bytes(reference["bytes"][i].as_s)
      end
    end

    it "dequantises #{dtype} as ggml does" do
      rows.each_with_index do |row, i|
        values = Slice(Float32).new(row.size)
        Quant.dequantize(dtype, hex_bytes(reference["bytes"][i].as_s), values)
        values.to_a.should eq reference["values"][i].as_a.map(&.as_f.to_f32)
      end
    end
  end

  {DType::Q8_0, DType::Q4_0, DType::Q4_1}.each do |dtype|
    it "multiplies #{dtype} weights as the reference does, bit for bit" do
      rng = Random.new(11)
      [{1, 37, 64}, {3, 5, 1280}, {2, 9, 4096}].each do |(count, n, k)|
        values = Array.new(n * k) { rng.rand(-2.0..2.0).to_f32 }
        values[0, 32].fill(0f32)
        values[32 * 3] = 50f32
        x = Array.new(count * k) { rng.rand(-3.0..3.0).to_f32 }
        x[k, 32].fill(0f32) if count > 1
        x[2 * k, 32] = Array.new(32) { |j| j == 0 ? 127f32 : j - 15.5f32 } if count > 2
        weights = Quant.quantize(dtype, Slice.new(values.to_unsafe, values.size))
        fast, reference = Slice(Float32).new(count * n), Slice(Float32).new(count * n)
        xs = Slice.new(x.to_unsafe, x.size)
        Quant.matmul(dtype, xs, weights, count, n, k, fast)
        Quant.matmul_reference(dtype, xs, weights, count, n, k, reference)
        fast.to_a.map(&.unsafe_as(UInt32)).should eq reference.to_a.map(&.unsafe_as(UInt32))
      end
    end
  end

  it "multiplies Q4_K weights as the reference does, bit for bit, on any number of threads" do
    rng = Random.new(14)
    saved = Quant.threads
    [{1, 37, 256}, {3, 5, 1280}, {2, 301, 4096}].each do |(count, n, k)|
      weights = random_q4_k(n * k // 256, 15)
      x = Slice(Float32).new(count * k) { rng.rand(-3.0..3.0).to_f32 }
      reference = Slice(Float32).new(count * n)
      Quant.matmul_reference(DType::Q4_K, x, weights, count, n, k, reference)
      {1, 4}.each do |threads|
        Quant.threads = threads
        fast = Slice(Float32).new(count * n)
        Quant.matmul(DType::Q4_K, x, weights, count, n, k, fast)
        fast.to_a.map(&.unsafe_as(UInt32)).should eq reference.to_a.map(&.unsafe_as(UInt32))
      end
    end
  ensure
    Quant.threads = saved if saved
  end

  it "multiplies Q4_K weights as their values in Float64 do, within rounding" do
    n, k = 9, 1024
    weights = random_q4_k(n * k // 256, 16)
    x = random_values(k, 17)
    got = Slice(Float32).new(n)
    Quant.matmul(DType::Q4_K, Slice.new(x.to_unsafe, k), weights, 1, n, k, got)
    values = Slice(Float32).new(n * k)
    Quant.dequantize(DType::Q4_K, weights, values)
    kept = Tensor.from(x, [1, k]).quantize(DType::Q8_0).dequantize.to_a(Float32)
    n.times do |col|
      row = values[col * k, k]
      total = (0...k).sum { |j| kept[j].to_f64 * row[j] }
      # A group's minimum is at most 63 of its block's steps of 0.02, and the
      # activations' sum it multiplies is rounded to `F16`.
      bound = (0...k // 32).sum { |group| 63 * 2e-2 * kept[group * 32, 32].sum.abs / 1024 }
      got[col].should be_close(total, bound + 1e-4)
    end
  end

  it "gives the same bits on any number of threads" do
    rng = Random.new(12)
    n, k = 301, 2048
    values = Array.new(n * k) { rng.rand(-2.0..2.0).to_f32 }
    x = Array.new(k) { rng.rand(-3.0..3.0).to_f32 }
    xs = Slice.new(x.to_unsafe, x.size)
    {DType::Q8_0, DType::Q4_0, DType::Q4_1}.each do |dtype|
      weights = Quant.quantize(dtype, Slice.new(values.to_unsafe, values.size))
      reference = Slice(Float32).new(n)
      Quant.matmul_reference(dtype, xs, weights, 1, n, k, reference)
      saved = Quant.threads
      begin
        [1, 8, 3].each do |threads|
          Quant.threads = threads
          got = Slice(Float32).new(n)
          Quant.matmul(dtype, xs, weights, 1, n, k, got)
          got.to_a.map(&.unsafe_as(UInt32)).should eq reference.to_a.map(&.unsafe_as(UInt32))
        end
      ensure
        Quant.threads = saved
      end
    end
  end

  it "gives every product its own spans when products of few and many spans alternate" do
    rng = Random.new(13)
    k = 2048
    x = Array.new(k) { rng.rand(-3.0..3.0).to_f32 }
    xs = Slice.new(x.to_unsafe, x.size)
    products = [61, 1201].map do |outputs|
      values = Array.new(outputs * k) { rng.rand(-2.0..2.0).to_f32 }
      weights = Quant.quantize(DType::Q8_0, Slice.new(values.to_unsafe, values.size))
      reference = Slice(Float32).new(outputs)
      Quant.matmul_reference(DType::Q8_0, xs, weights, 1, outputs, k, reference)
      {outputs, weights, reference.to_a.map(&.unsafe_as(UInt32))}
    end
    saved = Quant.threads
    begin
      Quant.threads = 8
      2000.times do |i|
        n, weights, bits = products[i % 2]
        got = Slice(Float32).new(n)
        Quant.matmul(DType::Q8_0, xs, weights, 1, n, k, got)
        got.to_a.map(&.unsafe_as(UInt32)).should eq bits
      end
    ensure
      Quant.threads = saved
    end
  end

  it "sizes blocks" do
    DType::Q8_0.bytes_for(64).should eq 68
    DType::Q4_0.bytes_for(64).should eq 36
    DType::Q4_1.bytes_for(32).should eq 20
    DType::Q4_K.bytes_for(512).should eq 288
    expect_raises(ShapeError, /256/) { DType::Q4_K.bytes_for(128) }
    expect_raises(ShapeError) { DType::Q4_0.bytes_for(48) }
    DType::Q4_0.block?.should be_true
    DType::F32.block?.should be_false
  end
end

describe "Block-format tensors" do
  expected = JSON.parse(File.read("#{__DIR__}/fixtures/quant/expected.json"))
  table = expected["table"].as_a.flat_map(&.as_a.map(&.as_f.to_f32))

  (DEVICES + GPUS).each do |device|
    it "quantise and dequantise on #{device.class}" do
      x = Tensor.from(table, [3, 64], device)
      {DType::Q8_0, DType::Q4_0, DType::Q4_1}.each do |dtype|
        q = x.quantize(dtype)
        q.dtype.should eq dtype
        q.shape.should eq [3, 64]
        q.device.should be device
        q.dequantize.to_a(Float32).should eq expected[dtype.to_s]["table"].as_a.flat_map(&.as_a.map(&.as_f.to_f32))
      end
    end

    it "read from GGUF on #{device.class}" do
      file = GGUF.open("#{__DIR__}/fixtures/quant/blocks.gguf")
      {DType::Q8_0, DType::Q4_0, DType::Q4_1}.each do |dtype|
        q = file[dtype.to_s.downcase, device]
        q.dtype.should eq dtype
        q.shape.should eq [3, 64]
        q.dequantize.to_a(Float32).should eq expected[dtype.to_s]["table"].as_a.flat_map(&.as_a.map(&.as_f.to_f32))
      end
    end
  end

  (DEVICES + GPUS).each do |device|
    it "read Q4_K from GGUF on #{device.class}, as Q4_1 where its kernels do not read it" do
      want = JSON.parse(File.read("#{__DIR__}/fixtures/quant/q4_k.json"))
      values, rounded = {"values", "rounded"}.map { |key| want[key].as_a.map(&.as_f.to_f32) }
      file = GGUF.open("#{__DIR__}/fixtures/quant/q4_k.gguf")
      file.entries["q4_k"].kind.should eq GGUF::Kind::Q4_K
      q = file["q4_k", device]
      native = device.reads?(DType::Q4_K)
      q.dtype.should eq(native ? DType::Q4_K : DType::Q4_1)
      q.shape.should eq [2, 768]
      got = q.dequantize.to_a(Float32)
      got.should eq(native ? values : rounded)
      values.each_slice(32).with_index do |group, index|
        bound = group.max_of(&.abs) / 600
        group.each_with_index { |value, j| got[index * 32 + j].should be_close(value, bound) }
      end
    end
  end

  it "convert Q4_K alike on any number of threads" do
    source = random_q4_k(3000, 7)
    threads = Quant.threads
    results = {1, 4}.map do |count|
      Quant.threads = count
      target = Memory.allocate(DType::Q4_1.bytes_for(3000 * DType::Q4_K.block_values))
      Quant.q4_k_to_q4_1(source, target)
      target.bytes
    end
    results[0].should eq results[1]
  ensure
    Quant.threads = threads if threads
  end

  (DEVICES + GPUS).each do |device|
    it "multiply and gather in Q4_K on #{device.class} as on the CPU" do
      blocks = random_q4_k(7 * 2, 18)
      results = [CPU.default, device].map do |dev|
        weight = Tensor.from_blocks(blocks, [7, 512], DType::Q4_K, dev).slice(0, 1, 7)
        x = Tensor.from(random_values(3 * 512, 19), [3, 512], dev)
        product = x.linear(weight, Tensor.from(random_values(6, 20), [6], dev))
        {product.to_a(Float32), weight.gather(Tensor.from([4, 0], [2], dev)).to_a(Float32)}
      end
      results[1].should eq results[0]
    end
  end

  it "keep Q4_K's bytes through a GGUF file, and are not quantised to it" do
    q = GGUF.open("#{__DIR__}/fixtures/quant/q4_k.gguf")["q4_k"]
    path = File.tempname("q4_k", ".gguf")
    GGUF.write(path, {"w" => q})
    GGUF.open(path)["w"].bytes.should eq q.bytes
    expect_raises(DTypeError, /read from files/) { q.dequantize.quantize(DType::Q4_K) }
  ensure
    File.delete?(path) if path
  end

  it "slice by whole rows, move between devices, and keep their bytes" do
    q = Tensor.from(table, [3, 64]).quantize(DType::Q4_0)
    whole = q.dequantize.to_a(Float32)
    q.slice(0, 1, 3).dequantize.to_a(Float32).should eq whole[64..]
    q.to(SimDiscrete.default).slice(0, 2, 3).dequantize.to_a(Float32).should eq whole[128..]
  end

  it "stay within half a step of the values they came from, plus the scale's F16 rounding" do
    x = Tensor.from(table, [3, 64])
    {DType::Q8_0, DType::Q4_0, DType::Q4_1}.each do |dtype|
      got = x.quantize(dtype).dequantize.to_a(Float32)
      table.each_slice(32).with_index do |block, b|
        amax, range = block.max_of(&.abs), block.max - block.min
        bound = case dtype
                when .q8_0? then amax / 254
                when .q4_0? then amax / 8
                else             range / 30
                end
        block.each_with_index { |want, j| got[b * 32 + j].should be_close(want, bound + amax / 1024) }
      end
    end
  end

  it "refuse views across blocks, ops, and reading as F32" do
    q = Tensor.from(table, [3, 64]).quantize(DType::Q8_0)
    expect_raises(DTypeError, /whole rows/) { q.transpose }
    expect_raises(DTypeError, /whole rows/) { q.slice(1, 0, 32) }
    expect_raises(DTypeError, /whole rows/) { q.reshape([192]) }
    expect_raises(DTypeError, /Q8_0/) { q + q }
    expect_raises(DTypeError, /Q8_0/) { q.to_a(Float32) }
    expect_raises(ShapeError) { Tensor.from(Array.new(48, 1.0_f32), [48]).quantize(DType::Q4_0) }
    expect_raises(DTypeError) { Tensor.from(table, [3, 64]).quantize(DType::F32) }
  end
end
