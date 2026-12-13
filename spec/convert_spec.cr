require "./spec_helper"

ROUNDING = JSON.parse(File.read(File.join(__DIR__, "fixtures/rounding/expected.json")))

private def rounding_values : Array(Float32)
  ROUNDING["f32"].as_a.map(&.as_i64.to_u32.unsafe_as(Float32))
end

private def rounding_bits(name : String) : Array(UInt16)
  ROUNDING[name].as_a.map(&.as_i64.to_u16)
end

describe "Tensor#to(dtype)" do
  it "rounds as the reference does, for BF16 and F16" do
    values = rounding_values
    values.map { |x| BF16.new(x).bits }.should eq rounding_bits("bf16")
    values.map { |x| F16.new(x).bits }.should eq rounding_bits("f16")
  end

  (DEVICES + GPUS).each do |device|
    describe device.class do
      it "converts F32 to BF16 and F16 with the reference's bits, and back exactly" do
        values = rounding_values
        x = Tensor.from(values, [values.size], device)
        {DType::BF16 => "bf16", DType::F16 => "f16"}.each do |dtype, name|
          narrow = x.to(dtype)
          narrow.dtype.should eq dtype
          bits = dtype.bf16? ? narrow.to_a(BF16).map(&.bits) : narrow.to_a(F16).map(&.bits)
          bits.should eq rounding_bits(name)
          widened = narrow.to(DType::F32).to_a(Float32)
          widened.map(&.unsafe_as(UInt32)).should eq bits.map { |b| (dtype.bf16? ? BF16.from_bits(b).to_f32 : F16.from_bits(b).to_f32).unsafe_as(UInt32) }
        end
      end

      it "converts between BF16 and F16 through F32, rounding once" do
        x = Tensor.from([1.0_f32, 1.00390625_f32, 70000.0_f32, 1e-6_f32], [4], device)
        x.to(DType::BF16).to(DType::F16).to_a(F16).map(&.to_f32).should eq [1.0_f32, 1.0_f32, Float32::INFINITY, F16.new(BF16.new(1e-6_f32).to_f32).to_f32]
        x.to(DType::F16).to(DType::BF16).to_a(BF16).map(&.to_f32).should eq [1.0_f32, 1.0_f32, Float32::INFINITY, BF16.new(F16.new(1e-6_f32).to_f32).to_f32]
      end

      it "reads its source through a view" do
        x = Tensor.from((0...6).map { |i| i.to_f32 + 0.5_f32 }, [2, 3], device)
        x.transpose.to(DType::BF16).to(DType::F32).to_a(Float32).should eq [0.5, 3.5, 1.5, 4.5, 2.5, 5.5].map(&.to_f32)
      end

      it "returns self for the same dtype" do
        x = Tensor.from([1.0_f32], [1], device)
        x.to(DType::F32).node.should be x.node
      end

      it "moves 16-bit elements without changing their bits" do
        x = Tensor.from((0...6).map { |i| i.to_f32 / 3 }, [2, 3], device).to(DType::BF16)
        bits = x.to_a(BF16).map(&.bits)
        x.transpose.contiguous.to_a(BF16).map(&.bits).should eq [0, 3, 1, 4, 2, 5].map { |i| bits[i] }
        Tensor.cat([x, x], 0).to_a(BF16).map(&.bits).should eq bits + bits
        x.gather(Tensor.from([1, 0], [2], device)).to_a(BF16).map(&.bits).should eq bits[3, 3] + bits[0, 3]
      end

      it "makes 16-bit scalars and filled tensors" do
        Tensor.scalar(1.00390625, DType::BF16, device).to_a(BF16).should eq [BF16.new(1.0_f32)]
        Tensor.full([2], 0.1, DType::F16, device).to_a(F16).should eq [F16.new(0.1_f32)] * 2
        Tensor.zeros([3], DType::BF16, device).to_a(BF16).should eq [BF16.zero] * 3
      end

      it "differentiates by converting the gradient back" do
        x = Tensor.from([1.0_f32, 2.0_f32, 3.0_f32], [3], device)
        w = Tensor.from([0.1_f32, 1.00390625_f32, -3.0_f32], [3], device)
        loss = (x.to(DType::BF16).to(DType::F32) * w).sum
        grad = Tensomite.grad(loss, [x]).first
        grad.dtype.should eq DType::F32
        grad.to_a(Float32).should eq [0.1_f32, 1.00390625_f32, -3.0_f32].map { |v| BF16.new(v).to_f32 }
      end
    end
  end

  it "rejects arithmetic on 16-bit values when the op is called" do
    x = Tensor.from([1.0_f32, 2.0_f32], [2]).to(DType::BF16)
    expect_raises(DTypeError, /Add does not compute BF16 values/) { x + x }
    expect_raises(DTypeError, /does not compute F16 values/) { x.to(DType::F16).sum }
    expect_raises(DTypeError, /does not compute BF16 values/) { x.reshape([1, 2]).matmul(x.reshape([2, 1])) }
  end

  it "rejects conversions other than among F32, BF16 and F16" do
    expect_raises(DTypeError, /cannot convert I32 to BF16/) { Tensor.from([1], [1]).to(DType::BF16) }
    expect_raises(DTypeError, /cannot convert F32 to Q8_0/) { Tensor.zeros([32]).to(DType::Q8_0) }
  end

  it "saves 16-bit tensors in safetensors and GGUF files, which read them back as F32" do
    x = Tensor.from([1.0_f32, -2.5_f32, 0.1_f32], [3])
    path = File.tempname("tensomite", ".safetensors")
    begin
      SafeTensors.write(path, {"b" => x.to(DType::BF16), "h" => x.to(DType::F16)})
      file = SafeTensors.open(path)
      file.entries["b"].stored.should eq "BF16"
      file.entries["h"].stored.should eq "F16"
      file["b"].to_a(Float32).should eq [1.0_f32, -2.5_f32, BF16.new(0.1_f32).to_f32]
      file["h"].to_a(Float32).should eq [1.0_f32, -2.5_f32, F16.new(0.1_f32).to_f32]
    ensure
      File.delete?(path)
    end
    path = File.tempname("tensomite", ".gguf")
    begin
      GGUF.write(path, {"b" => x.to(DType::BF16), "h" => x.to(DType::F16)})
      file = GGUF.open(path)
      file["b"].to_a(Float32).should eq [1.0_f32, -2.5_f32, BF16.new(0.1_f32).to_f32]
      file["h"].to_a(Float32).should eq [1.0_f32, -2.5_f32, F16.new(0.1_f32).to_f32]
    ensure
      File.delete?(path)
    end
  end
end

describe DType do
  it "knows the 16-bit floats" do
    DType.of(BF16).should eq DType::BF16
    DType.of(F16).should eq DType::F16
    DType::BF16.bytes_for(3).should eq 6
    DType::F16.float16?.should be_true
    DType::F32.float16?.should be_false
    DType::BF16.float?.should be_false
  end
end
