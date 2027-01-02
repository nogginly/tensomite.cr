# Writes inputs and the host's results for scripts/emulate_metal/blocks.sh: for
# each block format, rows of activations, a weight, a bias, and the host's
# `x.linear(w, bias)`; then a table, ids, and the host's gather.
require "../../src/tensomite"
include Tensomite

private def floats(io : IO, values : Array(Float32)) : Nil
  io.write_bytes(values.size.to_u32, IO::ByteFormat::LittleEndian)
  values.each { |value| io.write_bytes(value, IO::ByteFormat::LittleEndian) }
end

private def raw(io : IO, bytes : Bytes) : Nil
  io.write_bytes(bytes.size.to_u32, IO::ByteFormat::LittleEndian)
  io.write(bytes)
end

private def values(count : Int32, seed : Int32) : Array(Float32)
  rng = Random.new(seed)
  Array.new(count) { rng.rand(-2.0..2.0).to_f32 }
end

# Returns a weight of *n* rows of *k* values in *dtype*. No quantiser makes
# `Q4_K`: its blocks are random bytes with scales near those of the others.
private def weight(dtype : DType, n : Int32, k : Int32) : Tensor
  return Tensor.from(values(n * k, 2), [n, k]).quantize(dtype) unless dtype.q4_k?
  rng = Random.new(2)
  bytes = Bytes.new(dtype.bytes_for(n * k).to_i32) { |i| i % 144 < 4 ? 0_u8 : rng.rand(UInt8) }
  (0...bytes.size).step(144) do |start|
    2.times { |i| IO::ByteFormat::LittleEndian.encode(F16.new(rng.rand(1e-3..5e-3).to_f32).bits, bytes[start + 2 * i, 2]) }
  end
  Tensor.from_blocks(bytes, [n, k], dtype)
end

# A few outputs over more blocks than lanes, then more than one tile of them.
shapes = [{5, 37, 1280}, {140, 131, 224}]
File.open(ARGV[0], "w") do |io|
  shapes.cartesian_product([DType::Q8_0, DType::Q4_0, DType::Q4_1, DType::Q4_K]).each do |(rows, n, k), dtype|
    k = 256 if dtype.q4_k? && k < 256
    x, bias = values(rows * k, 1), values(n, 3)
    w = weight(dtype, n, k)
    io.write_bytes(dtype.value.to_u32 - DType::Q8_0.value.to_u32, IO::ByteFormat::LittleEndian)
    {rows, n, k}.each { |dim| io.write_bytes(dim.to_u32, IO::ByteFormat::LittleEndian) }
    floats(io, x)
    raw(io, w.bytes)
    floats(io, bias)
    floats(io, Tensor.from(x, [rows, k]).linear(w, Tensor.from(bias, [n])).to_a(Float32))
    ids = [3, 0, 36, 3]
    floats(io, w.gather(Tensor.from(ids, [4])).to_a(Float32))
  end
end
