require "./spec_helper"

describe MappedFile do
  it "touches a range without changing it, whatever its ends" do
    file = File.tempfile("mapped") { |io| io.write(Bytes.new(10_000) { |i| (i % 251).to_u8 }) }
    mapping = MappedFile.new(file.path)
    { {0_i64, 0_i64}, {0_i64, 10_000_i64}, {4095_i64, 2_i64}, {9_999_i64, 1_i64} }.each do |offset, length|
      touched = mapping.touch(mapping.memory(offset, length))
      touched.bytes.should eq Bytes.new(length.to_i) { |i| ((offset + i) % 251).to_u8 }
    end
  ensure
    file.try(&.delete)
  end

  {% if flag?(:linux) %}
    it "gives the process every page of the range" do
      size = 64 << 20
      file = File.tempfile("mapped", &.truncate(size))
      mapping = MappedFile.new(file.path)
      resident = -> do
        line = File.read_lines("/proc/self/smaps").skip_while { |text| !text.ends_with?(mapping.path) }.find!(&.starts_with?("Rss:"))
        line.split[1].to_i << 10
      end
      resident.call.should be < size // 2
      mapping.touch(mapping.memory(0_i64, size.to_i64))
      resident.call.should eq size
    ensure
      file.try(&.delete)
    end
  {% end %}
end
