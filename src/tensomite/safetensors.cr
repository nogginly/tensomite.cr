require "json"

module Tensomite
  # Reads and writes [safetensors](https://github.com/huggingface/safetensors) files.
  #
  # The file is memory-mapped once. On a `HostDevice` each tensor whose data is
  # aligned to its elements is a realised leaf over its slice of the mapping, so
  # nothing is copied or read until used. Other tensors are copied into a new
  # buffer: older writers do not pad the header, which can leave tensors
  # unaligned. `F32`, `BF16`, `F16` and `I32` tensors are read in their own
  # dtype; `Module#load` converts them to its parameters'.
  #
  # A model split over several files opens by its index,
  # `model.safetensors.index.json`, as if it were one file.
  #
  # ```
  # weights = SafeTensors.open("model.safetensors")
  # weights.names               # => ["wte.weight", ...]
  # weights["wte.weight"].shape # => [50257, 768]
  # ```
  class SafeTensors
    # The dtype, shape and byte range of one tensor, within the data section of
    # its file, the one numbered *shard*.
    record Entry, dtype : DType, shape : Array(Int32), start : Int64, stop : Int64, shard : Int32 = 0

    # A mapped file, and where its data section starts.
    private record Shard, mapping : MappedFile, data_start : Int64

    # The dtypes safetensors files hold that tensomite reads, by their names there.
    DTYPES = {"F32" => DType::F32, "BF16" => DType::BF16, "F16" => DType::F16, "I32" => DType::I32}

    getter path : String
    @shards = [] of Shard

    # Returns the metadata of every tensor, by name.
    getter entries = {} of String => Entry

    # Opens the file at *path* and reads its header; or, when *path* ends in
    # `.json`, an index whose `weight_map` names the file beside it that holds
    # each tensor, and all those files' headers.
    #
    # Raises `Error` for a malformed header or index, and `DTypeError` for a dtype tensomite
    # does not support yet.
    def self.open(path : String) : SafeTensors
      new(path)
    end

    private def initialize(@path : String)
      return add(path) unless path.ends_with?(".json")
      map = JSON.parse(File.read(path))["weight_map"]?.try(&.as_h?) || raise Error.new("#{path} has no weight_map")
      files = map.transform_values(&.as_s)
      files.values.uniq!.each_with_index do |file, shard|
        raise Error.new("#{path} names #{file}, which is not a file beside it") unless file == File.basename(file)
        add(File.join(File.dirname(path), file))
        files.each do |name, holder|
          raise Error.new("#{file} lacks #{name}, which #{path} places there") if holder == file && entries[name]?.try(&.shard) != shard
        end
      end
    end

    # Maps the file at *path* as the next shard, and adds its tensors.
    private def add(path : String) : Nil
      mapping = MappedFile.new(path)
      header_size = IO::ByteFormat::LittleEndian.decode(UInt64, mapping.bytes(0, 8)).to_i64
      unless 8 + header_size <= mapping.size
        raise Error.new("#{path}: header of #{header_size} bytes overruns a #{mapping.size}-byte file")
      end
      start = 8_i64 + header_size
      @shards << Shard.new(mapping, start)
      parse_header(String.new(mapping.bytes(8, header_size.to_i32)), mapping.size - start) do |name, entry|
        raise Error.new("#{path} holds #{name}, as another shard does") if entries.has_key?(name)
        entries[name] = entry
      end
    end

    # Writes *tensors* to a safetensors file at *path*, in the order given, with
    # optional string *metadata* under the header's `__metadata__` key.
    #
    # Each tensor is written as its values in row-major order, so a view is saved
    # as the tensor it shows, in the host's byte order (little-endian on every
    # platform tensomite supports). The header is padded with spaces to a multiple
    # of 8 bytes, so that every tensor's data is aligned and can be mapped without
    # a copy when read back.
    #
    # The file is written beside *path* and then renamed over it. A file already at
    # *path* is replaced whole, never rewritten in place, so tensors still mapped
    # from it, such as a model loaded from the same path, keep their values.
    def self.write(path : String, tensors : Hash(String, Tensor), metadata : Hash(String, String)? = nil) : Nil
      offset = 0_i64
      header = JSON.build do |json|
        json.object do
          if metadata
            json.field("__metadata__") { metadata.to_json(json) }
          end
          tensors.each do |name, tensor|
            size = tensor.dtype.bytes_for(tensor.size).to_i64
            json.field(name) do
              json.object do
                json.field "dtype", tensor.dtype.to_s
                json.field "shape", tensor.shape
                json.field "data_offsets", [offset, offset + size]
              end
            end
            offset += size
          end
        end
      end
      header += " " * ((8 - header.bytesize % 8) % 8)
      temp = "#{path}.#{Process.pid}.#{Random::Secure.hex(4)}.tmp"
      begin
        File.open(temp, "w") do |file|
          file.write_bytes(header.bytesize.to_u64, IO::ByteFormat::LittleEndian)
          file << header
          tensors.each_value { |tensor| contents(tensor).write_to(file) }
        end
        File.rename(temp, path)
      ensure
        File.delete?(temp)
      end
    end

    # Returns *tensor*'s values in row-major order, as bytes.
    private def self.contents(tensor : Tensor) : Memory
      raise DTypeError.new("safetensors has no #{tensor.dtype}; save the model as F32") if tensor.dtype.block?
      tensor.memory
    end

    # Returns the names of all tensors, in file order.
    def names : Array(String)
      entries.keys
    end

    def has_key?(name : String) : Bool
      entries.has_key?(name)
    end

    # Returns tensor *name* as a realised leaf on *device*; raises `KeyError` if absent.
    def [](name : String, device : Device = CPU.default) : Tensor
      entry = entries[name]
      length = entry.stop - entry.start
      count = entry.shape.product(1_i64)
      raise Error.new("#{name}: #{count} elements is over the limit of #{Int32::MAX} for one tensor") if count > Int32::MAX
      shard = @shards[entry.shard]
      bytes = shard.mapping.memory(shard.data_start + entry.start, length)
      buffer =
        if device.is_a?(HostDevice) && bytes.pointer.address % entry.dtype.bytes_for(1) == 0
          device.adopt(bytes, shard.mapping)
        else
          device.alloc(bytes.size).tap { |buf| device.upload(buf, shard.mapping.touch(bytes)) }
        end
      Tensor.new(Node.new(buffer, entry.shape, entry.dtype, device), View.contiguous(entry.shape))
    end

    # Parses the JSON header of the last shard, whose data section holds
    # *data_size* bytes, and yields every entry, checked against the file.
    #
    # 1. Maps each safetensors dtype name onto its `DType`.
    # 2. Checks that each byte range fits the data section and holds exactly the
    #    bytes its shape needs.
    private def parse_header(json : String, data_size : Int64, & : String, Entry ->) : Nil
      JSON.parse(json).as_h.each do |name, info|
        next if name == "__metadata__"
        code = info["dtype"].as_s
        shape = info["shape"].as_a.map(&.as_i)
        count = shape.product(1)
        dtype = DTYPES[code]? || raise DTypeError.new("#{name}: safetensors dtype #{code} is not supported yet")
        size = dtype.bytes_for(count)
        start, stop = info["data_offsets"].as_a.map(&.as_i64)
        unless 0 <= start <= stop <= data_size && stop - start == size.to_i64
          raise Error.new("#{name}: byte range #{start}...#{stop} does not hold #{code} #{shape}")
        end
        yield name, Entry.new(dtype, shape, start, stop, @shards.size - 1)
      end
    end
  end
end
