module Tensomite
  # The element type of a tensor, known at runtime.
  #
  # `Q8_0`, `Q4_0`, `Q4_1` and `Q4_K` are ggml's block formats: each block of 32
  # consecutive elements of a row is stored as integers sharing an `F16` scale
  # (and, for `Q4_1`, an `F16` minimum). `Q4_K` puts eight such groups in a
  # block of 256, their scales and minimums as 6-bit multiples of the block's
  # own two. Tensors in them are leaves, read from files or, but for `Q4_K`,
  # made by `Tensor#quantize` (Decision N).
  #
  # `BF16` and `F16` are 16-bit floats (see `BF16` and `F16`). Ops on them
  # compute in `Float32` and round each result once, to nearest, ties to even.
  enum DType
    F32
    I32
    Q8_0
    Q4_0
    Q4_1
    Q4_K
    BF16
    F16

    # Returns the number of bytes that hold *count* elements.
    #
    # Every byte-size calculation goes through here, because block formats store a
    # group of elements in a fixed number of bytes rather than a size per element.
    #
    # Raises `ShapeError` for a block format and a count that is not a whole
    # number of blocks.
    def bytes_for(count : Int) : Index
      count = count.to_i64
      case self
      in F32, I32  then count * 4
      in BF16, F16 then count * 2
      in Q8_0, Q4_0, Q4_1, Q4_K
        raise ShapeError.new("#{count} elements are not whole blocks of #{block_values} for #{self}") unless count % block_values == 0
        count // block_values * block_bytes
      end
    end

    # Returns the number of elements that share a scale in every block format,
    # and in the quantised activations its products read.
    def self.block_size : Int32
      32
    end

    # Returns the number of elements in each block of this block format: a row
    # holds whole blocks.
    def block_values : Int32
      q4_k? ? 256 : DType.block_size
    end

    # Returns the bytes one block takes in a block format: its scales, then
    # its quantised elements.
    def block_bytes : Int32
      case self
      in Q8_0                then 2 + 32
      in Q4_0                then 2 + 16
      in Q4_1                then 4 + 16
      in Q4_K                then 4 + 12 + 128
      in F32, I32, BF16, F16 then raise DTypeError.new("#{self} is not a block format")
      end
    end

    # Returns true for the block formats.
    def block? : Bool
      quantisable? || q4_k?
    end

    # Returns true for the block formats `Tensor#quantize` makes.
    def quantisable? : Bool
      q8_0? || q4_0? || q4_1?
    end

    # Returns true for floating-point types. Block formats are not: no op
    # computes in them.
    def float? : Bool
      f32? || float16?
    end

    # Returns true for the 16-bit floats, `BF16` and `F16`.
    def float16? : Bool
      bf16? || f16?
    end

    # Returns the `DType` matching a Crystal type, e.g. `DType.of(Float32) # => DType::F32`.
    def self.of(type : Float32.class) : DType
      F32
    end

    # :ditto:
    def self.of(type : Int32.class) : DType
      I32
    end

    # :ditto:
    def self.of(type : Tensomite::BF16.class) : DType
      BF16
    end

    # :ditto:
    def self.of(type : Tensomite::F16.class) : DType
      F16
    end
  end
end
