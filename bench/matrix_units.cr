# Probes the M5's GPU matrix units, which Metal reaches through `matmul2d`: how
# fast they multiply a Q4_0 weight for a prompt's rows, and whether the results
# keep the host's bits.
#
#     crystal run --release bench/matrix_units.cr
#
# Two of Gemma 4 12B's products run through each variant of matrix_units.metal,
# then through the library's kernels. Rows marked "sums only" add up whole
# numbers without the blocks' scales: they give the units' speed, not a product.
# "Wrong" counts the outputs whose bits differ from the host's, of those
# checked. Needs Apple Silicon with Metal 4, and macOS 26.2 or later.
require "../src/tensomite"
{% if flag?(:darwin) && flag?(:aarch64) %}
  require "../src/tensomite/metal"
{% end %}

include Tensomite

module MatrixUnits
  ROWS    = 512
  ROUNDS  =   7
  WARMUPS =   3
  THREADS = 128
  TILE    =  64
  # The products, as {name, k, n}.
  SHAPES = [{"mlp in", 3840, 15360}, {"mlp down", 15360, 3840}]
  # Every how many columns the host checks an output. Odd, so that each place in
  # a tile is checked.
  CHECK_EVERY = 61
  SOURCE      = {{ read_file("#{__DIR__}/matrix_units.metal") }}

  record Variant, name : String, value : String, step : Int32, scaling : Int32, direct : Bool do
    # Returns the kernel's source with this variant's definitions.
    def source : String
      total = value == "half" ? "float" : "int"
      "#define VALUE #{value}\n#define TOTAL #{total}\n#define STEP #{step}\n" \
      "#define SCALING #{scaling}\n#define DIRECT #{direct ? 1 : 0}\n#{SOURCE}"
    end
  end

  VARIANTS = [
    Variant.new("int8, sums only, 64 at a time", "int8_t", 64, 0, false),
    Variant.new("int8, sums only, 32 at a time", "int8_t", 32, 0, false),
    Variant.new("half, sums only, 64 at a time", "half", 64, 0, false),
    Variant.new("half, sums only, 32 at a time", "half", 32, 0, false),
    Variant.new("int8, whole product, places asked", "int8_t", 32, 1, false),
    Variant.new("int8, whole product", "int8_t", 32, 2, false),
    Variant.new("int8, whole product, x direct", "int8_t", 32, 2, true),
    Variant.new("half, whole product", "half", 32, 2, false),
  ]

  # Quantised operands of a product, stored as the library's kernels take them.
  class Operands
    getter k : Int32
    getter n : Int32
    # Q4_0 blocks: a half scale, then 32 nibbles.
    getter weights : Bytes
    # A scale per 32 activations, and the activations.
    getter scales : Slice(Float32)
    getter activations : Bytes

    def initialize(@k, @n)
      rng = Random.new(1)
      @weights = rng.random_bytes(n * k // 32 * 18)
      (0...@weights.size).step(18) do |start|
        # Halves from 2^-7 to 2^-3, of either sign.
        bits = rng.rand(0x2000_u16..0x2fff_u16) | (rng.next_bool ? 0x8000_u16 : 0_u16)
        IO::ByteFormat::LittleEndian.encode(bits, @weights[start, 2])
      end
      @scales = Slice(Float32).new(ROWS * k // 32) { rng.rand(0.001f32..0.1f32) }
      @activations = rng.random_bytes(ROWS * k)
    end

    # Returns the outputs the host checks, row by row: every `CHECK_EVERY`th
    # column of every row. Adds only the whole numbers unless *scaled*.
    def expected(scaled : Bool) : Array(Float32)
      columns = (0...n).step(CHECK_EVERY).to_a
      blocks = k // 32
      values = Slice(Int8).new(columns.size * k)
      steps = Slice(Float32).new(columns.size * blocks)
      columns.each_with_index do |column, place|
        blocks.times do |b|
          block = weights[(column * blocks + b) * 18, 18]
          steps[place * blocks + b] = IO::ByteFormat::LittleEndian.decode(UInt16, block[0, 2]).unsafe_as(F16).to_f32
          16.times do |i|
            values[(place * blocks + b) * 32 + i] = ((block[2 + i] & 15).to_i32 - 8).to_i8
            values[(place * blocks + b) * 32 + 16 + i] = ((block[2 + i] >> 4).to_i32 - 8).to_i8
          end
        end
      end
      x = activations.to_unsafe.as(Int8*)
      Array(Float32).new(ROWS * columns.size) do |position|
        row, c = position.divmod(columns.size)
        whole, total = 0, 0f32
        blocks.times do |b|
          sum = dot(x + row * k + b * 32, values.to_unsafe + (c * blocks + b) * 32)
          whole += sum
          total += sum.to_f32 * steps[c * blocks + b] * scales[row * blocks + b]
        end
        scaled ? total : whole.to_f32
      end
    end

    private def dot(a : Int8*, b : Int8*) : Int32
      sum = 0
      32.times { |i| sum &+= a[i].to_i32! &* b[i].to_i32! }
      sum
    end
  end

  # Returns how many of *outputs* differ from *expected* in any bit.
  def self.wrong(outputs : Float32*, n : Int32, expected : Array(Float32)) : Int32
    per_row = (n + CHECK_EVERY - 1) // CHECK_EVERY
    expected.each_with_index.count do |value, position|
      row, c = position.divmod(per_row)
      outputs[row.to_i64 * n + c * CHECK_EVERY].unsafe_as(UInt32) != value.unsafe_as(UInt32)
    end
  end

  # Returns the table's row for a product of *n* and *k* taking *seconds*.
  def self.row(name : String, k : Int32, n : Int32, seconds : Float64, wrong : String) : String
    "#{name}|%.2f|%.0f|#{wrong}" % {seconds * 1e3, ROWS.to_f * k * n / seconds / 1e9}
  end

  {% if flag?(:darwin) && flag?(:aarch64) %}
    METAL_4_FAMILY   = 5002_i64
    METAL_4_LANGUAGE = (4_u64 << 16)

    # Runs variants of the kernel on *device*, outside the library's own queue.
    class Probe
      @queue : Void*

      def initialize(@device : Void*)
        @queue = ObjC.send(Pointer(Void), @device, "newCommandQueue")
      end

      def supported? : Bool
        ObjC.send(UInt8, @device, "supportsFamily:", METAL_4_FAMILY) != 0
      end

      # Returns a new buffer holding *bytes*.
      def buffer(bytes : Bytes) : Void*
        made = buffer(bytes.size)
        contents(made).copy_from(bytes.to_unsafe, bytes.size)
        made
      end

      # Returns a new buffer of *size* bytes.
      def buffer(size : Int) : Void*
        ObjC.send(Pointer(Void), @device, "newBufferWithLength:options:", size.to_u64, 0_u64)
      end

      def contents(buffer : Void*) : UInt8*
        ObjC.send(Pointer(UInt8), buffer, "contents")
      end

      # Returns the pipeline of *variant*; raises `DeviceError` with Metal's
      # message when it does not build.
      def pipeline(variant : Variant) : Void*
        ObjC.autoreleasepool do
          options = ObjC.send(Pointer(Void), ObjC.send(Pointer(Void), ObjC.cls("MTLCompileOptions"), "alloc"), "init")
          ObjC.send(Nil, options, "setFastMathEnabled:", 0_u32)
          ObjC.send(Nil, options, "setLanguageVersion:", METAL_4_LANGUAGE)
          error = Pointer(Void*).malloc(1)
          library = ObjC.send(Pointer(Void), @device, "newLibraryWithSource:options:error:",
            ObjC.string(variant.source), options, error)
          raise DeviceError.new(ObjC.describe(error.value)) if library.null?
          function = ObjC.send(Pointer(Void), library, "newFunctionWithName:", ObjC.string("matrix_units"))
          made = ObjC.send(Pointer(Void), @device, "newComputePipelineStateWithFunction:error:", function, error)
          raise DeviceError.new(ObjC.describe(error.value)) if made.null?
          width = ObjC.send(UInt64, made, "threadExecutionWidth")
          most = ObjC.send(UInt64, made, "maxTotalThreadsPerThreadgroup")
          raise DeviceError.new("SIMD groups of #{width}, #{most} threads at most") if width != 32 || most < THREADS
          made
        end
      end

      # Returns the median seconds of GPU time that *pipeline* takes to fill the
      # last of *buffers*.
      def seconds(pipeline : Void*, buffers : Array(Void*), k : Int32, n : Int32) : Float64
        WARMUPS.times { run(pipeline, buffers, k, n) }
        Array.new(ROUNDS) { run(pipeline, buffers, k, n) }.sort[ROUNDS // 2]
      end

      private def run(pipeline : Void*, buffers : Array(Void*), k : Int32, n : Int32) : Float64
        dims = StaticArray[ROWS.to_u32, n.to_u32, k.to_u32, 0_u32]
        groups = StaticArray[(n // TILE).to_u64, (ROWS // TILE).to_u64, 1_u64]
        threads = StaticArray[THREADS.to_u64, 1_u64, 1_u64]
        ObjC.autoreleasepool do
          commands = ObjC.send(Pointer(Void), @queue, "commandBuffer")
          encoder = ObjC.send(Pointer(Void), commands, "computeCommandEncoder")
          ObjC.send(Nil, encoder, "setComputePipelineState:", pipeline)
          buffers.each_with_index { |buffer, i| ObjC.send(Nil, encoder, "setBuffer:offset:atIndex:", buffer, 0_u64, i.to_u64) }
          ObjC.send(Nil, encoder, "setBytes:length:atIndex:", dims.to_unsafe.as(Void*), 16_u64, buffers.size.to_u64)
          ObjC.send(Nil, encoder, "dispatchThreadgroups:threadsPerThreadgroup:", groups.to_unsafe, threads.to_unsafe)
          ObjC.send(Nil, encoder, "endEncoding")
          ObjC.send(Nil, commands, "commit")
          ObjC.send(Nil, commands, "waitUntilCompleted")
          failure = ObjC.send(Pointer(Void), commands, "error")
          raise ExecutionError.new(ObjC.describe(failure)) unless failure.null?
          ObjC.send(Float64, commands, "GPUEndTime") - ObjC.send(Float64, commands, "GPUStartTime")
        end
      end
    end

    # Returns the median seconds of GPU time the library's kernel takes for the
    # same product, without quantising the activations.
    def self.library_seconds(device : Metal, k : Int32, n : Int32) : Float64
      rng = Random.new(2)
      drawn = Array(Float32).new(8191) { rng.rand(-1f32...1f32) }
      matrix = ->(rows : Int32) { Tensor.from(Array(Float32).new(rows * k) { |i| drawn.unsafe_fetch(i % 8191) }, [rows, k], device) }
      weight = matrix.call(n).quantize(DType::Q4_0).realize
      x = matrix.call(ROWS).realize
      WARMUPS.times { x.linear(weight).realize }
      times = Array.new(ROUNDS) do
        profile = Metal::Profile.new(per_kernel: true)
        device.profile = profile
        x.linear(weight).realize
        profile.kernels["BlockMatMul"][1]
      end
      device.profile = nil
      times.sort[ROUNDS // 2]
    end

    def self.run : Nil
      device = Metal.default
      probe = Probe.new(LibMetal.MTLCreateSystemDefaultDevice)
      abort "#{device.name} has no Metal 4" unless probe.supported?
      pipelines = VARIANTS.map do |variant|
        {variant, probe.pipeline(variant)}
      rescue error : DeviceError
        puts "#{variant.name} does not build:\n#{error.message}\n\n"
        {variant, nil}
      end
      SHAPES.each do |(name, k, n)|
        operands = Operands.new(k, n)
        inputs = [operands.weights, operands.scales.to_unsafe_bytes, operands.activations].map { |bytes| probe.buffer(bytes) }
        output = probe.buffer(ROWS * n * 4)
        expected = {operands.expected(scaled: false), operands.expected(scaled: true)}
        puts "#{device.name}: #{name}, [#{ROWS},#{k}]·[#{n},#{k}]ᵀ Q4_0"
        puts
        puts "variant|ms|G multiply-adds/s|wrong"
        puts "-------|--|-----------------|-----"
        pipelines.each do |variant, pipeline|
          next unless pipeline
          probe.contents(output).clear(ROWS * n * 4)
          seconds = probe.seconds(pipeline, inputs + [output], k, n)
          host = expected[variant.scaling == 0 ? 0 : 1]
          puts row(variant.name, k, n, seconds, "#{wrong(probe.contents(output).as(Float32*), n, host)} of #{host.size}")
        end
        (inputs + [output]).each { |buffer| ObjC.release(buffer) }
        puts row("the library's kernel", k, n, library_seconds(device, k, n), "")
        puts
      end
    end
  {% end %}
end

{% if flag?(:darwin) && flag?(:aarch64) %}
  MatrixUnits.run
{% else %}
  abort "Metal needs Apple Silicon"
{% end %}
