# Finds what the M5's matrix units spend a prompt's Q4_K products on, and times
# other ways to make them (q4_k_prompt.metal):
#
#     crystal run --release bench/q4_k_prompt.cr
#
# "Unlike" counts the outputs whose bits differ from the library's: none should,
# but where a variant leaves work out, marked "-". "T/s" is the multiply-adds a
# second, in trillions, over both products. "Memory" is the threadgroup memory a
# kernel takes, and "threads" the most a threadgroup may have, which falls as
# registers run short. The variants take turns, so that a GPU growing warm slows
# them alike. Needs a GPU of the M5's family or later.
require "../src/tensomite"
{% if flag?(:darwin) && flag?(:aarch64) %}
  require "../src/tensomite/metal"
{% end %}

include Tensomite

module PromptBench
  # A kernel to time, whose threadgroups have *simds* SIMD groups, each of 16 rows.
  # Those that leave work out are not *exact*.
  record Variant, name : String, kernel : String, simds : Int32 = 4, exact : Bool = true do
    # The rows of a threadgroup.
    def tall : Int32
      simds * 16
    end
  end

  ROUNDS   =   9
  ROWS     = 512
  SHAPES   = [{"mlp in", 6656, 39_936}, {"mlp down", 19_968, 6656}]
  VARIANTS = [
    Variant.new("the library's", "block_matmul_units_q4_k"),
    Variant.new("128 rows a tile, sums in place", "halves_plain", 8),
    Variant.new("the same, in pairs", "halves_paired", 8),
    Variant.new("in pairs, 64 rows a tile", "halves_paired_64"),
    Variant.new("in pairs, single floats", "halves_paired_flat", 8),
    Variant.new("in pairs, no minimums", "halves_paired_none", 8, exact: false),
    Variant.new("minimums by the units", "halves_units", 8),
    Variant.new("the same, in pairs", "halves_paired_units", 8),
    Variant.new("the same, single floats", "halves_paired_units_flat", 8),
  ]

  # Returns *n* rows of *k* Q4_K weights: 8,191 random bytes repeated, with every
  # scale and minimum about 0.001.
  def self.weights(n : Int32, k : Int32) : Memory
    rng = Random.new(1)
    drawn = Bytes.new(8191) { rng.rand(UInt8) }
    Memory.allocate(DType::Q4_K.bytes_for(n.to_i64 * k)).tap do |bytes|
      bytes.size.times { |i| bytes.pointer[i] = {1, 3}.includes?(i % 144) ? 0x14_u8 : drawn.unsafe_fetch(i % 8191) }
    end
  end

  {% if flag?(:darwin) && flag?(:aarch64) %}
    METAL_4 = 4_u64 << 16
    HEADERS = "#include <metal_stdlib>\n#include <metal_tensor>\n" \
              "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    PRELUDE = {{ read_file("#{__DIR__}/../src/tensomite/metal/prelude.metal") }}
    UNITS   = {{ read_file("#{__DIR__}/../src/tensomite/metal/matrix_units.metal") }}
    PROBE   = {{ read_file("#{__DIR__}/q4_k_prompt.metal") }}
    SOURCE  = HEADERS + PRELUDE + UNITS + PROBE

    # Runs kernels on the default GPU, outside the library's own queue.
    class Runner
      @device : Void*
      @queue : Void*
      @libraries = {} of Bool => Void*

      def initialize
        @device = LibMetal.MTLCreateSystemDefaultDevice
        @queue = ObjC.send(Pointer(Void), @device, "newCommandQueue")
      end

      # Returns the pipeline of *variant*, or raises `DeviceError`.
      def pipeline(variant : Variant) : Void*
        function = ObjC.send(Pointer(Void), library(variant.kernel.matches?(/^halves.*units/)), "newFunctionWithName:", ObjC.string(variant.kernel))
        raise DeviceError.new("no kernel #{variant.kernel}") if function.null?
        error = Pointer(Void*).malloc(1)
        made = ObjC.send(Pointer(Void), @device, "newComputePipelineStateWithFunction:error:", function, error)
        raise DeviceError.new(ObjC.describe(error.value)) if made.null?
        raise DeviceError.new("SIMD groups of #{property(made, "threadExecutionWidth")}") unless property(made, "threadExecutionWidth") == 32
        made
      end

      # Returns the number that *name* gives for *pipeline*.
      def property(pipeline : Void*, name : String) : UInt64
        ObjC.send(UInt64, pipeline, name)
      end

      # Returns the kernels, with those whose units multiply minimums only if *lows*:
      # a compiler that refuses these leaves the others to be timed.
      private def library(lows : Bool) : Void*
        @libraries[lows] ||= compile(lows ? "#define UNIT_LOWS\n" + SOURCE : SOURCE)
      end

      private def compile(source : String) : Void*
        options = ObjC.send(Pointer(Void), ObjC.send(Pointer(Void), ObjC.cls("MTLCompileOptions"), "alloc"), "init")
        ObjC.send(Nil, options, "setFastMathEnabled:", 0_u32)
        ObjC.send(Nil, options, "setLanguageVersion:", METAL_4)
        error = Pointer(Void*).malloc(1)
        library = ObjC.send(Pointer(Void), @device, "newLibraryWithSource:options:error:", ObjC.string(source), options, error)
        raise DeviceError.new(ObjC.describe(error.value)) if library.null?
        library
      end

      # Returns a new buffer holding *data*.
      def buffer(data : Memory) : Void*
        made = ObjC.send(Pointer(Void), @device, "newBufferWithLength:options:", data.size.to_u64, 0_u64)
        raise DeviceError.new("no memory for #{data.size} bytes") if made.null?
        data.copy_to(Memory.new(contents(made), data.size))
        made
      end

      def buffer(data : Slice(T)) : Void* forall T
        buffer(Memory.new(data.to_unsafe.as(UInt8*), data.bytesize.to_i64))
      end

      def contents(buffer : Void*) : UInt8*
        ObjC.send(Pointer(UInt8), buffer, "contents")
      end

      # Returns the seconds of GPU time that *pipeline* takes for *groups*
      # threadgroups of *size* threads.
      def seconds(pipeline : Void*, buffers : Array(Void*), constants : Array(Bytes), groups : {Int32, Int32}, size : Int32) : Float64
        grid = StaticArray[groups[0].to_u64, groups[1].to_u64, 1_u64]
        threads = StaticArray[size.to_u64, 1_u64, 1_u64]
        ObjC.autoreleasepool do
          commands = ObjC.send(Pointer(Void), @queue, "commandBuffer")
          encoder = ObjC.send(Pointer(Void), commands, "computeCommandEncoder")
          ObjC.send(Nil, encoder, "setComputePipelineState:", pipeline)
          buffers.each_with_index { |buffer, i| ObjC.send(Nil, encoder, "setBuffer:offset:atIndex:", buffer, 0_u64, i.to_u64) }
          constants.each_with_index(buffers.size) do |bytes, i|
            ObjC.send(Nil, encoder, "setBytes:length:atIndex:", bytes.to_unsafe.as(Void*), bytes.size.to_u64, i.to_u64)
          end
          ObjC.send(Nil, encoder, "dispatchThreadgroups:threadsPerThreadgroup:", grid.to_unsafe, threads.to_unsafe)
          ObjC.send(Nil, encoder, "endEncoding")
          ObjC.send(Nil, commands, "commit")
          ObjC.send(Nil, commands, "waitUntilCompleted")
          failure = ObjC.send(Pointer(Void), commands, "error")
          raise ExecutionError.new(ObjC.describe(failure)) unless failure.null?
          ObjC.send(Float64, commands, "GPUEndTime") - ObjC.send(Float64, commands, "GPUStartTime")
        end
      end
    end

    # Times *variants* on a product of `ROWS` rows by *n* of *k* weights. Returns for
    # each the median seconds, and how many outputs are unlike those of the first.
    def self.measure(runner : Runner, variants : Array({Variant, Void*}), k : Int32, n : Int32) : Array({Float64, Int32})
      rng = Random.new(2)
      drawn = Array(Int8).new(8191) { rng.rand(-127..127).to_i8 }
      qs = Slice(Int8).new(ROWS * k) { |i| drawn.unsafe_fetch(i % 8191) }
      sums = Slice(Int16).new(ROWS * k // 32) { |i| qs[i * 32, 32].sum(0, &.to_i32).to_i16 }
      # Each sum as two bytes, low and high: 128 · high + low, low from -64 to 63.
      parts = Slice(Int8).new(sums.size * 2 + 16) do |i|
        next 0_i8 if i >= sums.size * 2
        high = (sums[i // 2].to_i32 + 64) >> 7
        (i.even? ? sums[i // 2].to_i32 - high * 128 : high).to_i8
      end
      scales = Slice(Float32).new(ROWS * k // 128) { rng.rand(0.001f32..0.02f32) }
      output = runner.buffer(Slice(Float32).new(ROWS * n))
      buffers = [runner.buffer(weights(n, k)), runner.buffer(scales), runner.buffer(sums), runner.buffer(qs), output, runner.buffer(parts)]
      constants = [Slice[3_u32, 144_u32, 0_u32].to_unsafe_bytes, Slice[n.to_u32, k.to_u32, 0_u32, 0_u32].to_unsafe_bytes,
                   Slice[(ROWS * n).to_u32].to_unsafe_bytes]
      run = ->(variant : Variant, pipeline : Void*) do
        runner.seconds(pipeline, buffers, constants, {(n + 63) // 64, ROWS // variant.tall}, variant.simds * 32)
      end
      held = Slice(UInt32).empty
      unlike = variants.map_with_index do |(variant, pipeline), i|
        runner.contents(output).clear(ROWS * n * 4)
        run.call(variant, pipeline)
        made = Slice.new(runner.contents(output).as(UInt32*), ROWS * n)
        held = made.dup if i == 0
        (0...made.size).count { |j| made[j] != held[j] }
      end
      times = variants.map { [] of Float64 }
      # The first rounds warm up.
      (ROUNDS + 2).times do |round|
        variants.each_with_index do |(variant, pipeline), i|
          seconds = run.call(variant, pipeline)
          times[i] << seconds if round >= 2
        end
      end
      buffers.uniq.each { |buffer| ObjC.release(buffer) }
      times.zip(unlike).map { |taken, count| {taken.sort[ROUNDS // 2], count} }
    end

    def self.run : Nil
      device = Metal.default
      abort "#{device.name} has no matrix units" unless device.has_matrix_units?
      runner = Runner.new
      variants = VARIANTS.compact_map do |variant|
        {variant, runner.pipeline(variant)}
      rescue error : DeviceError
        puts "#{variant.name} does not build: #{error.message}\n\n"
        nil
      end
      measured = SHAPES.map { |(_, k, n)| measure(runner, variants, k, n) }
      work = SHAPES.sum { |(_, k, n)| ROWS.to_f * k * n }
      puts "#{device.name}; #{ROWS} rows by Q4_K weights, ms a product"
      puts
      puts "variant|#{SHAPES.map { |(name, k, n)| "#{name} [#{n},#{k}]" }.join('|')}|T/s|unlike|memory|threads"
      puts "-------|#{SHAPES.map { "--" }.join('|')}|---|------|------|-------"
      variants.each_with_index do |(variant, pipeline), i|
        cells = measured.map { |shape| "%.2f" % (shape[i][0] * 1e3) }
        cells << "%.1f" % (work / measured.sum { |shape| shape[i][0] } / 1e12)
        cells << (variant.exact ? measured.sum { |shape| shape[i][1] }.to_s : "-")
        cells << runner.property(pipeline, "staticThreadgroupMemoryLength").to_s
        cells << runner.property(pipeline, "maxTotalThreadsPerThreadgroup").to_s
        puts "#{variant.name}|#{cells.join('|')}"
      end
    end
  {% end %}
end

{% if flag?(:darwin) && flag?(:aarch64) %}
  PromptBench.run
{% else %}
  abort "Metal needs Apple Silicon"
{% end %}
