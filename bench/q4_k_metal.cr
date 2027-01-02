# Times ways to multiply by Q4_K weights on Metal with one activation scale to 128
# values, for a prompt's rows on the M5's matrix units (q4_k_units.metal) and for
# one row, as in decoding, on lanes (q4_k_lanes.metal):
#
#     crystal run --release bench/q4_k_metal.cr
#
# "Before" is the library's kernel when 32 values shared a scale, and "now" its
# kernel at present. "Unlike" counts the outputs whose bits differ from those of
# "now": none should. "Memory" is the threadgroup memory a kernel takes, and
# "threads" the most a threadgroup may have, which falls as registers run short.
# The variants take turns, so that a GPU growing warm slows them alike.
require "../src/tensomite"
{% if flag?(:darwin) && flag?(:aarch64) %}
  require "../src/tensomite/metal"
{% end %}

include Tensomite

module Q4KBench
  # A kernel to time, in the source file that holds it. *wide* kernels take
  # activations with one scale to 128 values.
  record Variant, name : String, kernel : String, source : String, wide : Bool = true

  # A product by *n* rows of *k* weights, *a_token* of which Muse Glimmer makes
  # for each token it decodes.
  record Shape, name : String, k : Int32, n : Int32, a_token : Int64 = 0_i64

  PROMPT_ROWS     = 512
  PROMPT_SHAPES   = [Shape.new("mlp in", 6656, 39_936), Shape.new("mlp down", 19_968, 6656)]
  PROMPT_VARIANTS = [
    Variant.new("before", "block_matmul_units_q4_k", "before", wide: false),
    Variant.new("now", "block_matmul_units_q4_k", "units"),
    Variant.new("codes in a flat array", "units_flat_128", "units"),
    Variant.new("the same, 64 values a stage", "units_flat_64", "units"),
    Variant.new("the same, unrolled", "units_flat_64_unrolled", "units"),
    Variant.new("codes in the weights, 64 a stage", "units_split_64", "units"),
    Variant.new("codes in the weights, 128 a stage", "units_split_128", "units"),
  ]

  # Weights enough that none fits a cache.
  TOKEN_SHAPES = [
    Shape.new("mlp in", 6656, 39_936, 52_i64 * 39_936),
    Shape.new("mlp down", 19_968, 13_312, 52_i64 * 6656),
    Shape.new("q, k, v, gate, head", 6656, 43_520, 52_i64 * 8704 + 202_048),
    Shape.new("attention out", 4096, 66_560, 52_i64 * 6656),
  ]
  TOKEN_VARIANTS = [
    Variant.new("before", "lanes_before", "lanes", wide: false),
    Variant.new("now", "block_matmul_lanes_q4_k", "lanes"),
    Variant.new("codes by shifts", "lanes_shifts", "lanes"),
    Variant.new("the same, pairs shuffled", "lanes_pairs", "lanes"),
    Variant.new("the same, quad sums", "lanes_quads", "lanes"),
    Variant.new("the same, one step of shuffles", "lanes_others", "lanes"),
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
    KERNELS = {{ read_file("#{__DIR__}/../src/tensomite/metal/kernels.metal") }}
    UNITS   = {{ read_file("#{__DIR__}/../src/tensomite/metal/matrix_units.metal") }}
    SOURCES = {
      "before" => HEADERS + PRELUDE + {{ read_file("#{__DIR__}/q4_k_units_before.metal") }},
      "units"  => HEADERS + PRELUDE + UNITS + {{ read_file("#{__DIR__}/q4_k_units.metal") }},
      "lanes"  => PRELUDE + KERNELS + {{ read_file("#{__DIR__}/q4_k_lanes_before.metal") }} +
                 {{ read_file("#{__DIR__}/q4_k_lanes.metal") }},
    }

    # Runs kernels on the default GPU, outside the library's own queue.
    class Runner
      @device : Void*
      @queue : Void*
      @libraries = {} of String => Void*

      def initialize
        @device = LibMetal.MTLCreateSystemDefaultDevice
        @queue = ObjC.send(Pointer(Void), @device, "newCommandQueue")
      end

      # Returns the pipeline of *variant*, or raises `DeviceError`.
      def pipeline(variant : Variant) : Void*
        library = @libraries[variant.source] ||= compile(variant.source)
        function = ObjC.send(Pointer(Void), library, "newFunctionWithName:", ObjC.string(variant.kernel))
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

      private def compile(source : String) : Void*
        options = ObjC.send(Pointer(Void), ObjC.send(Pointer(Void), ObjC.cls("MTLCompileOptions"), "alloc"), "init")
        ObjC.send(Nil, options, "setFastMathEnabled:", 0_u32)
        ObjC.send(Nil, options, "setLanguageVersion:", METAL_4) unless source == "lanes"
        error = Pointer(Void*).malloc(1)
        library = ObjC.send(Pointer(Void), @device, "newLibraryWithSource:options:error:", ObjC.string(SOURCES[source]), options, error)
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

      # Returns the seconds of GPU time that *repeats* runs of *pipeline* take
      # together, each of *groups* threadgroups of 128 threads.
      def seconds(pipeline : Void*, buffers : Array(Void*), constants : Array(Bytes), groups : {Int32, Int32}, repeats : Int32) : Float64
        grid = StaticArray[groups[0].to_u64, groups[1].to_u64, 1_u64]
        threads = StaticArray[128_u64, 1_u64, 1_u64]
        ObjC.autoreleasepool do
          commands = ObjC.send(Pointer(Void), @queue, "commandBuffer")
          encoder = ObjC.send(Pointer(Void), commands, "computeCommandEncoder")
          ObjC.send(Nil, encoder, "setComputePipelineState:", pipeline)
          buffers.each_with_index { |buffer, i| ObjC.send(Nil, encoder, "setBuffer:offset:atIndex:", buffer, 0_u64, i.to_u64) }
          constants.each_with_index(buffers.size) do |bytes, i|
            ObjC.send(Nil, encoder, "setBytes:length:atIndex:", bytes.to_unsafe.as(Void*), bytes.size.to_u64, i.to_u64)
          end
          repeats.times do
            ObjC.send(Nil, encoder, "dispatchThreadgroups:threadsPerThreadgroup:", grid.to_unsafe, threads.to_unsafe)
          end
          ObjC.send(Nil, encoder, "endEncoding")
          ObjC.send(Nil, commands, "commit")
          ObjC.send(Nil, commands, "waitUntilCompleted")
          failure = ObjC.send(Pointer(Void), commands, "error")
          raise ExecutionError.new(ObjC.describe(failure)) unless failure.null?
          ObjC.send(Float64, commands, "GPUEndTime") - ObjC.send(Float64, commands, "GPUStartTime")
        end
      end
    end

    # Times *variants* on *rows* rows by *shape*, and returns for each the median
    # seconds of a product, and how many outputs are unlike those of the second.
    def self.measure(runner : Runner, variants : Array(Variant), pipelines : Array(Void*), shape : Shape, rows : Int32,
                     groups : {Int32, Int32}, rounds : Int32, repeats : Int32) : Array({Float64, Int32})
      k, n = shape.k, shape.n
      rng = Random.new(2)
      drawn = Array(Int8).new(8191) { rng.rand(-127..127).to_i8 }
      qs = Slice(Int8).new(rows * k) { |i| drawn.unsafe_fetch(i % 8191) }
      whole = Slice(Int16).new(rows * k // 32) { |i| qs[i * 32, 32].sum(0, &.to_i32).to_i16 }
      scales = Slice(Float32).new(rows * k // 32) { rng.rand(0.001f32..0.02f32) }
      narrow = {runner.buffer(scales), runner.buffer(Slice(Float32).new(whole.size) { |i| whole[i].to_f32 * scales[i] })}
      wide = {runner.buffer(scales[0, scales.size // 4]), runner.buffer(whole)}
      w, y, output = runner.buffer(weights(n, k)), runner.buffer(qs), runner.buffer(Slice(Float32).new(rows * n))
      constants = [Slice[3_u32, 144_u32, 0_u32].to_unsafe_bytes, Slice[n.to_u32, k.to_u32, 0_u32, 0_u32].to_unsafe_bytes,
                   Slice[(rows * n).to_u32].to_unsafe_bytes]
      buffers = variants.map { |variant| [w, *(variant.wide ? wide : narrow), y, output, output] }
      results = variants.map_with_index do |_, i|
        runner.contents(output).clear(rows * n * 4)
        runner.seconds(pipelines[i], buffers[i], constants, groups, 1)
        Slice.new(runner.contents(output).as(UInt32*), rows * n).dup
      end
      times = variants.map { [] of Float64 }
      # The first rounds warm up.
      (rounds + 2).times do |round|
        variants.each_index do |i|
          seconds = runner.seconds(pipelines[i], buffers[i], constants, groups, repeats) / repeats
          times[i] << seconds if round >= 2
        end
      end
      {w, y, output, *narrow, *wide}.each { |buffer| ObjC.release(buffer) }
      variants.map_with_index do |_, i|
        {times[i].sort[rounds // 2], (0...rows * n).count { |j| results[i][j] != results[1][j] }}
      end
    end

    # Prints the table of *variants*, whose first columns are *cells*.
    def self.table(runner : Runner, variants : Array(Variant), pipelines : Array(Void*), headers : Array(String),
                   unlike : Array(Int32), & : Int32 -> Array(String)) : Nil
      puts "variant|#{headers.join('|')}|unlike|memory|threads"
      puts "-------|#{headers.map { "--" }.join('|')}|------|------|-------"
      variants.each_with_index do |variant, i|
        memory = runner.property(pipelines[i], "staticThreadgroupMemoryLength")
        most = runner.property(pipelines[i], "maxTotalThreadsPerThreadgroup")
        puts "#{variant.name}|#{(yield i).join('|')}|#{variant.wide ? unlike[i] : "-"}|#{memory}|#{most}"
      end
      puts
    end

    def self.prompts(runner : Runner) : Nil
      pipelines = PROMPT_VARIANTS.map { |variant| runner.pipeline(variant) }
      measured = PROMPT_SHAPES.map do |shape|
        measure(runner, PROMPT_VARIANTS, pipelines, shape, PROMPT_ROWS, {(shape.n + 63) // 64, (PROMPT_ROWS + 63) // 64}, 9, 1)
      end
      puts "#{PROMPT_ROWS} rows on the matrix units, ms a product"
      puts
      unlike = PROMPT_VARIANTS.map_with_index { |_, i| measured.sum { |shape| shape[i][1] } }
      table(runner, PROMPT_VARIANTS, pipelines, PROMPT_SHAPES.map { |shape| "#{shape.name} [#{shape.n},#{shape.k}]" }, unlike) do |i|
        measured.map { |shape| "%.2f" % (shape[i][0] * 1e3) }
      end
    end

    def self.tokens(runner : Runner) : Nil
      pipelines = TOKEN_VARIANTS.map { |variant| runner.pipeline(variant) }
      measured = TOKEN_SHAPES.map do |shape|
        measure(runner, TOKEN_VARIANTS, pipelines, shape, 1, {(shape.n + 3) // 4, 1}, 15, 8)
      end
      puts "One row on lanes, GB/s of weights, and ms for all of Muse Glimmer's products of a token"
      puts
      unlike = TOKEN_VARIANTS.map_with_index { |_, i| measured.sum { |shape| shape[i][1] } }
      table(runner, TOKEN_VARIANTS, pipelines, TOKEN_SHAPES.map(&.name) + ["ms a token"], unlike) do |i|
        token = TOKEN_SHAPES.zip(measured).sum { |shape, times| times[i][0] * shape.a_token / shape.n }
        rates = TOKEN_SHAPES.zip(measured).map { |shape, times| DType::Q4_K.bytes_for(shape.n.to_i64 * shape.k) / times[i][0] / 1e9 }
        rates.map { |rate| "%.1f" % rate } + ["%.1f" % (token * 1e3)]
      end
    end

    def self.run : Nil
      puts Metal.default.name
      puts
      runner = Runner.new
      if Metal.default.has_matrix_units?
        prompts(runner)
      else
        puts "No matrix units: needs an M5 or later.\n\n"
      end
      tokens(runner)
    end
  {% end %}
end

{% if flag?(:darwin) && flag?(:aarch64) %}
  Q4KBench.run
{% else %}
  abort "Metal needs Apple Silicon"
{% end %}
