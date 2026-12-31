# Times ways to multiply one row of activations by Q4_K weights on Metal, as
# decoding does (q4_k_lanes.metal), beside the library's kernels for Q4_K and
# Q4_1 and beside only reading the weights:
#
#     crystal run --release bench/q4_k_lanes.cr
#
# Cells are GB/s of weights, by the width of a row in Muse Glimmer's products,
# each over 150 MB of weights or more so that none fits a cache. "ms a token"
# is the time all of that model's products would take at those rates. "Unlike"
# counts the outputs whose bits differ from the library's.
require "../src/tensomite"
{% if flag?(:darwin) && flag?(:aarch64) %}
  require "../src/tensomite/metal"
{% end %}

include Tensomite

module LaneBench
  ROUNDS = 15
  # Products in a command buffer, so that the GPU has time to reach its speed.
  REPEATS = 8
  # SIMD groups in a threadgroup, as in the library.
  GROUPS = 4
  # Muse Glimmer's products, as {name, k, outputs timed, outputs a token}.
  SHAPES = [
    {"mlp in", 6656, 39_936, 52_i64 * 39_936},
    {"mlp down", 19_968, 13_312, 52_i64 * 6656},
    {"q, k, v, gate, head", 6656, 43_520, 52_i64 * 8704 + 202_048},
    {"attention out", 4096, 66_560, 52_i64 * 6656},
  ]

  # A kernel to time: its weights' format, and the outputs of each SIMD group.
  record Variant, name : String, kernel : String, format : DType = DType::Q4_K, outputs : Int32 = 1

  VARIANTS = [
    Variant.new("a pair a lane, the library's", "block_matmul_lanes_q4_k"),
    Variant.new("half a pair, by bytes", "q4_k_halves_bytes"),
    Variant.new("half a pair, masked words", "q4_k_halves_masks"),
    Variant.new("half a pair, dots", "q4_k_halves_dots"),
    Variant.new("by bytes, unordered", "q4_k_halves_bytes_unordered"),
    Variant.new("masked words, unordered", "q4_k_halves_masks_unordered"),
    Variant.new("dots, unordered", "q4_k_halves_dots_unordered"),
    Variant.new("float activations, unordered", "q4_k_floats_1"),
    Variant.new("the same, two outputs", "q4_k_floats_2", outputs: 2),
    Variant.new("reading only", "block_matmul_stream_f32"),
    Variant.new("Q4_1, the library's", "block_matmul_lanes_f32", DType::Q4_1),
  ]

  # Returns blocks of *format* for *n* rows of *k* values: 8,191 random bytes
  # repeated, with every scale and minimum about 0.001.
  def self.weights(format : DType, n : Int32, k : Int32) : Memory
    rng = Random.new(1)
    drawn = Bytes.new(8191) { rng.rand(UInt8) }
    size = format.block_bytes
    Memory.allocate(format.bytes_for(n.to_i64 * k)).tap do |bytes|
      bytes.size.times { |i| bytes.pointer[i] = {1, 3}.includes?(i % size) ? 0x14_u8 : drawn.unsafe_fetch(i % 8191) }
    end
  end

  {% if flag?(:darwin) && flag?(:aarch64) %}
    SOURCE = {{ read_file("#{__DIR__}/../src/tensomite/metal/prelude.metal") }} +
             {{ read_file("#{__DIR__}/../src/tensomite/metal/kernels.metal") }} +
             {{ read_file("#{__DIR__}/q4_k_lanes.metal") }}

    # Runs kernels on the default GPU, outside the library's own queue.
    class Runner
      @device : Void*
      @queue : Void*
      @library : Void*

      def initialize
        @device = LibMetal.MTLCreateSystemDefaultDevice
        @queue = ObjC.send(Pointer(Void), @device, "newCommandQueue")
        options = ObjC.send(Pointer(Void), ObjC.send(Pointer(Void), ObjC.cls("MTLCompileOptions"), "alloc"), "init")
        ObjC.send(Nil, options, "setFastMathEnabled:", 0_u32)
        error = Pointer(Void*).malloc(1)
        @library = ObjC.send(Pointer(Void), @device, "newLibraryWithSource:options:error:", ObjC.string(SOURCE), options, error)
        raise DeviceError.new(ObjC.describe(error.value)) if @library.null?
      end

      # Returns the pipeline of *kernel*, or raises `DeviceError`.
      def pipeline(kernel : String) : Void*
        function = ObjC.send(Pointer(Void), @library, "newFunctionWithName:", ObjC.string(kernel))
        raise DeviceError.new("no kernel #{kernel}") if function.null?
        error = Pointer(Void*).malloc(1)
        made = ObjC.send(Pointer(Void), @device, "newComputePipelineStateWithFunction:error:", function, error)
        raise DeviceError.new(ObjC.describe(error.value)) if made.null?
        width = ObjC.send(UInt64, made, "threadExecutionWidth")
        raise DeviceError.new("#{kernel} runs SIMD groups of #{width}, not 32") unless width == 32
        made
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

      # Returns the seconds of GPU time that `REPEATS` runs of *pipeline* take,
      # each of *groups* threadgroups.
      def seconds(pipeline : Void*, buffers : Array(Void*), constants : Array(Bytes), groups : Int32) : Float64
        grid = StaticArray[groups.to_u64, 1_u64, 1_u64]
        threads = StaticArray[32_u64 * GROUPS, 1_u64, 1_u64]
        ObjC.autoreleasepool do
          commands = ObjC.send(Pointer(Void), @queue, "commandBuffer")
          encoder = ObjC.send(Pointer(Void), commands, "computeCommandEncoder")
          ObjC.send(Nil, encoder, "setComputePipelineState:", pipeline)
          buffers.each_with_index { |buffer, i| ObjC.send(Nil, encoder, "setBuffer:offset:atIndex:", buffer, 0_u64, i.to_u64) }
          constants.each_with_index(buffers.size) do |bytes, i|
            ObjC.send(Nil, encoder, "setBytes:length:atIndex:", bytes.to_unsafe.as(Void*), bytes.size.to_u64, i.to_u64)
          end
          REPEATS.times do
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

    # Times the variants on one shape and returns, for each, its GB/s and how
    # many outputs are unlike the first variant's. They take turns, so that a
    # GPU growing warm slows them alike.
    def self.measure(runner : Runner, pipelines : Array(Void*), k : Int32, n : Int32) : Array({Float64, Int32})
      rng = Random.new(2)
      scales = Slice(Float32).new(k // 32) { rng.rand(0.001f32..0.02f32) }
      qs = Slice(Int8).new(k) { rng.rand(-127..127).to_i8 }
      sums = Slice(Float32).new(k // 32) { |i| qs[i * 32, 32].sum(0, &.to_i32).to_f32 * scales[i] }
      floats = Slice(Float32).new(k) { |i| qs[i].to_f32 * scales[i // 32] }
      shared = [runner.buffer(scales), runner.buffer(sums), runner.buffer(qs)]
      output, x = runner.buffer(Slice(Float32).new(n)), runner.buffer(floats)
      held = {DType::Q4_K, DType::Q4_1}.to_h { |format| {format, runner.buffer(weights(format, n, k))} }
      times = VARIANTS.map { [] of Float64 }
      results = VARIANTS.map { [] of UInt32 }
      (ROUNDS + 1).times do |round|
        VARIANTS.each_with_index do |variant, i|
          kind = variant.format.q4_k? ? 3_u32 : 2_u32
          constants = [Slice[kind, variant.format.block_bytes.to_u32, 0_u32].to_unsafe_bytes,
                       Slice[n.to_u32, k.to_u32, 0_u32, 0_u32].to_unsafe_bytes, Slice[n.to_u32].to_unsafe_bytes]
          per = GROUPS * variant.outputs
          seconds = runner.seconds(pipelines[i], [held[variant.format], *shared, output, x], constants, (n + per - 1) // per)
          # The first round warms up.
          times[i] << seconds if round > 0
          results[i] = Slice.new(runner.contents(output).as(UInt32*), n).to_a if round == 0
        end
      end
      (shared + [output, x] + held.values).each { |buffer| ObjC.release(buffer) }
      VARIANTS.map_with_index do |variant, i|
        bytes = variant.format.bytes_for(n.to_i64 * k) * REPEATS
        {bytes / times[i].sort[ROUNDS // 2] / 1e9, results[i].zip(results[0]).count { |a, b| a != b }}
      end
    end

    def self.run : Nil
      runner = Runner.new
      pipelines = VARIANTS.map { |variant| runner.pipeline(variant.kernel) }
      measured = SHAPES.map { |(_, k, n, _)| measure(runner, pipelines, k, n) }
      puts "#{Metal.default.name}; GB/s of weights"
      puts
      puts "variant|#{SHAPES.map { |(name, k, _, _)| "#{name} (#{k})" }.join('|')}|ms a token|unlike"
      puts "-------|#{SHAPES.map { "---" }.join('|')}|---|---"
      VARIANTS.each_with_index do |variant, i|
        token = SHAPES.each_with_index.sum do |(_, k, _, outputs), shape|
          variant.format.bytes_for(outputs * k) / measured[shape][i][0] / 1e6
        end
        rates = measured.map { |shape| shape[i][0].round(1) }
        puts "#{variant.name}|#{rates.join('|')}|#{token.round(1)}|#{variant.format.q4_k? ? measured.sum { |shape| shape[i][1] } : "-"}"
      end
    end
  {% end %}
end

{% if flag?(:darwin) && flag?(:aarch64) %}
  LaneBench.run
{% else %}
  abort "Metal needs Apple Silicon"
{% end %}
