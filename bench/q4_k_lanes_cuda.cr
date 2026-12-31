# Times ways to load the weights of a product by Q4_K on CUDA, for one row as
# decoding has (q4_k_lanes_cuda.cu), beside the library's kernels for Q4_K and
# Q4_1 and beside only reading the weights:
#
#     crystal run --release -Dcuda bench/q4_k_lanes_cuda.cr
#
# Cells are GB/s of weights, by the width of a row in Muse Glimmer's products,
# each over 150 MB of weights or more so that none fits a cache. "ms a token"
# is the time all of that model's products would take at those rates. "Unlike"
# counts the outputs whose bits differ from the library's.
require "../src/tensomite"
{% if flag?(:cuda) %}
  require "../src/tensomite/cuda"
{% end %}

include Tensomite

module LaneBench
  ROUNDS = 15
  # Products timed together, so that the GPU has time to reach its speed.
  REPEATS = 8
  # Muse Glimmer's products, as {name, k, outputs timed, outputs a token}.
  SHAPES = [
    {"mlp in", 6656, 39_936, 52_i64 * 39_936},
    {"mlp down", 19_968, 13_312, 52_i64 * 6656},
    {"q, k, v, gate, head", 6656, 43_520, 52_i64 * 8704 + 202_048},
    {"attention out", 4096, 66_560, 52_i64 * 6656},
  ]

  # A kernel to time, its warps in a block of threads, and its weights' format.
  record Variant, name : String, kernel : String, warps : Int32 = 4, format : DType = DType::Q4_K

  VARIANTS = [
    Variant.new("the library's", "block_matmul_lanes_q4_k"),
    Variant.new("the library's, 2 warps a block", "block_matmul_lanes_q4_k", 2),
    Variant.new("16-byte loads of values", "q4_k_wide_values"),
    Variant.new("and of scales", "q4_k_wide_all"),
    Variant.new("the same, 2 warps", "q4_k_wide_all", 2),
    Variant.new("the same, 8 warps", "q4_k_wide_all", 8),
    Variant.new("the same, two loads ahead", "q4_k_wide_two"),
    Variant.new("two loads ahead, 8 warps", "q4_k_wide_two", 8),
    Variant.new("reading only", "q4_k_reading"),
    Variant.new("Q4_1, the library's", "block_matmul_lanes_f32", format: DType::Q4_1),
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

  {% if flag?(:cuda) %}
    SOURCE = {{ read_file("#{__DIR__}/../src/tensomite/cuda/prelude.cu") }} +
             {{ read_file("#{__DIR__}/../src/tensomite/cuda/kernels.cu") }} +
             {{ read_file("#{__DIR__}/q4_k_lanes_cuda.cu") }}

    # Returns a copy of *data* in *context*'s memory.
    def self.upload(context : CUDA::Context, data : Memory) : LibCUDA::DevicePtr
      context.alloc(data.size).tap { |pointer| context.upload(pointer, data) }
    end

    def self.upload(context : CUDA::Context, data : Slice) : LibCUDA::DevicePtr
      upload(context, Memory.new(data.to_unsafe.as(UInt8*), data.bytesize.to_i64))
    end

    # Times the variants on one shape and returns, for each, its GB/s and how
    # many outputs are unlike the first variant's. They take turns, so that a
    # GPU growing warm slows them alike.
    def self.measure(context : CUDA::Context, functions : Array(Void*), k : Int32, n : Int32) : Array({Float64, Int32})
      rng = Random.new(2)
      scales = Slice(Float32).new(k // 32) { rng.rand(0.001f32..0.02f32) }
      qs = Slice(Int8).new(k) { rng.rand(-127..127).to_i8 }
      sums = Slice(Float32).new(k // 32) { |i| qs[i * 32, 32].sum(0, &.to_i32).to_f32 * scales[i] }
      xs = {upload(context, scales), upload(context, sums), upload(context, qs)}
      output = context.alloc(n * 4)
      held = {DType::Q4_K, DType::Q4_1}.to_h { |format| {format, upload(context, weights(format, n, k))} }
      start, stop = context.event, context.event
      times = VARIANTS.map { [] of Float64 }
      results = VARIANTS.map { Slice(UInt32).new(n) }
      (ROUNDS + 1).times do |round|
        VARIANTS.each_with_index do |variant, i|
          args = {held[variant.format], *xs, output, 0_u64, variant.format.q4_k? ? 3_u32 : 2_u32,
                  variant.format.block_bytes.to_u32, 0_u32, n.to_u32, k.to_u32, n.to_u32}
          blocks = (n + variant.warps - 1) // variant.warps
          context.record(start)
          REPEATS.times do
            if variant.format.q4_k?
              context.launch(functions[i], blocks, 32 * variant.warps, *args)
            else
              context.launch(functions[i], blocks, 32 * variant.warps, *args, 1_u32)
            end
          end
          context.record(stop)
          seconds = context.elapsed(start, stop)
          # The first round warms up.
          round == 0 ? context.download(output, results[i].to_unsafe_bytes) : times[i] << seconds
        end
      end
      (xs.to_a + [output] + held.values).each { |pointer| context.free(pointer) }
      VARIANTS.map_with_index do |variant, i|
        bytes = variant.format.bytes_for(n.to_i64 * k) * REPEATS
        {bytes / times[i].sort[ROUNDS // 2] / 1e9, results[i].zip(results[0]).count { |a, b| a != b }}
      end
    end

    def self.run : Nil
      context = CUDA::Context.new(CUDA.gpus.first)
      kernels = context.load(CUDA.compile(SOURCE, CUDA.target_arch(context.gpu), "q4_k_lanes_cuda.cu"))
      functions = VARIANTS.map { |variant| kernels[variant.kernel] }
      measured = SHAPES.map { |(_, k, n, _)| measure(context, functions, k, n) }
      puts "#{context.gpu.name}; GB/s of weights"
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

{% if flag?(:cuda) %}
  LaneBench.run
{% else %}
  abort "build with -Dcuda"
{% end %}
