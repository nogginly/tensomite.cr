# Times the pass that quantises a product's activations on CUDA, beside other
# ways to do it (quantize_rows_cuda.cu) and the product itself on the tensor
# cores, for Muse Glimmer's products of 512 rows in Q4_K:
#
#     crystal run --release -Dcuda bench/quantize_rows_cuda.cr
#
# "Unlike" counts the values, scales and sums whose bits differ from the
# library's: none should, but for the pass that only reads. Needs a GPU of
# compute capability 8.0 or later.
require "../src/tensomite"
{% if flag?(:cuda) %}
  require "../src/tensomite/cuda"
{% end %}

include Tensomite

module QuantizeRows
  ROWS    = 512
  ROUNDS  =  15
  WARMUPS =   3
  THREADS = 256
  # The products, as {k, n}.
  SHAPES = [{6656, 39_936}, {19_968, 6656}, {6656, 8704}, {4096, 6656}]

  # The passes, as {name, kernel, threads for each 32 values}.
  PASSES = [
    {"the library's", "quantize_rows_q8_f32", 1},
    {"16-byte reads", "quantize_wide_reads", 1},
    {"16-byte reads and writes", "quantize_wide", 1},
    {"8 threads to 32 values", "quantize_shared", 8},
    {"only the reads", "quantize_reads_only", 1},
  ]

  {% if flag?(:cuda) %}
    SHARED = {{ read_file("#{__DIR__}/../src/tensomite/cuda/prelude.cu") }} +
             {{ read_file("#{__DIR__}/../src/tensomite/cuda/blocks.cu") }}
    SOURCE = SHARED + {{ read_file("#{__DIR__}/../src/tensomite/cuda/kernels.cu") }} +
             {{ read_file("#{__DIR__}/quantize_rows_cuda.cu") }}
    UNITS = "#define UNITS_KIND 3\n" + SHARED + {{ read_file("#{__DIR__}/../src/tensomite/cuda/matrix_units.cu") }}

    # Returns the median GPU milliseconds of each of *launches*, which take
    # turns, so that a GPU growing warm slows them alike.
    def self.medians(context : CUDA::Context, launches : Array(Proc(Nil))) : Array(Float64)
      start, stop = context.event, context.event
      times = launches.map { [] of Float64 }
      (WARMUPS + ROUNDS).times do |round|
        launches.each_with_index do |launch, i|
          context.record(start)
          launch.call
          context.record(stop)
          seconds = context.elapsed(start, stop)
          times[i] << seconds * 1e3 if round >= WARMUPS
        end
      end
      times.map(&.sort[ROUNDS // 2])
    end

    # Returns the kernels' description of *rows* dense rows of *k*.
    def self.dense(rows : Int32, k : Int32) : StaticArray(Int32, 19)
      args = StaticArray(Int32, 19).new(0)
      args[0], args[2], args[3], args[10], args[11], args[18] = 2, rows, k, k, 1, 1
      args
    end

    # Returns Q4_K weights for *n* rows of *k*: 8,191 random bytes repeated, with
    # every scale and minimum about 0.001.
    def self.weights(n : Int32, k : Int32) : Bytes
      rng = Random.new(1)
      drawn = Bytes.new(8191) { rng.rand(UInt8) }
      Bytes.new(n * (k // 256) * 144) { |i| {1, 3}.includes?(i % 144) ? 0x14_u8 : drawn.unsafe_fetch(i % 8191) }
    end

    # Prints the table's rows for the product of `ROWS` rows of *k* and *n*.
    def self.measure(context : CUDA::Context, passes : Array(Void*), product : Void*, k : Int32, n : Int32) : Nil
      rng = Random.new(2)
      drawn = Array(Float32).new(8191) { rng.rand(-1f32...1f32) }
      values = Slice(Float32).new(ROWS * k) { |i| drawn.unsafe_fetch(i % 8191) }
      blocks = ROWS * k // 32
      scratch = Bytes.new(blocks * 40)
      x, w = context.alloc(values.bytesize), context.alloc(n * (k // 256) * 144)
      context.upload(x, values.to_unsafe_bytes)
      context.upload(w, weights(n, k))
      scales, output = context.alloc(scratch.size), context.alloc(ROWS * n * 4)
      sums, qs = scales + blocks * 4, scales + blocks * 8
      launches = PASSES.map_with_index do |(_, _, threads), i|
        -> { context.launch(passes[i], (blocks * threads + THREADS - 1) // THREADS, THREADS, x, scales, sums, qs, dense(ROWS, k), blocks.to_u32) }
      end
      expected = Bytes.empty
      unlike = launches.map do |launch|
        context.upload(scales, Bytes.new(scratch.size))
        launch.call
        got = Bytes.new(scratch.size)
        context.download(scales, got)
        expected = got if expected.empty?
        got.size.times.count { |i| got.unsafe_fetch(i) != expected.unsafe_fetch(i) }
      end
      launches.first.call
      launches << -> do
        context.launch(product, {(ROWS + 127) // 128, (n + 63) // 64, 1}, {128, 1}, w, scales, sums, qs, output, 0_u64,
          3_u32, 144_u32, 0_u32, n.to_u32, k.to_u32, (ROWS * n).to_u32)
      end
      times = medians(context, launches)
      name = "[#{ROWS},#{k}]·[#{n},#{k}]ᵀ"
      PASSES.each_with_index { |(pass, _, _), i| puts "#{name}|#{pass}|%.3f|#{unlike[i]}" % times[i] }
      puts "#{name}|the product|%.3f|" % times.last
      {x, w, scales, output}.each { |pointer| context.free(pointer) }
    end

    def self.run : Nil
      context = CUDA::Context.new(CUDA.gpus.first)
      arch = CUDA.target_arch(context.gpu)
      kernels = context.load(CUDA.compile(SOURCE, arch, "quantize_rows_cuda.cu"))
      units = context.load(CUDA.compile(UNITS, arch, "matrix_units.cu"))
      puts "#{context.gpu.name}, GPU ms, the median of #{ROUNDS}"
      puts
      puts "product|step|ms|unlike"
      puts "-------|----|--|------"
      SHAPES.each { |(k, n)| measure(context, PASSES.map { |pass| kernels[pass[1]] }, units["block_matmul_units_q4_k"], k, n) }
    end
  {% end %}
end

{% if flag?(:cuda) %}
  QuantizeRows.run
{% else %}
  abort "build with -Dcuda"
{% end %}
