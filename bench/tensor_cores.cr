# Times products of a prompt's 512 rows by Q4_K weights on CUDA's tensor cores
# (tensor_cores.cu), beside the library's kernel, on two of Muse Glimmer's
# weights:
#
#     crystal run --release -Dcuda bench/tensor_cores.cr
#
# "Unlike" counts the outputs whose bits differ from the library's: none should,
# but for the last two variants, which leave out part of the work to show what it
# costs. Needs a GPU of compute capability 8.0 or later.
require "../src/tensomite"
{% if flag?(:cuda) %}
  require "../src/tensomite/cuda"
{% end %}

include Tensomite

module TensorCores
  ROWS    = 512
  ROUNDS  =   7
  WARMUPS =   2
  # The products, as {name, k, n}.
  SHAPES = [{"mlp in", 6656, 39_936}, {"mlp down", 19_968, 6656}]

  # A kernel to time, with the rows and columns of a block of threads' outputs.
  # With *rows_first*, blocks of threads are numbered along the rows first.
  record Variant, name : String, kernel : String, rows : Int32, cols : Int32, rows_first : Bool = true

  VARIANTS = [
    Variant.new("the library's, 64 x 64", "block_matmul_tiled_f32", 64, 64, false),
    Variant.new("64 rows x 64, columns first", "tiles_64_64_columns", 64, 64, false),
    Variant.new("64 x 64", "tiles_64_64", 64, 64),
    Variant.new("64 x 64, 8 groups a stage", "tiles_64_64_long", 64, 64),
    Variant.new("64 x 128", "tiles_64_128", 64, 128),
    Variant.new("128 x 64", "tiles_128_64", 128, 64),
    Variant.new("128 x 128", "tiles_128_128", 128, 128),
    Variant.new("128 x 128, 2 groups a stage", "tiles_128_128_short", 128, 128),
    Variant.new("128 x 128, sums not scaled", "tiles_128_128_unscaled", 128, 128),
    Variant.new("128 x 128, staged once", "tiles_128_128_unstaged", 128, 128),
  ]

  # Returns Q4_K blocks for *n* rows of *k* values: 8,191 random bytes repeated,
  # with every scale and minimum about 0.001.
  def self.weights(n : Int32, k : Int32) : Memory
    rng = Random.new(1)
    drawn = Bytes.new(8191) { rng.rand(UInt8) }
    size = DType::Q4_K.block_bytes
    Memory.allocate(DType::Q4_K.bytes_for(n.to_i64 * k)).tap do |bytes|
      bytes.size.times { |i| bytes.pointer[i] = {1, 3}.includes?(i % size) ? 0x14_u8 : drawn.unsafe_fetch(i % 8191) }
    end
  end

  {% if flag?(:cuda) %}
    SOURCE = {{ read_file("#{__DIR__}/../src/tensomite/cuda/prelude.cu") }} +
             {{ read_file("#{__DIR__}/../src/tensomite/cuda/kernels.cu") }} +
             {{ read_file("#{__DIR__}/tensor_cores.cu") }}

    # Returns a copy of *data* in *context*'s memory.
    def self.upload(context : CUDA::Context, data : Memory) : LibCUDA::DevicePtr
      context.alloc(data.size).tap { |pointer| context.upload(pointer, data) }
    end

    def self.upload(context : CUDA::Context, data : Slice) : LibCUDA::DevicePtr
      upload(context, Memory.new(data.to_unsafe.as(UInt8*), data.bytesize.to_i64))
    end

    # Queues *variant* for a product of `ROWS` rows and *n* columns.
    def self.launch(context : CUDA::Context, function : Void*, variant : Variant, n : Int32, args : Tuple) : Nil
      down, across = (ROWS + variant.rows - 1) // variant.rows, (n + variant.cols - 1) // variant.cols
      grid = variant.rows_first ? {down, across, 1} : {across, down, 1}
      threads = variant.kernel.starts_with?("tiles") ? {variant.rows * 2, 1} : {16, 16}
      context.launch(function, grid, threads, *args)
    end

    # Prints the table's rows for a product of *n* and *k*. The variants take
    # turns, so that a GPU growing warm slows them alike.
    def self.measure(context : CUDA::Context, functions : Array(Void*), k : Int32, n : Int32) : Nil
      rng = Random.new(2)
      blocks = ROWS * (k // 32)
      scales = Slice(Float32).new(blocks) { rng.rand(0.001f32..0.02f32) }
      qs = Slice(Int8).new(ROWS * k) { rng.rand(-127..127).to_i8 }
      sums = Slice(Float32).new(blocks) { |i| qs[i * 32, 32].sum(0, &.to_i32).to_f32 * scales[i] }
      sources = {upload(context, weights(n, k)), upload(context, scales), upload(context, sums), upload(context, qs)}
      output = context.alloc(ROWS * n * 4)
      args = {*sources, output, 0_u64, 3_u32, DType::Q4_K.block_bytes.to_u32, 0_u32, n.to_u32, k.to_u32, (ROWS * n).to_u32}
      expected, got = Slice(UInt32).new(ROWS * n), Slice(UInt32).new(ROWS * n)
      start, stop = context.event, context.event
      unlike = VARIANTS.map_with_index do |variant, i|
        context.upload(output, Bytes.new(ROWS * n * 4))
        launch(context, functions[i], variant, n, args)
        context.download(output, (i == 0 ? expected : got).to_unsafe_bytes)
        i == 0 ? 0 : (ROWS * n).times.count { |at| got.unsafe_fetch(at) != expected.unsafe_fetch(at) }
      end
      times = VARIANTS.map { [] of Float64 }
      (WARMUPS + ROUNDS).times do |round|
        VARIANTS.each_with_index do |variant, i|
          context.record(start)
          launch(context, functions[i], variant, n, args)
          context.record(stop)
          seconds = context.elapsed(start, stop)
          times[i] << seconds if round >= WARMUPS
        end
      end
      VARIANTS.each_with_index do |variant, i|
        seconds = times[i].sort[ROUNDS // 2]
        puts "#{variant.name}|%.2f|%.1f|#{unlike[i]}" % {seconds * 1e3, ROWS.to_f * k * n / seconds / 1e12}
      end
      (sources.to_a << output).each { |pointer| context.free(pointer) }
    end

    def self.run : Nil
      context = CUDA::Context.new(CUDA.gpus.first)
      kernels = context.load(CUDA.compile(SOURCE, CUDA.target_arch(context.gpu), "tensor_cores.cu"))
      functions = VARIANTS.map { |variant| kernels[variant.kernel] }
      SHAPES.each do |(name, k, n)|
        puts "#{context.gpu.name}: #{name}, [#{ROWS},#{k}]·[#{n},#{k}]ᵀ Q4_K"
        puts
        puts "outputs a block of threads|ms|T multiply-adds/s|unlike"
        puts "-------------------------|--|-----------------|------"
        measure(context, functions, k, n)
        puts
      end
    end
  {% end %}
end

{% if flag?(:cuda) %}
  TensorCores.run
{% else %}
  abort "build with -Dcuda"
{% end %}
