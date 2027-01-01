# Times cheaper ways to scale the whole-number sums of a prompt's products on
# CUDA's tensor cores, on two of Muse Glimmer's Q4_K weights, 512 rows:
#
#     crystal run --release -Dcuda bench/scaling_cuda.cr
#
# - "fused": the library's formula, in fused multiply-adds.
# - "a block", "half a block": one activation scale to 256 values, and sums kept
#   whole over 8 or 4 groups of 32 (scaling_cuda.cu).
#
# "Unlike" counts the outputs, of every 6,101st, whose bits differ from the same
# formula's on the host: none should, but for the last variant, which leaves the
# scales out. Needs a GPU of compute capability 8.0 or later.
require "../src/tensomite"
{% if flag?(:cuda) %}
  require "../src/tensomite/cuda"
{% end %}

include Tensomite

lib LibC
  fun fmaf(x : Float32, y : Float32, z : Float32) : Float32
end

module Scaling
  ROWS    =  512
  ROUNDS  =   15
  WARMUPS =    3
  SAMPLE  = 6101
  # The products, as {name, k, n}.
  SHAPES = [{"mlp in", 6656, 39_936}, {"mlp down", 19_968, 6656}]

  # How the host computes a variant: as the library does, or with sums whole
  # over *groups* groups, in fused multiply-adds or not.
  record Formula, groups : Int32, fused : Bool

  # A kernel to time, with the warps in a block of threads, 32 rows each.
  record Variant, name : String, kernel : String, warps : Int32, formula : Formula

  VARIANTS = [
    Variant.new("the library's", "library", 4, Formula.new(1, false)),
    Variant.new("the library's, fused", "fused", 4, Formula.new(1, true)),
    Variant.new("a block", "whole_128_8", 4, Formula.new(8, false)),
    Variant.new("a block, fused", "whole_128_8_fused", 4, Formula.new(8, true)),
    Variant.new("a block, 64 rows", "whole_64_8", 2, Formula.new(8, false)),
    Variant.new("half a block", "whole_128_4", 4, Formula.new(4, false)),
    Variant.new("half a block, fused", "whole_128_4_fused", 4, Formula.new(4, true)),
    Variant.new("half a block, sums not scaled", "whole_128_4_unscaled", 4, Formula.new(4, false)),
  ]

  # A product's operands: Q4_K weights, and activations with their scales and
  # sums for each 32 values, and a scale for each 256.
  class Operands
    getter weights : Bytes, qs : Slice(Int8)
    getter scales : Slice(Float32), sums : Slice(Float32), wide_scales : Slice(Float32), whole_sums : Slice(Int16)

    def initialize(@k : Int32, n : Int32)
      rng = Random.new(1)
      drawn = Bytes.new(8191) { rng.rand(UInt8) }
      # Bytes 1 and 3 of a block end its scales: 0x14 makes each about 0.001.
      @weights = Bytes.new(n * (k // 256) * 144) { |i| {1, 3}.includes?(i % 144) ? 0x14_u8 : drawn.unsafe_fetch(i % 8191) }
      values = Array(Int8).new(8191) { rng.rand(-127..127).to_i8 }
      @qs = Slice(Int8).new(ROWS * k) { |i| values.unsafe_fetch(i % 8191) }
      @whole_sums = Slice(Int16).new(ROWS * k // 32) { |i| @qs[i * 32, 32].sum(0, &.to_i32).to_i16 }
      @scales = Slice(Float32).new(ROWS * k // 32) { rng.rand(0.001f32..0.02f32) }
      @sums = Slice(Float32).new(ROWS * k // 32) { |i| @whole_sums[i].to_f32 * @scales[i] }
      @wide_scales = Slice(Float32).new(ROWS * k // 256) { rng.rand(0.001f32..0.02f32) }
    end

    # Returns the output at *row* and *col* by *formula*.
    def output(row : Int32, col : Int32, formula : Formula) : Float32
      total = 0f32
      (@k // 32).times.each_slice(formula.groups) do |groups|
        block = @weights[(col * (@k // 256) + groups.first // 8) * 144, 144]
        d, dm = half(block, 0), half(block, 2)
        whole = low = 0
        groups.each do |group|
          s, t = codes(block, group % 8)
          dot = dot(block, row, group)
          if formula.groups == 1
            at = row * (@k // 32) + group
            total = add(total, (d * s.to_f32) * @scales[at], dot.to_f32, -(dm * t.to_f32), @sums[at], formula.fused)
          else
            whole += s * dot
            low += t * @whole_sums[row * (@k // 32) + group]
          end
        end
        next if formula.groups == 1
        x = @wide_scales[row * (@k // 256) + groups.first // 8]
        total = if formula.fused
                  LibC.fmaf(x, LibC.fmaf(d, whole.to_f32, -(dm * low.to_f32)), total)
                else
                  total + x * (d * whole.to_f32 - dm * low.to_f32)
                end
      end
      total
    end

    private def add(total : Float32, scale : Float32, sum : Float32, minimum : Float32, x_sum : Float32, fused : Bool) : Float32
      fused ? LibC.fmaf(scale, sum, LibC.fmaf(minimum, x_sum, total)) : total + (scale * sum + minimum * x_sum)
    end

    private def half(block : Bytes, at : Int32) : Float32
      F16.from_bits(IO::ByteFormat::LittleEndian.decode(UInt16, block[at, 2])).to_f32
    end

    private def codes(block : Bytes, group : Int32) : {Int32, Int32}
      at = group % 4
      s, t, rest = block[4 + at].to_i, block[8 + at].to_i, block[12 + at].to_i
      return {s & 0x3f, t & 0x3f} if group < 4
      {(rest & 0x0f) | (s >> 6) << 4, rest >> 4 | (t >> 6) << 4}
    end

    private def dot(block : Bytes, row : Int32, group : Int32) : Int32
      values, shift = block.to_unsafe + 16 + group % 8 // 2 * 32, group % 2 * 4
      activations = @qs.to_unsafe + row * @k + group * 32
      total = 0
      32.times { |i| total &+= ((values[i] >> shift) & 0x0f).to_i32 &* activations[i].to_i32 }
      total
    end
  end

  {% if flag?(:cuda) %}
    UNITS = "#define UNITS_KIND 3\n" +
            {{ read_file("#{__DIR__}/../src/tensomite/cuda/prelude.cu") }} +
            {{ read_file("#{__DIR__}/../src/tensomite/cuda/blocks.cu") }} +
            {{ read_file("#{__DIR__}/../src/tensomite/cuda/matrix_units.cu") }}
    WHOLE = UNITS + {{ read_file("#{__DIR__}/scaling_cuda.cu") }}

    # The library's kernel, with its contributions added in fused multiply-adds.
    FUSED = {
      "block_matmul_units_q4_k"                                         => "fused",
      "total[tile][j][i] += part;"                                      => "",
      "else part = (d * x) * float(c[i]) + low * mx[half][tile][i / 2]" => "else total[tile][j][i] = fmaf(d * x, float(c[i]), fmaf(low, mx[half][tile][i / 2], total[tile][j][i]))",
    }.reduce(UNITS) do |source, (from, to)|
      raise "matrix_units.cu has no #{from}" unless source.includes?(from)
      source.gsub(from, to)
    end

    # Returns a copy of *data* in *context*'s memory.
    def self.upload(context : CUDA::Context, data : Slice) : LibCUDA::DevicePtr
      bytes = data.to_unsafe_bytes
      context.alloc(bytes.size).tap { |pointer| context.upload(pointer, bytes) }
    end

    # Returns how many of *got*, every `SAMPLE`th, differ from *formula*'s.
    def self.unlike(operands : Operands, got : Slice(Float32), n : Int32, formula : Formula) : Int32
      (0...got.size).step(SAMPLE).count { |i| got[i].unsafe_as(UInt32) != operands.output(i // n, i % n, formula).unsafe_as(UInt32) }
    end

    # Prints the table's rows for a product of *n* and *k*. The variants take
    # turns, so that a GPU growing warm slows them alike.
    def self.measure(context : CUDA::Context, functions : Array(Void*), k : Int32, n : Int32) : Nil
      operands = Operands.new(k, n)
      w, qs = upload(context, operands.weights), upload(context, operands.qs)
      narrow = {upload(context, operands.scales), upload(context, operands.sums)}
      wide = {upload(context, operands.wide_scales), upload(context, operands.whole_sums)}
      output = context.alloc(ROWS * n * 4)
      launches = VARIANTS.map_with_index do |variant, i|
        scales, sums = variant.formula.groups == 1 ? narrow : wide
        grid = {(ROWS + variant.warps * 32 - 1) // (variant.warps * 32), (n + 63) // 64, 1}
        -> { context.launch(functions[i], grid, {variant.warps * 32, 1}, w, scales, sums, qs, output, 0_u64, 3_u32, 144_u32, 0_u32, n.to_u32, k.to_u32, (ROWS * n).to_u32) }
      end
      got = Slice(Float32).new(ROWS * n)
      unlike = VARIANTS.map_with_index do |variant, i|
        launches[i].call
        context.download(output, got.to_unsafe_bytes)
        unlike(operands, got, n, variant.formula)
      end
      start, stop = context.event, context.event
      times = VARIANTS.map { [] of Float64 }
      (WARMUPS + ROUNDS).times do |round|
        launches.each_with_index do |launch, i|
          context.record(start)
          launch.call
          context.record(stop)
          seconds = context.elapsed(start, stop)
          times[i] << seconds if round >= WARMUPS
        end
      end
      VARIANTS.each_with_index do |variant, i|
        seconds = times[i].sort[ROUNDS // 2]
        puts "#{variant.name}|%.2f|%.1f|#{unlike[i]}" % {seconds * 1e3, ROWS.to_f * k * n / seconds / 1e12}
      end
      {w, qs, *narrow, *wide, output}.each { |pointer| context.free(pointer) }
    end

    def self.run : Nil
      context = CUDA::Context.new(CUDA.gpus.first)
      arch = CUDA.target_arch(context.gpu)
      library = context.load(CUDA.compile(UNITS, arch, "matrix_units.cu"))["block_matmul_units_q4_k"]
      fused = context.load(CUDA.compile(FUSED, arch, "fused.cu"))["fused"]
      whole = context.load(CUDA.compile(WHOLE, arch, "scaling_cuda.cu"))
      functions = [library, fused] + VARIANTS.skip(2).map { |variant| whole[variant.kernel] }
      SHAPES.each do |(name, k, n)|
        puts "#{context.gpu.name}: #{name}, [#{ROWS},#{k}]·[#{n},#{k}]ᵀ Q4_K, the median of #{ROUNDS}"
        puts
        puts "sums kept whole over|ms|T multiply-adds/s|unlike"
        puts "--------------------|--|-----------------|------"
        measure(context, functions, k, n)
        puts
      end
    end
  {% end %}
end

{% if flag?(:cuda) %}
  Scaling.run
{% else %}
  abort "build with -Dcuda"
{% end %}
