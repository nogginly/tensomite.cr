module Tensomite
  # A source of a band op read as matrices `[..., count, width]`: element
  # `[batch, index, col]` is at `start(batch, index) + col * col_stride`.
  private struct BandMatrices
    getter xs : Slice(Float32)
    getter col_stride : Int32
    @starts : Array(Int32)
    @row_stride : Int32

    def initialize(tensor : Tensor, @xs : Slice(Float32))
      view = tensor.view
      count, width = tensor.shape[-2], tensor.shape[-1]
      @starts = Array.new(tensor.shape[0...-2].product(1)) { |batch| view.offset_of(batch * count * width) }
      @row_stride, @col_stride = view.strides[-2], view.strides[-1]
    end

    def start(batch : Int32, index : Int32) : Int32
      @starts[batch] + index * @row_stride
    end

    def at(batch : Int32, index : Int32, col : Int32) : Float32
      @xs[start(batch, index) + col * @col_stride]
    end
  end

  # Computes a band op (`Op::BandStats` and the others) on the host, for each
  # query row over the keys of its band only, in the orders the host
  # composite adds in, so with its bits: keys outside the band add only zeros
  # there.
  #
  # 1. Scores each key of the row's band: `q · k` from 0 in column order,
  #    times the scale, plus 0, as the matmul and the masked softmax round.
  # 2. Takes the stats, `[max, Σ exp(x - max)]` in key order (`BandStats`),
  #    or reads them, and turns the scores into weights `exp(x - max) / total`.
  # 3. Adds what the op needs in key order, or, for the key and value
  #    gradients, adds each row's share into every key it sees, row by row.
  #
  # `Op::FlashAttention` instead sweeps the scores once in key order with a
  # running maximum, rescaling its sum and output whenever the maximum rises.
  #
  # Sources missing for an op stand in as q, which it does not read.
  private struct BandKernel
    @op : Op
    @scale : Float32
    @band : AttentionBand
    @q : BandMatrices
    @k : BandMatrices
    @v : BandMatrices
    @stats : BandMatrices
    @g : BandMatrices
    @rows_view : View
    @rows : Slice(Float32)
    @scores : Slice(Float32)
    @dw : Slice(Float32)
    @count : Int32
    @width : Int32
    @positions : Int32
    @out_width : Int32
    @batches : Int32

    def initialize(node : Node, sources : Array(Slice(Float32)), @dst : Slice(Float32))
      @op = node.op || raise Error.new("band attention needs an op")
      @scale = node.scale || raise Error.new("band attention needs a scale")
      @band = node.band || raise Error.new("band attention needs a band")
      srcs = node.srcs
      matrices = srcs.map_with_index { |src, index| src.ndim >= 2 ? BandMatrices.new(src, sources[index]) : nil }
      @q = matrices[0] || raise Error.new("band attention needs queries")
      @k, @v, @stats, @g = (1..4).map { |index| matrices[index]? || @q }
      @rows_view, @rows = srcs[5]? ? {srcs[5].view, sources[5]} : {srcs[0].view, sources[0]}
      @count, @width, @positions = srcs[0].shape[-2], srcs[0].shape[-1], srcs[1].shape[-2]
      @out_width = srcs[2]?.try(&.shape[-1]) || 0
      @scores = Slice(Float32).new(@positions)
      @dw = Slice(Float32).new(@op.band_stats? || @op.band_attention? || @op.flash_attention? ? 0 : @positions)
      @batches = srcs[0].shape[0...-2].product(1)
    end

    def run : Nil
      @dst.fill(0f32) if @op.band_key_value_grad?
      @batches.times do |batch|
        @count.times do |row|
          first, last = @band.keys(row, @positions)
          score(batch, row, first, last)
          case @op
          when .band_stats?      then stats(batch * @count + row, first, last)
          when .flash_attention? then flash(batch, batch * @count + row, first, last)
          else                        apply(batch, row, first, last)
          end
        end
      end
    end

    private def score(batch : Int32, row : Int32, first : Int32, last : Int32) : Nil
      pq = @q.start(batch, row)
      (first..last).each do |key|
        pk = @k.start(batch, key)
        dot = 0f32
        @width.times { |col| dot += @q.xs[pq + col * @q.col_stride] * @k.xs[pk + col * @k.col_stride] }
        x = dot * @scale
        @scores[key] = x + 0f32
      end
    end

    private def stats(item : Int32, first : Int32, last : Int32) : Nil
      top = @scores[first]
      (first + 1..last).each { |key| top = @scores[key] > top ? @scores[key] : top }
      total = 0f32
      (first..last).each { |key| total += Maths.exp(@scores[key] - top) }
      @dst[2 * item], @dst[2 * item + 1] = top, total
    end

    # Writes the row's output, then its maximum score and the sum of its
    # exponentials less it.
    private def flash(batch : Int32, item : Int32, first : Int32, last : Int32) : Nil
      out = @dst.to_unsafe + item * (@out_width + 2)
      @out_width.times { |col| out[col] = 0f32 }
      top, total = @scores[first], 0f32
      (first..last).each do |key|
        x = @scores[key]
        if x > top
          factor = Maths.exp(top - x)
          total *= factor
          @out_width.times { |col| out[col] *= factor }
          top = x
        end
        weight, pv = Maths.exp(x - top), @v.start(batch, key)
        total += weight
        @out_width.times { |col| out[col] += weight * @v.xs[pv + col * @v.col_stride] }
      end
      @out_width.times { |col| out[col] /= total }
      out[@out_width], out[@out_width + 1] = top, total
    end

    private def apply(batch : Int32, row : Int32, first : Int32, last : Int32) : Nil
      top, total = @stats.at(batch, row, 0), @stats.at(batch, row, 1)
      (first..last).each { |key| @scores[key] = Maths.exp(@scores[key] - top) / total }
      item = batch * @count + row
      case @op
      when .band_attention?      then output(batch, item, first, last)
      when .band_row_grad?       then @dst[item] = row_total(batch, row, first, last)
      when .band_query_grad?     then query_grad(batch, row, item, first, last)
      when .band_key_value_grad? then key_value_grad(batch, row, item, first, last)
      end
    end

    private def output(batch : Int32, item : Int32, first : Int32, last : Int32) : Nil
      out = @dst.to_unsafe + item * @out_width
      @out_width.times { |col| out[col] = 0f32 }
      (first..last).each do |key|
        weight, pv = @scores[key], @v.start(batch, key)
        @out_width.times { |col| out[col] += weight * @v.xs[pv + col * @v.col_stride] }
      end
    end

    # Writes the weights' gradients `g · v` into `@dw` and returns their sum
    # times the weights, `Σ (g · v) · w`, in key order.
    private def row_total(batch : Int32, row : Int32, first : Int32, last : Int32) : Float32
      pg = @g.start(batch, row)
      (first..last).each do |key|
        pv = @v.start(batch, key)
        acc = 0f32
        @out_width.times { |col| acc += @g.xs[pg + col * @g.col_stride] * @v.xs[pv + col * @v.col_stride] }
        @dw[key] = acc
      end
      total = 0f32
      (first..last).each { |key| total += @dw[key] * @scores[key] }
      total
    end

    # Writes the scores' gradients, `w · (g · v - Σ) · scale`, into `@dw`.
    private def score_grads(batch : Int32, row : Int32, item : Int32, first : Int32, last : Int32) : Nil
      row_total(batch, row, first, last)
      total = @rows[@rows_view.offset_of(item)]
      (first..last).each { |key| @dw[key] = @scores[key] * (@dw[key] - total) * @scale }
    end

    private def query_grad(batch : Int32, row : Int32, item : Int32, first : Int32, last : Int32) : Nil
      score_grads(batch, row, item, first, last)
      out = @dst.to_unsafe + item * @width
      @width.times { |col| out[col] = 0f32 }
      (first..last).each do |key|
        grad, pk = @dw[key], @k.start(batch, key)
        @width.times { |col| out[col] += grad * @k.xs[pk + col * @k.col_stride] }
      end
    end

    # Adds the row's shares into each key it sees: `ds · q` into the key's
    # gradient, then `w · g` into its value's, beside it.
    private def key_value_grad(batch : Int32, row : Int32, item : Int32, first : Int32, last : Int32) : Nil
      score_grads(batch, row, item, first, last)
      pq, pg = @q.start(batch, row), @g.start(batch, row)
      stride = @width + @out_width
      (first..last).each do |key|
        at = (batch * @positions + key) * stride
        @width.times { |col| @dst[at + col] += @dw[key] * @q.xs[pq + col * @q.col_stride] }
        at += @width
        @out_width.times { |col| @dst[at + col] += @scores[key] * @g.xs[pg + col * @g.col_stride] }
      end
    end
  end
end
