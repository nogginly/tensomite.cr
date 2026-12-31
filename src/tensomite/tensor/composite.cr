module Tensomite
  # How `Tensor#cross_entropy` combines its rows' losses: their mean, their
  # sum, or none, one loss per row.
  enum Reduction
    Mean
    Sum
    None
  end

  struct Tensor
    # Returns the softmax along *axis*: `exp(x - max) / sum(exp(x - max))`.
    # Subtracting the maximum keeps `exp` from overflowing without changing the result.
    #
    # With *scale* or *mask*, `x` is this tensor times *scale*, plus *mask*
    # broadcast to its shape, as attention scores are:
    #
    # ```
    # scores.softmax(scale: 1 / Math.sqrt(head_width), mask: Tensor.causal_mask(n, n))
    # ```
    #
    # Along the last axis it is one fused op (`Op::Softmax`), with the scale and
    # mask applied as it reads each element, and its gradient is another
    # (`Op::SoftmaxGrad`); both compute what the composite computes, operation
    # for operation, so they give its bits.
    def softmax(axis : Int32 = -1, *, scale : Number? = nil, mask : Tensor? = nil) : Tensor
      if fusable_row?(axis)
        if mask.nil? || View.broadcast_shape(shape, mask.shape) == shape
          check_compatible("softmax", {mask}) if mask
          srcs = mask ? [self, mask.expand(shape)] : [self]
          return Tensor.lazy(Node.new(Op::Softmax, srcs, shape, dtype, device, scale: scale.try(&.to_f32)))
        end
      end
      x = scale ? self * scale : self
      x = x + mask if mask
      return x.softmax(axis) if scale || mask
      e = (x - x.max(axis, keepdims: true)).exp
      e / e.sum(axis, keepdims: true)
    end

    # Returns the log of the softmax along *axis*: `x - max - log(sum(exp(x - max)))`.
    # Fused along the last axis, as `#softmax` is.
    def log_softmax(axis : Int32 = -1) : Tensor
      return row_op(Op::LogSoftmax) if fusable_row?(axis)
      shifted = self - max(axis, keepdims: true)
      shifted - shifted.exp.sum(axis, keepdims: true).log
    end

    # Returns the cross-entropy of these `[n, classes]` logits against *targets*,
    # one class index per row: each row's loss is `-log_softmax[row, target]`.
    #
    # *reduction* gives their mean (the default), their sum, or, with `:none`,
    # each row's loss as an `[n]` tensor, so that the caller can weight them:
    # `(logits.cross_entropy(targets, reduction: :none) * weights).sum / n`.
    # Rows whose target is *ignore_index* add nothing: they are left out of the
    # sum and the mean's count, and their loss is 0 with `:none`. With every
    # row ignored, the mean is NaN.
    #
    # With `F32` logits, each row's loss is one fused op (`Op::CrossEntropy`),
    # and its gradient another, which give the bits of the composite
    # `-log_softmax.pick(targets)` without storing the log-softmax or the
    # `[n, classes]` gradient `pick` passes back; other dtypes run the composite.
    # The targets are never read on the host and nothing waits for the device. A target outside
    # the classes that is not *ignore_index* raises `ExecutionError` when the
    # loss is realised.
    #
    # ```
    # logits.cross_entropy(targets)                   # the mean, a scalar
    # logits.cross_entropy(targets, reduction: :none) # [n]
    # logits.cross_entropy(targets, ignore_index: -1) # the mean over rows not -1
    # ```
    def cross_entropy(targets : Tensor, reduction : Reduction = :mean, ignore_index : Int32? = nil) : Tensor
      raise ShapeError.new("cross_entropy needs [n, classes] logits, not #{shape}") unless ndim == 2
      rows = shape[0]
      raise ShapeError.new("#{targets.size} targets for #{rows} rows") unless targets.size == rows
      raise DTypeError.new("targets must be I32, not #{targets.dtype}") unless targets.dtype.i32?
      ids = targets.reshape([rows])
      losses = if dtype.f32? && shape[1] > 0
                 Tensor.lazy(Node.new(Op::CrossEntropy, [self, ids], [rows], dtype, device, ignore: ignore_index))
               else
                 -log_softmax.pick(ids, ignore_index)
               end
      return losses if reduction.none?
      return losses.sum if reduction.sum?
      return losses.mean unless ignore_index
      kept = scalar(1).expand(shape).pick(ids, ignore_index).sum
      losses.sum / kept
    end

    # Returns layer normalisation over the last axis: each row is shifted to mean 0,
    # scaled to variance 1, then multiplied by *weight* and offset by *bias*, both of
    # shape `[last]`.
    #
    # With `F32` data and *weight* and *bias* of shape `[last]`, it is one fused op
    # (`Op::LayerNorm`), which computes what the composite computes, operation for
    # operation, on host devices.
    def layernorm(weight : Tensor, bias : Tensor, eps : Number = 1e-5) : Tensor
      if fusable_row?(-1) && weight.shape == [shape[-1]] && bias.shape == [shape[-1]]
        check_compatible("layernorm", {weight, bias})
        srcs = [self, weight.expand(shape), bias.expand(shape)]
        return Tensor.lazy(Node.new(Op::LayerNorm, srcs, shape, dtype, device, epsilon: eps.to_f32))
      end
      centred = self - mean(-1, keepdims: true)
      variance = (centred * centred).mean(-1, keepdims: true)
      centred / (variance + eps).sqrt * weight + bias
    end

    # Returns GELU with the tanh approximation used by GPT-2:
    # `0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))`.
    #
    # One fused kernel (`Tensomite::Kernels::GELU`), which computes exactly what
    # the composite `x * 0.5 * (((x + x * x * x * 0.044715) * √(2/π)).tanh + 1)`
    # computes, operation for operation.
    def gelu : Tensor
      Kernels::GELU.call(self)
    end

    # Returns SiLU, `x · sigmoid(x)`, computed as `x / (e^-x + 1)` in one fused
    # kernel (`Tensomite::Kernels::SILU`).
    def silu : Tensor
      Kernels::SILU.call(self)
    end

    # Returns ReLU, `max(0, x)`, as one `Op::Maximum` against a cached zero.
    # Its gradient at exactly 0 is 0, as PyTorch's is: the tie goes to the zero.
    def relu : Tensor
      scalar(0).maximum(self)
    end

    # Returns `x · x` in one fused kernel (`Tensomite::Kernels::SQUARE`), with
    # the bits of `self * self`.
    def square : Tensor
      Kernels::SQUARE.call(self)
    end

    # Returns the logistic sigmoid, `1 / (e^-x + 1)`, in one fused kernel
    # (`Tensomite::Kernels::SIGMOID`), with the bits of its composite.
    def sigmoid : Tensor
      Kernels::SIGMOID.call(self)
    end

    # Returns `1 / √x` in one fused kernel (`Tensomite::Kernels::RSQRT`), with
    # the bits of `1 / x.sqrt`.
    def rsqrt : Tensor
      Kernels::RSQRT.call(self)
    end

    # Returns `silu(self) · up`, the gate of a SwiGLU MLP, in one fused kernel
    # (`Tensomite::Kernels::SWIGLU`); *up* has this tensor's shape.
    def swiglu(up : Tensor) : Tensor
      Kernels::SWIGLU.call(self, up)
    end

    # Returns root-mean-square normalisation of the last axis, scaled by
    # *weight*, of shape `[last]`: `x / √(mean(x²) + eps) · weight`, as Llama
    # normalises.
    #
    # With `F32` data and *weight* of shape `[last]`, it is one fused op
    # (`Op::RMSNorm`), which computes what the composite computes, operation for
    # operation, on host devices.
    def rmsnorm(weight : Tensor, eps : Number = 1e-5) : Tensor
      if fusable_row?(-1) && weight.shape == [shape[-1]]
        check_compatible("rmsnorm", {weight})
        return Tensor.lazy(Node.new(Op::RMSNorm, [self, weight.expand(shape)], shape, dtype, device, epsilon: eps.to_f32))
      end
      self / ((self * self).mean(-1, keepdims: true) + eps).sqrt * weight
    end

    # Returns RMS normalisation over the last axis without a weight: each row
    # divided by its root mean square, `x / √(Σx²/n + ε)`, with the bits of
    # `#rmsnorm` by a weight of ones, at no weight's cost. PyTorch's
    # `F.rms_norm` with no `eps` uses `Float32::EPSILON`; pass it to match.
    #
    # With `F32` data it is one fused op (`Op::RMSNorm` with no weight).
    def rmsnorm(eps : Number = 1e-5) : Tensor
      return Tensor.lazy(Node.new(Op::RMSNorm, [self], shape, dtype, device, epsilon: eps.to_f32)) if fusable_row?(-1)
      self / ((self * self).mean(-1, keepdims: true) + eps).sqrt
    end

    # The most query rows per head, cached positions, and value columns that
    # `.attention` fuses. Over more positions the composite's three ops are
    # faster, as they spread the work over more threads.
    ATTENTION_ROWS      =  16
    ATTENTION_POSITIONS = 256
    ATTENTION_COLUMNS   = 128

    # The most positions a row may hold in `.ragged_attention`.
    RAGGED_POSITIONS = 4096

    # Returns attention: `softmax(q · kᵀ · scale + mask) · v`, for queries *q*
    # `[..., rows, width]`, keys *k* `[..., positions, width]` and values *v*
    # `[..., positions, value width]`, with *mask* broadcast to `[...,
    # rows, positions]`.
    #
    # With *causal*, in place of a mask, each query sees only the keys of its
    # band (see `AttentionBand`): a query at position `p` sees keys `p -
    # window` through `p`, or every key up to `p` without a *window*. Queries
    # are the last positions, `rows / group` of them, each repeated *group*
    # times when grouped heads are stacked as rows. It computes what the
    # composite with `.causal_mask(rows / group, positions, window: window)`,
    # repeated *group* times, computes:
    #
    # ```
    # Tensor.attention(q, k, v, scale: 0.125, causal: true) # q, k, v [batch, heads, T, 64]
    # Tensor.attention(q, k, v, scale: 0.125, causal: true, window: 1024)
    # ```
    #
    # On a device that `Device#fuses_band_attention?` for these widths, with `F32` data, a
    # causal attention is a few ops (`Op::BandStats`, `Op::BandAttention`, and
    # for its gradient `Op::BandRowGrad` and the query, key and value
    # gradients), which keep no `[rows, positions]` array and skip keys outside
    # each band; they add in the composite's orders, so they have its bits.
    #
    # *form* picks how a causal attention is computed: `Band`, the default, as
    # above; `Composite`, as the composite under the band's mask; or `Flash`,
    # FlashAttention-2, on a device that `Device#fuses_flash_attention?` for
    # these widths, else as `Band`. Flash is one sweep of each band forward
    # (`Op::FlashAttention`) and the band's query, key and value gradient ops
    # backward, keeping as little as the band; its online softmax rounds
    # differently, so it matches the composite within rounding, not bit for
    # bit, and gives the same bits run after run.
    #
    # ```
    # Tensor.attention(q, k, v, scale: 0.125, causal: true, form: :flash)
    # ```
    #
    # On a device that `Device#fuses_attention?`, with q, k, v and any mask in
    # one dtype, at most `ATTENTION_ROWS` rows per head, `ATTENTION_POSITIONS`
    # positions and `ATTENTION_COLUMNS` value columns, as decoding has, it is
    # one op (`Op::Attention`), whose scores never leave the GPU; it adds in
    # the composite's orders, so on a shape-invariant device it has the
    # composite's bits in `F32`. In `BF16` or `F16` it rounds only its output,
    # where the composite also rounds the scores and the weights. Otherwise it
    # is the composite: a matmul, a fused softmax and a matmul.
    def self.attention(q : Tensor, k : Tensor, v : Tensor, *, scale : Number, mask : Tensor? = nil,
                       causal : Bool = false, window : Int32? = nil, group : Int32 = 1, form : AttentionForm? = nil) : Tensor
      if causal
        raise ArgumentError.new("attention takes a mask or causal, not both") if mask
        return band_attention(q, k, v, scale.to_f32, window, group, form || AttentionForm::Band)
      end
      raise ArgumentError.new("a window needs causal attention") if window
      raise ArgumentError.new("a form needs causal attention") if form
      if attention_fusable?(q, k, v, mask)
        q.check_compatible("attention", mask ? [k, v, mask] : [k, v])
        scores = q.shape[0...-1] + [k.shape[-2]]
        srcs = [q, k, v]
        srcs << mask.expand(scores) if mask
        return Tensor.lazy(Node.new(Op::Attention, srcs, q.shape[0...-1] + [v.shape[-1]], q.dtype, q.device, scale: scale.to_f32))
      end
      q.matmul(k.transpose).softmax(scale: scale, mask: mask).matmul(v)
    end

    # Returns causal attention in *form*: flash or band ops where the device
    # fuses them, else `.attention` under the band's mask.
    private def self.band_attention(q : Tensor, k : Tensor, v : Tensor, scale : Float32, window : Int32?, group : Int32,
                                    form : AttentionForm) : Tensor
      check_band(q, k, v, window, group)
      length, positions = q.shape[-2] // group, k.shape[-2]
      band = AttentionBand.new(length, window)
      fusable = {q, k, v}.all?(&.dtype.f32?) && positions > 0
      width, out_width = q.shape[-1], v.shape[-1]
      if form.flash? && fusable && q.device.fuses_flash_attention?(width, out_width)
        packed = Tensor.lazy(Node.new(Op::FlashAttention, [q, k, v], q.shape[0...-1] + [out_width + 2], q.dtype, q.device,
          scale: scale, band: band))
        return packed.slice(-1, 0, out_width)
      end
      if !form.composite? && fusable && q.device.fuses_band_attention?(width, out_width)
        stats = Tensor.lazy(Node.new(Op::BandStats, [q, k], q.shape[0...-1] + [2], q.dtype, q.device, scale: scale, band: band))
        return Tensor.lazy(Node.new(Op::BandAttention, [q, k, v, stats], q.shape[0...-1] + [v.shape[-1]], q.dtype, q.device,
          scale: scale, band: band))
      end
      mask = causal_mask(length, positions, q.device, window: window, dtype: q.dtype)
      mask = mask.expand([group, length, positions]).reshape([group * length, positions]) if group > 1
      attention(q, k, v, scale: scale, mask: mask)
    end

    # Raises unless *q*, *k* and *v* make a causal attention in groups of
    # *group* under *window*.
    private def self.check_band(q : Tensor, k : Tensor, v : Tensor, window : Int32?, group : Int32) : Nil
      unless attention_shapes?(q, k, v) && group > 0 && q.shape[-2] % group == 0
        raise ShapeError.new("attention of #{q.shape} against #{k.shape} and #{v.shape} in groups of #{group}")
      end
      length, positions = q.shape[-2] // group, k.shape[-2]
      raise ShapeError.new("#{length} queries need at least as many keys, not #{positions}") if positions < length
      raise ArgumentError.new("window #{window} is negative") if window.try(&.negative?)
      q.check_compatible("attention", [k, v])
    end

    # Returns the attention of packed queries *q*, `[tokens, heads, width]`,
    # each to its own row of shared keys *k* and values *v*, `[rows, kv_heads,
    # capacity, width]`, as one `Op::RaggedAttention`, `[tokens, heads, value
    # width]`. *table* holds three entries per token: its row, the last
    # position it may see, and the positions its row holds. Each query gets
    # `.attention`'s fused bits for its row alone under a causal mask.
    #
    # Only on a device that `Device#fuses_attention?`, with every row holding
    # at most `RAGGED_POSITIONS` positions (see `.ragged_attention?`).
    def self.ragged_attention(q : Tensor, k : Tensor, v : Tensor, table : Array(Int32), *, scale : Number) : Tensor
      q.check_compatible("ragged_attention", {k, v})
      tokens, heads = q.shape[0], q.shape[1]
      unless q.ndim == 3 && k.ndim == 4 && v.ndim == 4 && k.shape[0...3] == v.shape[0...3] && q.shape[2] == k.shape[3] &&
             heads % k.shape[1] == 0 && table.size == 3 * tokens
        raise ShapeError.new("ragged attention of #{q.shape} against #{k.shape} and #{v.shape} with #{table.size} entries")
      end
      raise DeviceError.new("ragged attention needs a device that fuses attention") unless ragged_attention?(q.device, table, v.shape[3])
      ids = Tensor.from(table, [table.size], q.device).named("attention table")
      Tensor.lazy(Node.new(Op::RaggedAttention, [q, k, v, ids], [tokens, heads, v.shape[3]], q.dtype, q.device, scale: scale.to_f32))
    end

    # Returns true when `.ragged_attention` can run on *device* for *table*'s
    # tokens and values *value_width* wide.
    def self.ragged_attention?(device : Device, table : Array(Int32), value_width : Int32) : Bool
      return false unless device.fuses_attention? && value_width <= ATTENTION_COLUMNS
      (0...table.size // 3).all? { |token| 0 < table[3 * token + 2] <= RAGGED_POSITIONS }
    end

    # Returns true when `.attention` of these makes one `Op::Attention`.
    private def self.attention_fusable?(q : Tensor, k : Tensor, v : Tensor, mask : Tensor?) : Bool
      return false unless q.device.fuses_attention? && q.dtype.float? && {k, v}.all? { |other| other.dtype == q.dtype }
      return false unless mask.nil? || mask.dtype == q.dtype
      return false unless attention_shapes?(q, k, v)
      return false unless q.shape[-2] <= ATTENTION_ROWS && 0 < k.shape[-2] <= ATTENTION_POSITIONS && v.shape[-1] <= ATTENTION_COLUMNS
      scores = q.shape[0...-1] + [k.shape[-2]]
      mask.nil? || View.broadcast_shape(scores, mask.shape) == scores
    end

    # Returns true when *q*, *k* and *v* are `[..., rows, width]`, `[...,
    # positions, width]` and `[..., positions, value width]` with the same
    # leading dimensions.
    private def self.attention_shapes?(q : Tensor, k : Tensor, v : Tensor) : Bool
      return false unless q.ndim >= 2 && q.ndim == k.ndim && k.ndim == v.ndim
      lead = q.shape[0...-2]
      lead == k.shape[0...-2] && lead == v.shape[0...-2] && q.shape[-1] == k.shape[-1] && k.shape[-2] == v.shape[-2]
    end

    # Returns `self · cos + rotate_half(self) · sin`, rotary embeddings' rotation
    # of the pairs `(i, i + width/2)` of the last axis, for *cos* and *sin* that
    # broadcast to this shape.
    #
    # With float data it is one fused op (`Op::Rope`), which computes what the
    # composite computes, operation for operation, on every device: it has only
    # multiplications, a negation and an addition, each exact in IEEE arithmetic.
    def rope(cos : Tensor, sin : Tensor) : Tensor
      if fusable_row?(-1) && shape[-1].even? && View.broadcast_shape(shape, cos.shape) == shape &&
         View.broadcast_shape(shape, sin.shape) == shape
        check_compatible("rope", {cos, sin})
        return Tensor.lazy(Node.new(Op::Rope, [self, cos.expand(shape), sin.expand(shape)], shape, dtype, device))
      end
      self * cos + rotate_half * sin
    end

    # Returns the last axis's two halves swapped, the first negated:
    # `[x₁, x₂] → [-x₂, x₁]`, as rotary embeddings rotate pairs of features.
    def rotate_half : Tensor
      half = shape[-1] // 2
      raise ShapeError.new("rotate_half needs an even last axis, not #{shape[-1]}") unless shape[-1] == 2 * half
      Tensor.cat([-slice(-1, half, 2 * half), slice(-1, 0, half)], -1)
    end

    # Returns the transpose of `rotate_half`, `[y₁, y₂] → [y₂, -y₁]`, which carries
    # a gradient back through it.
    protected def rotate_half_transposed : Tensor
      half = shape[-1] // 2
      Tensor.cat([slice(-1, half, 2 * half), -slice(-1, 0, half)], -1)
    end

    # Returns a mask of shape `[rows, cols]`, in *dtype*, to add to attention scores:
    # 0 where query row `i` may attend to key column `j`, and -∞ where `j` lies in
    # its future. The last row sees every column, so with a KV cache holding earlier
    # positions, row `i` sees columns up to `i + cols - rows`. With a *window*,
    # it sees `window` columns before that one too, and no earlier ones.
    #
    # ```
    # Tensor.causal_mask(3, 3, window: 1) # rows [0, -∞, -∞], [0, 0, -∞], [-∞, 0, 0]
    # ```
    def self.causal_mask(rows : Int32, cols : Int32, device : Device = CPU.default, *, window : Int32? = nil, dtype : DType = DType::F32) : Tensor
      raise ShapeError.new("causal mask needs cols >= rows, not #{rows}x#{cols}") unless cols >= rows
      band = AttentionBand.new(rows, window)
      data = Array(Float32).new(rows * cols) do |idx|
        i, j = idx.divmod(cols)
        first, last = band.keys(i, cols)
        first <= j <= last ? 0f32 : -Float32::INFINITY
      end
      mask = from(data, [rows, cols], device)
      dtype.f32? ? mask : mask.to(dtype)
    end

    # True when an op along *axis* can be fused: float data, the last axis, and
    # a row with at least one element.
    private def fusable_row?(axis : Int32) : Bool
      dtype.float? && ndim > 0 && view.normalize_axis(axis) == ndim - 1 && shape[-1] > 0
    end

    private def row_op(op : Op) : Tensor
      Tensor.lazy(Node.new(op, [self], shape, dtype, device))
    end
  end
end
