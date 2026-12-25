module Tensomite
  # An operation a graph node can perform. Devices implement every member.
  enum Op
    # Elementwise `a + b`; sources have the output shape.
    Add
    # Elementwise `a - b`.
    Sub
    # Elementwise `a * b`.
    Mul
    # Elementwise `a / b`, float types only.
    Div
    # Elementwise larger of `a` and `b`.
    Maximum
    # Elementwise `e^x`, float types only.
    Exp
    # Elementwise natural logarithm, float types only.
    Log
    # Elementwise hyperbolic tangent, float types only.
    Tanh
    # Elementwise square root, float types only.
    Sqrt
    # Sum over `Node#axis`, or over all elements when the axis is `nil`.
    Sum
    # Largest element over `Node#axis`, or over all elements when the axis is `nil`.
    Max
    # Row-major copy of one source.
    Copy
    # Source 0 converted elementwise to the node's dtype, rounded to nearest,
    # ties to even. Converts between `F32`, `BF16` and `F16`.
    Convert
    # All sources joined along `Node#axis`, in order.
    Cat
    # Rows of source 0, a 2-D table, selected by the `I32` indices in source 1.
    Gather
    # One element of each row of source 0, a 2-D table: the column the `I32`
    # index of that row in source 1 selects, or 0 where the index is
    # `Node#ignore`.
    Pick
    # The adjoint of `Pick`: a 2-D output, zero but for each row's element at
    # the column the `I32` index of that row in source 1 selects, which holds
    # that row's element of source 0, `[rows]`. Rows whose index is
    # `Node#ignore` are all zero.
    Place
    # Matrix product of `[..., M, K]` and `[..., K, N]`; batch dimensions are already
    # broadcast. An optional third source, a contiguous `[N]` bias, is added to
    # each output after its sum, as a separate `Add` would.
    MatMul
    # `x · wᵀ` for `F32` rows of `[..., K]` (source 0) and a block-format weight
    # `[N, K]` (source 1), stored as GGUF stores it, with blocks along `K`. An
    # optional third source, a contiguous `[N]` bias, is added after each sum.
    # Each row of `x` is quantised to 8 bits per block, as ggml's CPU kernels
    # quantise activations, and each output is a sum over blocks of integer dot
    # products times both scales, in block order.
    BlockMatMul
    # Elementwise 1 where `a >= b` and 0 elsewhere, in the sources' dtype.
    GreaterEqual
    # The adjoint of reading through `Node#source_view`: each output element, in the
    # viewed node's shape, is the sum of the source elements the view reads from it.
    Unview
    # Rows of source 0 added into output rows selected by the `I32` indices in
    # source 1; the adjoint of `Gather`. Rows no index selects are zero.
    ScatterAdd
    # `Node#kernel` applied elementwise to the sources, which have the output shape.
    Kernel
    # Softmax of each row along the last axis, fused: of source 0 times
    # `Node#scale` when it has one, plus source 1 (a mask, expanded to the output
    # shape) when there is one.
    Softmax
    # The gradient of a softmax's input, fused, per row along the last axis:
    # `y · (g - Σ g·y)`, times `Node#scale` when it has one, from the gradient
    # (source 0) and the softmax's output (source 1).
    SoftmaxGrad
    # Log of the softmax of each row along the last axis, fused.
    LogSoftmax
    # The gradient of a log-softmax's input, fused, per row along the last axis:
    # `g - exp(y) · Σ g`, from the gradient (source 0) and the log-softmax's
    # output (source 1).
    LogSoftmaxGrad
    # Cross-entropy of each row of `F32` scores (source 0, `[rows, classes]`)
    # against the `I32` class in source 1, `[rows]`: `-LogSoftmax` at that class,
    # with the bits of `log_softmax.pick` negated, or -0 where the class is
    # `Node#ignore`. The log-softmax is never stored.
    CrossEntropy
    # The gradient of `CrossEntropy`'s scores, fused, per row: with g, source 0,
    # `[rows]`, and the scores and classes as sources 1 and 2, what
    # `LogSoftmaxGrad` gives for the gradient `Place` makes of `-g`, bit for bit,
    # without storing either; rows whose class is `Node#ignore` are zero.
    CrossEntropyGrad
    # Layer normalisation of each row along the last axis, by `Node#epsilon`, then
    # scaled and offset by sources 1 and 2 (weight and bias, expanded to the
    # output shape), fused.
    LayerNorm
    # Layer normalisation's gradients, fused, per row along the last axis, with
    # `Node#epsilon`. With sources g, x and the weight (expanded to the output
    # shape), the input's gradient `(ĝ - mean(ĝ) - x̂ · mean(ĝ · x̂)) / σ`, where
    # `ĝ = g · weight`; with source x alone, the normalised input
    # `x̂ = (x - mean) / σ`.
    LayerNormGrad
    # Root-mean-square normalisation of each row along the last axis, by
    # `Node#epsilon`, then scaled by source 1, if any (the weight, expanded to
    # the output shape), fused: `x / √(Σx²/n + ε) · w`, or without a weight
    # `x / √(Σx²/n + ε)`.
    RMSNorm
    # Rotary embeddings, fused: `x · cos + rotate_half(x) · sin` for x (source
    # 0) and its cosines and sines (sources 1 and 2, expanded to the output
    # shape), where `rotate_half` swaps the halves of the last axis and negates
    # the half it moves from the end to the start.
    Rope
    # Source 0 with each element kept, times `Node#scale`, or zeroed, by
    # `Node#dropout`'s mask (see `Tensor#dropout`).
    Dropout
    # Attention, fused, for a few query rows: for queries q, keys k and values
    # v (sources 0 to 2, `[..., rows, width]`, `[..., positions, width]` and
    # `[..., positions, value width]`), `softmax(q · kᵀ · Node#scale + mask) ·
    # v`, with the mask (source 3, if any) expanded to `[..., rows,
    # positions]`. Only GPUs make it (see `Tensor.attention`).
    Attention
    # Attention for the new positions of many sequences packed together, each
    # attending causally to its own row of a shared cache: queries `[tokens,
    # heads, width]` (source 0), keys and values `[rows, kv_heads, capacity,
    # width]` (sources 1 and 2), and per token, in the `I32` source 3, its row,
    # the last position it may see and the positions its row holds. Each query
    # has `Attention`'s bits for the same row alone. Only GPUs make it (see
    # `Tensor.ragged_attention`).
    RaggedAttention
    # Source 1 copied into the region `Node#source_view` of source 0, in place:
    # the node's buffer is source 0's, and every other element keeps its value.
    # See `Tensor#write`.
    Write
    # Source 1's tokens, `[tokens, heads, width]`, copied in place into source
    # 0, `[rows, heads, capacity, width]`: token `t` into row `slot / capacity`
    # at position `slot % capacity`, for slot `t` of source 2, `I32`. As with
    # `Write`, the node's buffer is source 0's. See `Tensor#write_rows`.
    WriteRows
    # Per query row of a band attention (see `AttentionBand`), the maximum of
    # its scores `q · k · Node#scale` over the band and the sum of their
    # exponentials less it: `[..., rows, 2]`, from q and k (sources 0 and 1,
    # `[..., rows, width]` and `[..., positions, width]`).
    BandStats
    # Band attention, `softmax(q · kᵀ · Node#scale) · v` over each row's band,
    # from q, k, v and their `BandStats` (sources 0 to 3), as the composite
    # with the band's mask computes it.
    BandAttention
    # Per query row of a band attention, the sum of `(g · v) · w` over its
    # band, where w are the softmax weights and g the output's gradient:
    # `[..., rows]`, from q, k, v, the stats and g (sources 0 to 4).
    BandRowGrad
    # The gradient of a band attention's queries, from q, k, v, the stats, g
    # and the `BandRowGrad` (sources 0 to 5).
    BandQueryGrad
    # The gradients of a band attention's keys and values side by side,
    # `[..., positions, width + value width]`, from the same sources as
    # `BandQueryGrad`.
    BandKeyValueGrad
    # FlashAttention-2's forward pass over each row's band, from q, k and v
    # (sources 0 to 2): the output, then the row's maximum score and the sum
    # of its exponentials less it, `[..., rows, value width + 2]`, from one
    # sweep of the keys with an online softmax. The stats are those
    # `BandStats` would give, rounded differently, so `BandQueryGrad` and
    # `BandKeyValueGrad` take them for its gradients.
    FlashAttention

    # Returns true for the ops that write into their first source's buffer.
    def in_place? : Bool
      write? || write_rows?
    end

    # Returns true for the ops that only move elements, without computing with them.
    def moves? : Bool
      copy? || cat? || gather? || write? || write_rows?
    end
  end

  # Which elements a `Dropout` node keeps: element *i* is kept when
  # `Tensomite.dropout_hash(seed, stream, i)` is at least *threshold*, so the
  # mask depends on these numbers and the position alone, the same on every
  # device.
  record DropoutMask, seed : UInt32, stream : UInt32, threshold : UInt32

  # How a model attends in its forward pass without a cache, as in training.
  enum AttentionForm
    # Scores, a masked softmax and a product (`Tensor.attention` with a mask):
    # each layer keeps `[batch, heads, length, length]` weights for the
    # backward pass.
    Composite
    # Band ops (`Tensor.attention` with `causal: true`), where the device fuses
    # them: the composite's bits, keeping a few numbers per row instead of the
    # weights, so memory grows with the length, not its square; slower than
    # the composite on Metal and CUDA. Dropout on the weights needs them, so
    # under dropout a model attends as `Composite`.
    Band
    # FlashAttention-2 (`Tensor.attention` with `form: :flash`), where the
    # device fuses it, else `Band`: memory as `Band`'s, fewer sweeps of the
    # keys, and results that match the composite within rounding, not bit for
    # bit.
    Flash
  end

  # Which keys each query row of a band attention sees. Row `r` of `[...,
  # rows, width]` queries is at position `positions - length + r % length`,
  # so that grouped heads stacked as rows share positions, and a query at
  # position `p` sees keys `p - window` through `p`, or every key up to `p`
  # without a window: the keys `Tensor.causal_mask(length, positions, window:
  # window)` leaves at 0. A module attending under a band computes it in
  # *form* (see `Tensor.attention`); `Composite` builds the band's mask.
  record AttentionBand, length : Int32, window : Int32? = nil, form : AttentionForm = AttentionForm::Band do
    # Returns the first and last key that *row* sees among *positions*.
    def keys(row : Int32, positions : Int32) : {Int32, Int32}
      last = positions - length + row % length
      {window.try { |span| Math.max(0, last - span) } || 0, last}
    end
  end

  # Returns a 32-bit hash of logical element *index* under *seed* and *stream*:
  # two rounds of Chris Wellons' `lowbias32`, in wrapping integer arithmetic
  # that every device computes identically.
  def self.dropout_hash(seed : UInt32, stream : UInt32, index : UInt32) : UInt32
    lowbias32(lowbias32(index &+ seed) ^ stream)
  end

  private def self.lowbias32(x : UInt32) : UInt32
    x ^= x >> 16
    x &*= 0x7feb352d_u32
    x ^= x >> 15
    x &*= 0x846ca68b_u32
    x ^ (x >> 16)
  end

  # A vertex of the compute graph, producing one contiguous array of `shape`.
  #
  # A leaf node has no op and is created realised. Any other node holds an op and its
  # sources until the scheduler realises it, after which it holds only its buffer.
  # A `Scheduler.realize` that releases intermediates may then give that buffer
  # back (`#release`); the node is then neither realised nor computable.
  class Node
    getter op : Op?
    getter srcs : Array(Tensor)
    getter shape : Array(Int32)
    getter dtype : DType
    getter device : Device
    getter axis : Int32?
    # The view an `Unview` node inverts, or the region a `Write` node fills.
    getter source_view : View?
    # The fused kernel a `Kernel` node runs.
    getter kernel : Kernel?
    # The epsilon a `LayerNorm` node adds to each row's variance.
    getter epsilon : Float32?
    # The index for which a `Pick` or `Place` node gives 0.
    getter ignore : Int32?
    # The factor a `Softmax` or `Attention` node multiplies its scores by, or a
    # `SoftmaxGrad` node its result by.
    getter scale : Float32?
    # The mask a `Dropout` node applies.
    getter dropout : DropoutMask?
    # The keys each query row of a band attention's nodes sees.
    getter band : AttentionBand?
    getter buffer : Buffer?
    # The scope the node was built in (see `Tensomite.scope`).
    getter scope : Scope? = Scope.current
    # A name for diagrams, usually given to leaves such as a model's weights.
    property name : String?

    # Returns a node computing *op* of *srcs*.
    #
    # Raises `DTypeError` when the result is in a block format, which no op
    # makes, or when a source is, except `BlockMatMul`'s weight and `Gather`'s
    # table (Decision N).
    def initialize(@op : Op, @srcs : Array(Tensor), @shape, @dtype, @device, @axis = nil, @source_view = nil, @kernel = nil, @epsilon = nil, @scale = nil, @dropout = nil, @ignore = nil, @band = nil)
      raise DTypeError.new("#{op} cannot make #{dtype} tensors") if dtype.block?
      srcs.each_with_index do |src, i|
        next unless src.dtype.block?
        next if i == 1 && op == Op::BlockMatMul
        next if i == 0 && op == Op::Gather
        raise DTypeError.new("#{op} cannot read #{src.dtype} tensors")
      end
    end

    # Returns a node computing this node's op, with its settings, from *srcs*
    # into *dtype*.
    def with(srcs : Array(Tensor), dtype : DType) : Node
      Node.new(op || raise(Error.new("leaf nodes have no op")), srcs, shape, dtype, device, axis, source_view, kernel, epsilon, scale, dropout, ignore, band)
    end

    # Returns true when this node makes or reads `BF16` or `F16` values.
    def float16? : Bool
      dtype.float16? || srcs.any?(&.dtype.float16?)
    end

    # Returns true when this node computes with `BF16` or `F16` values, rather
    # than converting or only moving them.
    def computes_float16? : Bool
      return false if op.try { |kind| kind.convert? || kind.moves? }
      float16?
    end

    # Returns true when a source is in a block format.
    def reads_blocks? : Bool
      srcs.any?(&.dtype.block?)
    end

    # Returns true when a GPU kernel may compute this node: an `F32` result,
    # no source in a block format or a 16-bit float, and no source of more
    # than *max_dims* dimensions. Others run on the host.
    def gpu_eligible?(max_dims : Int32) : Bool
      dtype.f32? && srcs.none? { |src| src.dtype.block? || src.dtype.float16? } && srcs.all? { |src| src.ndim <= max_dims }
    end

    # Returns the options of a `Softmax` or `SoftmaxGrad` node as the GPU kernels
    # take them: bit 1 when it has a scale, bit 2 when a softmax has a mask. A
    # plain softmax has none.
    def softmax_flags : UInt32
      (scale ? 1_u32 : 0_u32) | (op == Op::Softmax && srcs.size > 1 ? 2_u32 : 0_u32)
    end

    def initialize(buffer : Buffer, @shape, @dtype, @device)
      @op = nil
      @srcs = [] of Tensor
      @buffer = buffer
    end

    # Returns the number of elements produced.
    def size : Int32
      shape.product(1)
    end

    # Returns the number of bytes produced.
    def bytesize : Index
      dtype.bytes_for(size)
    end

    # Returns the buffer of a realised node; raises `Error` otherwise.
    def buffer! : Buffer
      @buffer || raise Error.new(released? ? "node's buffer was released after the realize that computed it" : "node is not realised")
    end

    def realized? : Bool
      !@buffer.nil?
    end

    # Returns whether `#release` gave this node's buffer back.
    getter? released = false

    # Gives the buffer back to its device, leaving a node that can no longer be
    # read or computed. Leaves keep their buffers.
    def release : Nil
      return if op.nil?
      @buffer.try(&.release)
      @buffer = nil
      @released = true
    end

    # Records the computed *buffer* and drops the sources so they can be collected.
    def realized(buffer : Buffer) : Nil
      @buffer = buffer
      @srcs = [] of Tensor
    end
  end
end
