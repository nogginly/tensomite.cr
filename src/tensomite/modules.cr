module Tensomite
  # `x · weight + bias`, for `x` of shape `[..., inputs]`.
  #
  # The weight is `[inputs, outputs]`, drawn from *init*: by default uniformly
  # from ±1/√inputs, as PyTorch does, so outputs start at about the size of
  # inputs. The bias, if any, starts at zero and is not decayed.
  #
  # A quantised weight, from `#quantize` or a GGUF file, is held as GGUF holds
  # it, `[outputs, inputs]` in a block format, and applied with `Tensor#linear`.
  class Linear < Layer
    getter weight : Parameter
    getter bias : Parameter?

    def initialize(inputs : Int32, outputs : Int32, bias : Bool = true,
                   init : Init = Init.uniform(1 / Math.sqrt(inputs)),
                   rng : Random = Tensomite.rng, device : Device = CPU.default)
      @weight = Parameter.new(init.tensor([inputs, outputs], rng, device))
      @bias = Parameter.new(Tensor.zeros([outputs], device: device), decay: false) if bias
    end

    # Returns `x · weight + bias`, in *dtype*, by default *x*'s; a quantised
    # weight gives `F32`. A 16-bit product in `F32` keeps the sums it rounds
    # otherwise, as a model's logits do.
    def forward(x : Tensor, dtype : DType = x.dtype) : Tensor
      value = weight.value
      value.dtype.block? ? x.linear(value, bias.try(&.value)) : x.matmul(value, bias.try(&.value), dtype: dtype)
    end

    # Joins the weights of *parts*, `Linear`s that read the same input, into one,
    # so that one product computes all their outputs, and returns it; each
    # part's weight becomes a view of its share, so nothing is held twice.
    # Returns `nil`, and changes nothing, when the parts have biases or weights
    # of different dtypes.
    #
    # Quantised weights, `[outputs, inputs]`, are joined by rows, and float
    # ones, `[inputs, outputs]`, by columns, kept as transposed views when every
    # part is one, as loaded weights are. Each output is computed as the
    # part's own product computes it, so the results keep their bits on every
    # device whose products do not depend on their shape.
    def self.merge(parts : Array(Linear)) : Tensor?
      values = parts.map(&.weight.value)
      dtype = values.first.dtype
      return if parts.any?(&.bias) || values.any? { |value| value.dtype != dtype }
      if dtype.block?
        merged = Tensor.cat_rows(values)
        axis = 0
      elsif values.all? { |value| value.view.strides[0] == 1 && value.shape[0] > 1 }
        merged = Tensor.cat(values.map(&.transpose), 0).detach.transpose
        axis = 1
      else
        merged = Tensor.cat(values, 1).detach
        axis = 1
      end
      offset = 0
      parts.each do |part|
        size = part.weight.value.shape[axis]
        part.weight.value = merged.slice(axis, offset, offset + size)
        offset += size
      end
      merged
    end

    # Returns true when every one of *parts* still holds its share of *merged*,
    # as `.merge` left it, so that one product of *merged* stands for theirs.
    def self.merged?(parts : Array(Linear), merged : Tensor) : Bool
      parts.all?(&.weight.value.node.same?(merged.node))
    end

    # Returns `x` times a weight joined by `.merge`.
    def self.apply(x : Tensor, merged : Tensor) : Tensor
      merged.dtype.block? ? x.linear(merged) : x.matmul(merged)
    end

    # Replaces the weight with its transpose quantised to *dtype*, a block
    # format, so that each output's inputs are whole blocks. The inputs must be
    # a multiple of 32.
    def quantize(dtype : DType) : Nil
      value = weight.value
      return if value.dtype == dtype
      raise DTypeError.new("#{value.dtype} weights cannot be quantised again") if value.dtype.block?
      weight.value = value.transpose.contiguous.quantize(dtype)
    end
  end

  # Rows of a `[count, width]` table selected by `I32` ids: a token's id gives
  # its vector. The table is drawn from *init*, by default a normal distribution
  # with standard deviation 0.02, as GPT-2's.
  class Embedding < Layer
    getter weight : Parameter

    def initialize(count : Int32, width : Int32, init : Init = Init.normal(0.02),
                   rng : Random = Tensomite.rng, device : Device = CPU.default)
      @weight = Parameter.new(init.tensor([count, width], rng, device))
    end

    # Returns `[*ids.shape, width]` for ids of any shape.
    def forward(x : Tensor) : Tensor
      weight.value.gather(x)
    end

    # Replaces the table with itself quantised to *dtype*, a block format; the
    # width must be a multiple of 32. Lookups then dequantise the rows they read.
    def quantize(dtype : DType) : Nil
      return if weight.value.dtype == dtype
      raise DTypeError.new("#{weight.value.dtype} tables cannot be quantised again") if weight.value.dtype.block?
      weight.value = weight.value.quantize(dtype)
    end
  end

  # Layer normalisation of the last axis (see `Tensor#layernorm`), with a weight
  # starting at one and a bias at zero, neither decayed.
  class LayerNorm < Layer
    getter weight : Parameter
    getter bias : Parameter
    getter eps : Float64

    def initialize(width : Int32, @eps : Float64 = 1e-5, device : Device = CPU.default)
      @weight = Parameter.new(Tensor.full([width], 1, device: device), decay: false)
      @bias = Parameter.new(Tensor.zeros([width], device: device), decay: false)
    end

    def forward(x : Tensor) : Tensor
      x.layernorm(weight.value, bias.value, eps)
    end
  end

  # Multi-head causal self-attention over rows of `[batch * length, width]`, as
  # in GPT-2: each position attends to itself and the positions before it.
  #
  # The queries, keys and values come from one `Linear` (`c_attn`), whose output
  # is split into thirds and each third into *heads*; `c_proj` maps the heads'
  # joined outputs back to the width. The names are GPT-2's, so its weights load
  # by name. Weights are drawn from *init*, and `c_proj`'s from *proj_init*,
  # which GPT-2 scales down by the depth.
  class CausalSelfAttention < Module
    # The keys and values of the positions run so far, each `[batch, heads,
    # positions, head width]`, so that later positions can attend to them
    # without recomputing them.
    #
    # With a *capacity*, the cache takes up to that many positions into buffers
    # made on the first append, and each append writes its positions into them in
    # place (`Tensor#write`). Without one, each append joins the new positions
    # to a copy of the old (`Tensor.cat`).
    #
    # With a *window* too, for a layer in which each position sees the *window*
    # latest, itself among them, the buffers hold `window + slack + ALIGNMENT`
    # positions, if that is less than the capacity. When an append finds them
    # full, the positions still seen move to the front, and the older ones are
    # lost. A larger *slack* takes more memory, moves them less often, and lets
    # `#rewind` go further back.
    class Cache
      # The positions new ones attend to start at a multiple of this many, up to
      # `ALIGNMENT - 1` before the first they see, so that a kernel that adds a row
      # in chunks at fixed offsets gives the same bits wherever a sequence was cut.
      ALIGNMENT = 64

      getter capacity : Int32?
      getter window : Int32?

      # Returns the number of positions run so far, held or not.
      getter length = 0

      # Returns the number of positions held, the latest ones.
      getter held = 0

      @room : Int32?
      @keys : Tensor? = nil
      @values : Tensor? = nil

      def initialize(@capacity : Int32? = nil, *, window : Int32? = nil, slack : Int32 = 512)
        raise ArgumentError.new("a window of #{window} with a slack of #{slack}") if window && (window < 1 || slack < 0)
        @window = window if capacity && window && window.to_i64 + slack + ALIGNMENT < capacity
        @room = @window.try(&.+(slack + ALIGNMENT)) || capacity
      end

      # Returns the keys held, or `nil` before the first append.
      def keys : Tensor?
        @keys.try(&.slice(2, 0, held))
      end

      # Returns the values held, or `nil` before the first append.
      def values : Tensor?
        @values.try(&.slice(2, 0, held))
      end

      # Empties the cache, keeping its buffers for the positions appended next.
      def reset : Nil
        @length = @held = 0
        @keys = @values = nil unless @capacity
      end

      # Returns true when `#rewind(length)` can drop the positions from *length* on.
      def rewinds?(length : Int32) : Bool
        0 <= length <= @length && @length - @held <= first_attended(length)
      end

      # Drops the positions from *length* on, so that the next append follows the
      # first *length*. Raises `ShapeError` when the cache has lost positions that
      # the next one would see (see `#rewinds?`).
      def rewind(length : Int32) : Nil
        raise ShapeError.new("cannot rewind to #{length} of #{@length} positions, of which the last #{@held} are held") unless rewinds?(length)
        @held -= @length - length
        @length = length
        @keys, @values = keys, values unless @capacity
      end

      # Returns how many positions the next *count* attend to, themselves among them.
      def attended(count : Int32) : Int32
        length - first_attended(length) + count
      end

      # Appends *keys* and *values*, and returns those the new positions attend to
      # (see `#attended`), the new ones last.
      #
      # :nodoc:
      def append(keys : Tensor, values : Tensor) : {Tensor, Tensor}
        count = keys.shape[2]
        if (capacity = @capacity) && length + count > capacity
          raise ShapeError.new("the cache holds #{capacity} positions, not #{length + count}")
        end
        past = length - first_attended(length)
        room = @room
        return slide(keys, values, past, room) if room && held + count > room
        if room
          @keys = (@keys || Cache.empty(keys, room)).write(keys, 2, held)
          @values = (@values || Cache.empty(values, room)).write(values, 2, held)
        else
          @keys = @keys.try { |old| Tensor.cat([old, keys], 2) } || keys
          @values = @values.try { |old| Tensor.cat([old, values], 2) } || values
        end
        @held += count
        @length += count
        first = held - past - count
        {@keys.as(Tensor).slice(2, first, held), @values.as(Tensor).slice(2, first, held)}
      end

      # Appends *keys* and *values* to buffers of *room* positions that lack space
      # for them, and returns those the new positions attend to: the last *past*
      # held, and the new.
      #
      # 1. Joins those in tensors of their own.
      # 2. Writes the joined positions, or the latest that fit, from the buffers'
      #    start. The writes read the joined copies, so they follow step 1's reads.
      # 3. Returns the buffers' positions, so that a copy's memory goes once it is
      #    written, or the copies when they do not fit.
      private def slide(keys : Tensor, values : Tensor, past : Int32, room : Int32) : {Tensor, Tensor}
        total = past + keys.shape[2]
        kept = Math.min(total, room)
        joined = { {@keys, keys}, {@values, values} }.map do |old, new|
          past == 0 ? new : Tensor.cat([old.as(Tensor).slice(2, held - past, held), new], 2)
        end
        @keys, @values = {@keys, @values}.map_with_index do |buffer, i|
          (buffer || Cache.empty(joined[i], room)).write(joined[i].slice(2, total - kept, total), 2, 0)
        end
        @held = kept
        @length += keys.shape[2]
        kept == total ? {self.keys.as(Tensor), self.values.as(Tensor)} : joined
      end

      # Returns the first position that those from *length* on attend to: 0
      # without a window, else the multiple of `ALIGNMENT` at or before the first
      # that position *length* sees.
      private def first_attended(length : Int32) : Int32
        window = @window
        window ? Math.max(length + 1 - window, 0) // ALIGNMENT * ALIGNMENT : 0
      end

      # Returns a realised tensor shaped as *like*, but with *capacity* positions,
      # whose contents are undefined until written.
      protected def self.empty(like : Tensor, capacity : Int32) : Tensor
        shape = like.shape.dup
        shape[2] = capacity
        buffer = like.device.alloc(like.dtype.bytes_for(shape.product(1)))
        Tensor.new(Node.new(buffer, shape, like.dtype, like.device), View.contiguous(shape))
      end
    end

    # The keys and values of many rows, each a sequence of its own length, in
    # one buffer each of `[rows, heads, capacity, head width]`, made on the
    # first append, for a packed `#forward`. Each append writes every row's new
    # positions in place, in one op (`Tensor#write_rows`).
    class SharedCache
      getter rows : Int32
      getter capacity : Int32
      @keys : Tensor? = nil
      @values : Tensor? = nil

      def initialize(@rows : Int32, @capacity : Int32)
      end

      # Writes *keys* and *values*, `[tokens, heads, head width]`, each token at
      # its *slots* entry, `row * capacity + position`, and returns the
      # buffers, `[rows, heads, capacity, head width]`.
      def append(keys : Tensor, values : Tensor, slots : Array(Int32)) : {Tensor, Tensor}
        @keys = (@keys || empty(keys)).write_rows(keys, slots)
        @values = (@values || empty(values)).write_rows(values, slots)
        {@keys.as(Tensor), @values.as(Tensor)}
      end

      private def empty(like : Tensor) : Tensor
        shape = [rows, like.shape[1], capacity, like.shape[2]]
        buffer = like.device.alloc(like.dtype.bytes_for(shape.product(1)))
        Tensor.new(Node.new(buffer, shape, like.dtype, like.device), View.contiguous(shape))
      end
    end

    # One sequence's share of a packed `#forward`: its *count* rows of the pack
    # from *start*, its *mask*, `[count, length]`, and its *row* of a
    # `SharedCache`, which holds *length* positions once this step's are in.
    record Segment, start : Int32, count : Int32, mask : Tensor, row : Int32, length : Int32 do
      # Returns this segment's keys or values, `[1, heads, length, head
      # width]`, from a `SharedCache`'s buffer.
      def held(buffer : Tensor) : Tensor
        buffer.slice(0, row, row + 1).slice(2, 0, length)
      end
    end

    # A step of a packed `#forward`: each sequence's *segments*, each new
    # position's *slots* in the `SharedCache`, `row * capacity + position`,
    # and its *table* entries for `Tensor.ragged_attention`: its row, the last
    # position it may see, and the positions its row holds. The table is empty
    # when the masks hide anything else.
    record Pack, segments : Array(Segment), slots : Array(Int32), table : Array(Int32) do
      # Returns this step for a layer in which each position sees at most
      # *window* positions before it.
      def windowed(window : Int32) : Pack
        narrowed = segments.map do |segment|
          mask = Tensor.causal_mask(segment.count, segment.length, segment.mask.device, window: window, dtype: segment.mask.dtype)
          segment.copy_with(mask: mask)
        end
        Pack.new(narrowed, slots, [] of Int32)
      end
    end

    getter heads : Int32
    getter c_attn : Linear
    getter c_proj : Linear

    def initialize(width : Int32, @heads : Int32, bias : Bool = true,
                   init : Init = Init.normal(0.02), proj_init : Init = init,
                   rng : Random = Tensomite.rng, device : Device = CPU.default)
      raise ShapeError.new("width #{width} does not divide into #{heads} heads") unless width % heads == 0
      @c_attn = Linear.new(width, 3 * width, bias: bias, init: init, rng: rng, device: device)
      @c_proj = Linear.new(width, width, bias: bias, init: proj_init, rng: rng, device: device)
    end

    # Returns the attention of *x*, `[batch * length, width]`, under *mask*,
    # `[length, positions]`, such as `Tensor.causal_mask(length, length)`, or
    # under a band, such as `AttentionBand.new(length)`, which attends in the
    # band's form where the device fuses it (see `Tensor.attention`), keeping
    # no weights for the backward pass: as band ops with the mask's bits, or
    # as flash within rounding.
    #
    # With a *cache*, the new keys and values are appended to it and *x*'s
    # positions attend to every position it holds, so *mask* covers them all:
    # `Tensor.causal_mask(length, past + length)`.
    #
    # 1. Projects *x* to queries, keys and values, each `[batch, heads, length, head width]`.
    # 2. Appends the keys and values to *cache*, if given.
    # 3. Scores queries against keys, scaled by 1/√(head width), masked, and
    #    normalised with softmax; the weights then average the values.
    # 4. Rejoins the heads and projects back to the width.
    #
    # With *dropout*, as in training, it applies to the attention weights and to
    # the projected output, as GPT-2's does; a band then becomes its mask.
    def forward(x : Tensor, mask : Tensor | AttentionBand, cache : Cache? = nil, dropout : Dropout? = nil) : Tensor
      joined = c_attn.call(x)
      length = mask.is_a?(Tensor) ? mask.shape[0] : mask.length
      output = c_proj.call(attend(joined, length, mask, cache, dropout))
      dropout ? dropout.call(output) : output
    end

    # Returns the attention of *x*, `[total, width]`, the new positions of
    # several sequences packed one after another, each *segment* naming its
    # rows, its mask and its cache: what `#forward` gives each sequence alone,
    # with the projections run once for them all.
    def forward(x : Tensor, pack : Pack, cache : SharedCache) : Tensor
      joined = c_attn.call(x)
      total, width = x.shape[0], joined.shape[1] // 3
      head_width = width // heads
      new_keys, new_values = (1..2).map { |part| joined.slice(1, part * width, (part + 1) * width).reshape([total, heads, head_width]) }
      keys, values = cache.append(new_keys, new_values, pack.slots)
      if Tensor.ragged_attention?(x.device, pack.table, head_width)
        q = joined.slice(1, 0, width).reshape([total, heads, head_width])
        attended = Tensor.ragged_attention(q, keys, values, pack.table, scale: 1 / Math.sqrt(head_width))
        return c_proj.call(attended.reshape([total, width]))
      end
      parts = pack.segments.map do |segment|
        attend(joined.slice(0, segment.start, segment.start + segment.count), segment.count, segment.mask, nil,
          held: {segment.held(keys), segment.held(values)})
      end
      c_proj.call(parts.size == 1 ? parts.first : Tensor.cat(parts, 0))
    end

    # Returns the heads' joined attention, `[batch * length, width]`, from
    # *joined*, the queries, keys and values side by side; with *held*, the
    # keys and values to attend to instead, the new ones among them.
    private def attend(joined : Tensor, length : Int32, mask : Tensor | AttentionBand, cache : Cache?, dropout : Dropout? = nil,
                       held : {Tensor, Tensor}? = nil) : Tensor
      rows, width = joined.shape[0], joined.shape[1] // 3
      batch, head_width = rows // length, width // heads
      q, k, v = (0..2).map do |part|
        joined.slice(1, part * width, (part + 1) * width)
          .reshape([batch, length, heads, head_width]).permute([0, 2, 1, 3])
      end
      k, v = held if held
      k, v = cache.append(k, v) if cache
      scale = 1 / Math.sqrt(head_width)
      attended = if mask.is_a?(AttentionBand) && dropout.nil?
                   Tensor.attention(q, k, v, scale: scale, causal: true, window: mask.window, form: mask.form)
                 else
                   mask = Tensor.causal_mask(length, k.shape[-2], q.device, window: mask.window, dtype: q.dtype) if mask.is_a?(AttentionBand)
                   weights = q.matmul(k.transpose).softmax(scale: scale, mask: mask)
                   weights = dropout.call(weights) if dropout
                   weights.matmul(v)
                 end
      attended.permute([0, 2, 1, 3]).reshape([batch * length, width])
    end
  end

  # Root-mean-square normalisation of the last axis (see `Tensor#rmsnorm`), with
  # a weight starting at one and not decayed, as in Llama.
  class RMSNorm < Layer
    getter weight : Parameter
    getter eps : Float64

    def initialize(width : Int32, @eps : Float64 = 1e-5, device : Device = CPU.default)
      @weight = Parameter.new(Tensor.full([width], 1, device: device), decay: false)
    end

    def forward(x : Tensor) : Tensor
      x.rmsnorm(weight.value, eps)
    end
  end

  # Rotary position embeddings, as in Llama: each head's features are taken as
  # pairs `(i, i + width/2)`, and the pair at position `p` is rotated by the
  # angle `p · θ^(-2i/width)`, or by one *scaling* slows (see `Yarn`). With
  # *pairs*, only the first so many turn, as in Gemma 4's global layers, and the
  # rest carry no position.
  #
  # The cosines and sines are computed in `Float32`, as PyTorch computes them,
  # and kept on *device* for the positions used so far, in tables that double
  # when a later one is needed, up to *context*. A 16-bit *x* is rotated by them
  # rounded to its dtype, converted on first use.
  #
  # ```
  # rope = RotaryEmbedding.new(64, context: 2048, theta: 10_000.0)
  # q = rope.call(q, start: past) # q is [batch, heads, length, 64]
  # ```
  class RotaryEmbedding
    # YaRN's scaling, which stretches a model trained on *original_context*
    # positions to *factor* times as many. Pairs that turn at least *beta_fast*
    # times within the original context keep their speed, those that turn at
    # most *beta_slow* times are slowed *factor* times, and those between are
    # blended.
    #
    # *amplitude* multiplies the cosines and sines. With *query_beta*, queries
    # at position `p` are multiplied by
    # `1 + query_beta · ln(1 + ⌊p / original_context⌋)`, which sharpens
    # attention as the text grows, as in Llama 4 and Ministral 3.
    record Yarn, factor : Float64, original_context : Int32, beta_fast : Float64 = 32.0, beta_slow : Float64 = 1.0,
      amplitude : Float64 = 1.0, query_beta : Float64 = 0.0 do
      # Returns YaRN's usual amplitude for *factor*, with *weight* on its
      # logarithm.
      def self.amplitude(factor : Float64, weight : Float64 = 1.0) : Float64
        factor <= 1 ? 1.0 : 0.1 * weight * Math.log(factor) + 1.0
      end

      # Returns the angle per position of each pair of a head of *width*
      # features.
      #
      # 1. Finds the pairs that turn *beta_fast* and *beta_slow* times within
      #    the original context, rounded outwards.
      # 2. Ramps from the full speed at the first to the slowed one at the
      #    second.
      def frequencies(width : Int32, theta : Float64) : Array(Float32)
        low = Math.max(pair_turning(beta_fast, width, theta).floor, 0.0).to_f32
        high = Math.min(pair_turning(beta_slow, width, theta).ceil, width - 1.0).to_f32
        high += 0.001_f32 if low == high
        Array(Float32).new(width // 2) do |i|
          period = theta.to_f32 ** ((2 * i).to_f32 / width)
          full = 1.0_f32 - ((i - low) / (high - low)).clamp(0.0_f32, 1.0_f32)
          1.0_f32 / (factor.to_f32 * period) * (1.0_f32 - full) + 1.0_f32 / period * full
        end
      end

      # Returns the pair, as a fraction, that makes *turns* turns within the
      # original context.
      private def pair_turning(turns : Float64, width : Int32, theta : Float64) : Float64
        width * Math.log(original_context / (turns * 2 * Math::PI)) / (2 * Math.log(theta))
      end

      # Returns the factor that multiplies queries at *position*.
      def query_scale(position : Int32) : Float32
        1.0_f32 + query_beta.to_f32 * Math.log(1.0_f32 + position // original_context)
      end
    end

    # The rotations of packed positions, for `#call`: cosines and sines, each
    # `[positions, 1, width]`, and the factors of `#scale_queries`,
    # `[positions, 1, 1]`, when some differ from 1.
    record Angles, cos : Tensor, sin : Tensor, query_scale : Tensor? = nil

    # Positions the tables hold at first.
    FIRST_POSITIONS = 4096

    getter width : Int32
    getter context : Int32
    getter theta : Float64
    getter scaling : Yarn?

    # Returns the number of positions the tables hold now.
    getter positions : Int32

    getter device : Device
    @frequencies : Array(Float32)
    @cos : Tensor
    @sin : Tensor
    @query_scale : Tensor?
    @converted = {} of DType => {Tensor, Tensor}

    def initialize(@width : Int32, @context : Int32, @theta : Float64 = 10_000.0, @device : Device = CPU.default,
                   @scaling : Yarn? = nil, pairs : Int32 = width // 2)
      raise ShapeError.new("rotary embeddings need an even width, not #{width}") unless width.even?
      raise ShapeError.new("#{pairs} pairs do not fit a width of #{width}") unless 0 <= pairs <= width // 2
      @frequencies = scaling.try(&.frequencies(width, theta)) ||
                     Array(Float32).new(width // 2) { |i| i < pairs ? 1.0_f32 / (theta.to_f32 ** ((2 * i).to_f32 / width)) : 0.0_f32 }
      @positions = Math.min(context, FIRST_POSITIONS)
      @cos, @sin, @query_scale = build(@positions)
    end

    # Returns the rotations of *positions*, to rotate a packed
    # `[positions.size, heads, width]` with `#call`.
    def angles(positions : Array(Int32)) : Angles
      unless positions.all? { |position| 0 <= position < context }
        raise ShapeError.new("rotary embeddings of context #{context} cannot rotate positions #{positions.minmax}")
      end
      reach(positions.max + 1)
      ids = Tensor.from(positions, [positions.size], device).named("positions")
      shape = [positions.size, 1, width]
      scale = @query_scale.try(&.gather(ids).reshape([positions.size, 1, 1])) if scales_queries?(positions.max + 1)
      Angles.new(@cos.gather(ids).reshape(shape), @sin.gather(ids).reshape(shape), scale)
    end

    # Returns *x*, `[tokens, heads, width]`, each token rotated by its entry of
    # *angles* (see `#angles`), as `#call` rotates it at its position.
    def call(x : Tensor, angles : Angles) : Tensor
      x.rope(angles.cos.to(x.dtype), angles.sin.to(x.dtype))
    end

    # Returns *x*, `[..., length, width]`, its rows rotated as positions
    # `start...start + length`: `x · cos + rotate_half(x) · sin`.
    def call(x : Tensor, start : Int32 = 0) : Tensor
      length = x.shape[-2]
      unless x.shape[-1] == width && start + length <= context
        raise ShapeError.new("rotary embeddings of width #{width} and context #{context} cannot rotate #{x.shape} from #{start}")
      end
      reach(start + length)
      cos, sin = tables(x.dtype)
      x.rope(cos.slice(0, start, start + length), sin.slice(0, start, start + length))
    end

    # Returns *queries*, `[tokens, heads, width]`, multiplied by their
    # positions' factors (see `Yarn`), or as they are when every factor is 1.
    def scale_queries(queries : Tensor, angles : Angles) : Tensor
      angles.query_scale.try { |scale| queries * scale.to(queries.dtype) } || queries
    end

    # Returns *queries*, `[..., length, width]` at positions `start...start +
    # length`, multiplied as above.
    def scale_queries(queries : Tensor, start : Int32 = 0) : Tensor
      stop = start + queries.shape[-2]
      return queries unless (scale = @query_scale) && scales_queries?(stop)
      queries * scale.slice(0, start, stop).to(queries.dtype)
    end

    # Returns whether some position before *stop* has a query factor other
    # than 1.
    private def scales_queries?(stop : Int32) : Bool
      (yarn = scaling) ? yarn.query_beta != 0 && stop > yarn.original_context : false
    end

    # Makes the tables hold at least *count* positions, at least doubling them.
    private def reach(count : Int32) : Nil
      return if count <= positions
      @positions = Math.min(Math.max(positions * 2_i64, count), context).to_i
      @cos, @sin, @query_scale = build(@positions)
      @converted.clear
    end

    # Returns the cosines and sines of the first *count* positions, `[count,
    # width]`, and their queries' factors, `[count, 1]`, if *scaling* has any.
    private def build(count : Int32) : {Tensor, Tensor, Tensor?}
      half = width // 2
      amplitude = (scaling.try(&.amplitude) || 1.0).to_f32
      cos = Array(Float32).new(count * width) { |idx| p, i = idx.divmod(width); Math.cos(p.to_f32 * @frequencies[i % half]) * amplitude }
      sin = Array(Float32).new(count * width) { |idx| p, i = idx.divmod(width); Math.sin(p.to_f32 * @frequencies[i % half]) * amplitude }
      yarn = scaling
      scale = if yarn && yarn.query_beta != 0
                Tensor.from(Array(Float32).new(count) { |position| yarn.query_scale(position) }, [count, 1], device).named("query scale")
              end
      {Tensor.from(cos, [count, width], device).named("rope cos"), Tensor.from(sin, [count, width], device).named("rope sin"), scale}
    end

    # Returns the cosines and sines in *dtype*.
    private def tables(dtype : DType) : {Tensor, Tensor}
      return {@cos, @sin} if dtype.f32?
      @converted[dtype] ||= {@cos.to(dtype).realize.detach, @sin.to(dtype).realize.detach}
    end
  end

  # Causal self-attention with grouped queries and rotary embeddings, as in
  # Llama: *heads* query heads share *kv_heads* key and value heads, each shared
  # by `heads / kv_heads` consecutive query heads.
  #
  # With *qk_norm_eps*, each head's queries and keys pass an RMS norm of that
  # epsilon before they are rotated, as in Qwen3; the heads share its weight.
  # With *v_norm_eps*, each head's values pass one without a weight. *scale*
  # multiplies the scores, by default 1/√(head width). With *shared_values*, the
  # values are the keys' projection, before its norm, and there is no `v_proj`.
  # Gemma 4 uses all three.
  #
  # Without *qk_norm_weights*, the queries' and keys' norms have no weights. With
  # *gated*, the heads' joined outputs are multiplied, before `o_proj`, by the
  # sigmoid of another projection of the input, `gate_proj`. Muse Glimmer uses both.
  #
  # Its parts are named as in Hugging Face's Llama (`q_proj`, `k_proj`,
  # `v_proj`, `o_proj`), Qwen3 (`q_norm`, `k_norm`) and Muse Glimmer
  # (`gate_proj`). The keys and values held in a `CausalSelfAttention::Cache` have
  # *kv_heads* heads.
  class GroupedQueryAttention < Module
    getter heads : Int32
    getter kv_heads : Int32
    getter q_proj : Linear
    getter k_proj : Linear
    @v_proj : Linear?
    getter gate_proj : Linear?
    getter o_proj : Linear
    getter q_norm : RMSNorm?
    getter k_norm : RMSNorm?
    @head_width : Int32
    @qk_eps : Float64?
    @v_norm_eps : Float64?
    @scale : Float64
    @joined : Tensor? = nil

    def initialize(width : Int32, @heads : Int32, @kv_heads : Int32, head_width : Int32 = width // heads,
                   bias : Bool = false, init : Init = Init.normal(0.02),
                   rng : Random = Tensomite.rng, device : Device = CPU.default, qk_norm_eps : Float64? = nil,
                   @v_norm_eps : Float64? = nil, scale : Float64? = nil, shared_values : Bool = false,
                   qk_norm_weights : Bool = true, gated : Bool = false)
      @head_width = head_width
      @scale = scale || 1 / Math.sqrt(head_width)
      raise ShapeError.new("#{heads} query heads do not group into #{kv_heads} key and value heads") unless kv_heads > 0 && heads % kv_heads == 0
      @q_proj = Linear.new(width, heads * head_width, bias: bias, init: init, rng: rng, device: device)
      @k_proj = Linear.new(width, kv_heads * head_width, bias: bias, init: init, rng: rng, device: device)
      @v_proj = Linear.new(width, kv_heads * head_width, bias: bias, init: init, rng: rng, device: device) unless shared_values
      @gate_proj = Linear.new(width, heads * head_width, bias: false, init: init, rng: rng, device: device) if gated
      @o_proj = Linear.new(heads * head_width, width, bias: bias, init: init, rng: rng, device: device)
      @qk_eps = qk_norm_eps unless qk_norm_weights
      if qk_norm_eps && qk_norm_weights
        @q_norm = RMSNorm.new(head_width, qk_norm_eps, device: device)
        @k_norm = RMSNorm.new(head_width, qk_norm_eps, device: device)
      end
    end

    # Returns the values' projection: the keys', when they share it.
    def v_proj : Linear
      @v_proj || k_proj
    end

    # Returns the attention of *x*, `[batch * length, width]`, under *mask*,
    # `[length, positions]`, or a band (see `CausalSelfAttention#forward`),
    # with *rope*, if any, rotating queries and keys from the first position not
    # yet in *cache*.
    #
    # 1. Projects *x* to queries `[batch, heads, length, head width]`, and keys
    #    and values `[batch, kv_heads, length, head width]`, and normalises
    #    each head's queries, keys and values if it has norms for them.
    # 2. Rotates queries and keys by position, and scales the queries if *rope*
    #    does (see `RotaryEmbedding::Yarn`).
    # 3. Appends the keys and values to *cache*, if given.
    # 4. Stacks each group's query heads as rows, `[batch, kv_heads, group *
    #    length, head width]`, so that one batched matmul scores them all
    #    against their shared keys, with *mask* repeated for each head, or the
    #    band placing each head's rows at the same positions.
    # 5. Normalises the scores with softmax and averages the values, as one
    #    op on a GPU while decoding (see `Tensor.attention`), gates the heads'
    #    joined outputs if it has a gate, and projects them back to the width.
    def forward(x : Tensor, mask : Tensor | AttentionBand, rope : RotaryEmbedding?, cache : CausalSelfAttention::Cache? = nil) : Tensor
      q, k, v, gate = project(x)
      output(attend(q, k, v, mask.is_a?(Tensor) ? mask.shape[0] : mask.length, mask, rope, cache), gate)
    end

    # Returns the attention of *x*, `[total, width]`, the new positions of
    # several sequences packed one after another, each *segment* naming its
    # rows, its mask and its cache: what `#forward` gives each sequence alone,
    # with the projections run once for them all.
    #
    # *angles* are each packed position's rotation (see
    # `RotaryEmbedding#angles`), so that queries and keys are rotated in one op
    # each for every segment. Both are nil for a layer that rotates nothing.
    def forward(x : Tensor, pack : CausalSelfAttention::Pack, rope : RotaryEmbedding?, angles : RotaryEmbedding::Angles?,
                cache : CausalSelfAttention::SharedCache) : Tensor
      q, k, v, gate = project(x)
      total, head_width = x.shape[0], @head_width
      q, k = q.reshape([total, heads, head_width]), k.reshape([total, kv_heads, head_width])
      q, k = rope.scale_queries(rope.call(q, angles), angles), rope.call(k, angles) if rope && angles
      keys, values = cache.append(k, v.reshape([total, kv_heads, head_width]), pack.slots)
      if !pack.table.empty? && Tensor.ragged_attention?(x.device, pack.table, head_width)
        attended = Tensor.ragged_attention(q, keys, values, pack.table, scale: @scale)
        return output(attended.reshape([total, heads * head_width]), gate)
      end
      q, k = q.reshape([total, heads * head_width]), k.reshape([total, kv_heads * head_width])
      parts = pack.segments.map do |segment|
        rows = {segment.start, segment.start + segment.count}
        attend(q.slice(0, *rows), k.slice(0, *rows), v.slice(0, *rows), segment.count, segment.mask, nil, nil,
          held: {segment.held(keys), segment.held(values)})
      end
      output(parts.size == 1 ? parts.first : Tensor.cat(parts, 0), gate)
    end

    # Returns the heads' joined attention, multiplied by the sigmoid of *gate* if
    # there is one, projected back to the width.
    private def output(attended : Tensor, gate : Tensor?) : Tensor
      o_proj.call(gate ? attended * gate.sigmoid : attended)
    end

    # Returns the heads' joined attention, `[batch * length, heads * head
    # width]`, of projected queries, keys and values, steps 2 to 5 of `#forward`.
    # Without *rope*, the queries and keys are used as they are; *held* are the
    # keys and values to attend to, the new ones among them, if not *k* and *v*.
    private def attend(q : Tensor, k : Tensor, v : Tensor, length : Int32, mask : Tensor | AttentionBand, rope : RotaryEmbedding?,
                       cache : CausalSelfAttention::Cache?, held : {Tensor, Tensor}? = nil) : Tensor
      rows = q.shape[0]
      batch, head_width, group = rows // length, @head_width, heads // kv_heads
      start = cache ? cache.length : 0
      q = split(q, batch, length, heads, head_width)
      k = split(k, batch, length, kv_heads, head_width)
      v = split(v, batch, length, kv_heads, head_width)
      q, k = rope.scale_queries(rope.call(q, start), start), rope.call(k, start) if rope
      k, v = held if held
      k, v = cache.append(k, v) if cache
      grouped = q.reshape([batch, kv_heads, group * length, head_width])
      attended = if mask.is_a?(AttentionBand)
                   Tensor.attention(grouped, k, v, scale: @scale, causal: true, window: mask.window, group: group, form: mask.form)
                 else
                   masks = group == 1 ? mask : mask.expand([group] + mask.shape).reshape([group * length, mask.shape[1]])
                   Tensor.attention(grouped, k, v, scale: @scale, mask: masks)
                 end
      attended = attended.reshape([batch, heads, length, head_width])
      attended.permute([0, 2, 1, 3]).reshape([rows, heads * head_width])
    end

    # Joins the projections of the input into one product (see `Linear.merge`),
    # which `#forward` uses while they hold their shares of it.
    # Returns true when they could be joined.
    def merge : Bool
      !(@joined = Linear.merge(projections)).nil?
    end

    # Returns the projections of the input, each once.
    private def projections : Array(Linear)
      [q_proj, k_proj, @v_proj, gate_proj].compact
    end

    # Returns the queries, keys and values of *x*, and its gate if there is one:
    # from one product of the joined projections while `#merge`'s join holds,
    # else from one each. The first three are normalised head by head when there
    # are norms.
    private def project(x : Tensor) : {Tensor, Tensor, Tensor, Tensor?}
      parts = projections
      if (joined = @joined) && Linear.merged?(parts, joined)
        all = Linear.apply(x, joined)
        sizes = parts.map { |part| part.weight.value.dtype.block? ? part.weight.value.shape[0] : part.weight.value.shape[1] }
        stops = sizes.accumulate
        outputs = stops.zip(sizes).map { |stop, size| all.slice(1, stop - size, stop) }
      else
        outputs = parts.map(&.call(x))
      end
      q, k, v = outputs[0], outputs[1], @v_proj ? outputs[2] : outputs[1]
      gate = outputs.last if gate_proj
      q_norm.try { |norm| q = by_head(q, heads) { |rows| norm.call(rows) } }
      k_norm.try { |norm| k = by_head(k, kv_heads) { |rows| norm.call(rows) } }
      @qk_eps.try do |eps|
        q, k = by_head(q, heads, &.rmsnorm(eps)), by_head(k, kv_heads, &.rmsnorm(eps))
      end
      @v_norm_eps.try { |eps| v = by_head(v, kv_heads, &.rmsnorm(eps)) }
      {q, k, v, gate}
    end

    # Returns *x*, `[rows, count * head width]`, after the block has run on it as
    # `[rows, count, head width]`.
    private def by_head(x : Tensor, count : Int32, & : Tensor -> Tensor) : Tensor
      (yield x.reshape([x.shape[0], count, x.shape[1] // count])).reshape(x.shape)
    end

    private def split(x : Tensor, batch : Int32, length : Int32, count : Int32, head_width : Int32) : Tensor
      x.reshape([batch, length, count, head_width]).permute([0, 2, 1, 3])
    end
  end

  # Llama's MLP: `down_proj(silu(gate_proj(x)) · up_proj(x))`, without biases,
  # its parts named as in Hugging Face's weights.
  class SwiGLU < Layer
    getter gate_proj : Linear
    getter up_proj : Linear
    getter down_proj : Linear
    @gate_up : Tensor? = nil

    def initialize(width : Int32, hidden : Int32, init : Init = Init.normal(0.02),
                   rng : Random = Tensomite.rng, device : Device = CPU.default)
      @gate_proj = Linear.new(width, hidden, bias: false, init: init, rng: rng, device: device)
      @up_proj = Linear.new(width, hidden, bias: false, init: init, rng: rng, device: device)
      @down_proj = Linear.new(hidden, width, bias: false, init: init, rng: rng, device: device)
    end

    def forward(x : Tensor) : Tensor
      if (joined = @gate_up) && Linear.merged?([gate_proj, up_proj], joined)
        both = Linear.apply(x, joined)
        hidden = both.shape[-1] // 2
        return down_proj.call(gated(both.slice(-1, 0, hidden), both.slice(-1, hidden, 2 * hidden)))
      end
      down_proj.call(gated(gate_proj.call(x), up_proj.call(x)))
    end

    # Returns *up* gated by *gate*.
    protected def gated(gate : Tensor, up : Tensor) : Tensor
      gate.swiglu(up)
    end

    # Joins the gate and up projections into one product (see `Linear.merge`),
    # which `#forward` uses while they hold their shares of it. Returns true
    # when they could be joined.
    def merge : Bool
      !(@gate_up = Linear.merge([gate_proj, up_proj])).nil?
    end
  end

  # Gemma's MLP: `SwiGLU` with GELU, in its tanh approximation, for SiLU.
  class GeGLU < SwiGLU
    protected def gated(gate : Tensor, up : Tensor) : Tensor
      gate.gelu * up
    end
  end

  # An elementwise function with no parameters, as a layer, so that `Sequential`
  # can hold it.
  class Activation < Layer
    enum Function
      Gelu
      Tanh
    end

    getter function : Function

    def initialize(@function : Function)
    end

    def self.gelu : Activation
      new(Function::Gelu)
    end

    def self.tanh : Activation
      new(Function::Tanh)
    end

    def forward(x : Tensor) : Tensor
      case function
      in .gelu? then x.gelu
      in .tanh? then x.tanh
      end
    end

    # The function's name, such as `gelu`.
    def kind : String
      function.to_s.downcase
    end
  end

  # Layers applied in turn, each to the previous one's output.
  #
  # Each step runs in a scope named for its kind (`linear`, `gelu`, ...), and its
  # parameters are named by position: `steps.0.weight`.
  #
  # ```
  # mlp = Sequential.new(Linear.new(2, 64), Activation.gelu, Linear.new(64, 1))
  # ```
  class Sequential < Layer
    getter steps : Array(Layer)

    def initialize(*steps : Layer)
      @steps = steps.to_a.map(&.as(Layer))
    end

    def initialize(@steps : Array(Layer))
    end

    def forward(x : Tensor) : Tensor
      steps.reduce(x) { |input, step| step.call(input) }
    end

    protected def child_scope_name(name : String, child : Module) : String
      child.kind
    end
  end
end
