module Tensomite
  # What decoders share whose layers are of two kinds: *windowed* ones, in which
  # each position sees only a window of the latest, and *global* ones, in which
  # it sees all before it. It gives them `Generative`'s cached passes and an
  # uncached one, each layer with the mask and the rotary embeddings of its kind.
  #
  # A model includes it and provides, besides its parameters as a `Module` does:
  #
  # - `config`, with `kinds`, true for each windowed layer, `window`, `context`,
  #   `layers` and `heads`; `device`; and `attention_form`.
  # - `windowed_rope` and `global_rope`, the second nil for global layers that
  #   carry no position.
  # - `blocks`, `embed(ids)`, `head(x)` and `@embed_tokens`: its layers, the
  #   first one's input, the logits of the last one's output, and its table.
  module Windowed
    include Generative

    # Joins, in every layer, the projections that read the same input: see
    # `Llama#merge_projections`.
    def merge_projections : self
      blocks.each(&.merge)
      self
    end

    # Quantises as `Module#quantize` does, then joins the projections again.
    def quantize(dtype : DType, embeddings : Bool = false, except : Regex? = nil) : self
      super
      merge_projections
    end

    # Returns lazy logits `[batch * length, vocab]` for *ids*, `[batch, length]`
    # token ids, each row its own sequence from position 0, without a cache.
    def forward(ids : Tensor) : Tensor
      batch, length = ids.shape
      raise ShapeError.new("#{length} positions exceed the context of #{config.context}") if length > config.context
      near, all = {config.window - 1, nil}.map do |window|
        attention_form.composite? ? mask(length, length, window) : AttentionBand.new(length, window, attention_form)
      end
      x = embed(ids).reshape([batch * length, config.width])
      x = through(x) do |block, input, windowed, _|
        windowed ? block.call(input, near, windowed_rope) : block.call(input, all, global_rope)
      end
      head(x)
    end

    # Returns the logits of *ids* after the positions in *cache*, unrealised, and
    # appends their keys and values to it.
    #
    # 1. Embeds the tokens.
    # 2. Runs each layer, with the mask and the rotary embeddings of its kind.
    # 3. Projects the last layer's output, or its last row, onto the vocabulary.
    private def logits(ids : Array(Int32), cache : Cache, last : Bool = false) : Tensor
      count, past = ids.size, cache.length
      raise ShapeError.new("forward of no tokens") if count == 0
      raise ShapeError.new("#{past + count} positions exceed the context of #{config.context}") if past + count > config.context
      all = mask(count, past + count, nil)
      near = config.kinds.index(true).try { |layer| mask(count, cache.layers[layer].attended(count), config.window - 1) } || all
      x = through(embed(Tensor.from(ids, [count], device).named("ids"))) do |block, x, windowed, layer|
        held = cache.layers[layer]
        windowed ? block.call(x, near, windowed_rope, held) : block.call(x, all, global_rope, held)
      end
      head(last ? x.slice(0, count - 1, count) : x)
    end

    # Returns the logits of several sequences' new positions, packed one after
    # another, each after the positions in its cache, as `#logits` does each.
    private def packed_logits(ids : Array(Array(Int32)), pasts : Array(Int32), pack : CausalSelfAttention::Pack,
                              cache : BatchCache, last : Bool) : Tensor
      positions = ids.zip(pasts).flat_map { |row_ids, past| Array.new(row_ids.size) { |i| past + i } }
      near, near_angles, angles = pack.windowed(config.window - 1), windowed_rope.angles(positions), global_rope.try(&.angles(positions))
      x = through(embed(Tensor.from(ids.flatten, [positions.size], device).named("ids"))) do |block, x, windowed, layer|
        held = cache.layers[layer]
        windowed ? block.call(x, near, windowed_rope, near_angles, held) : block.call(x, pack, global_rope, angles, held)
      end
      head(last ? last_rows(x, ids) : x)
    end

    # Returns *x* after every layer, each run by the block, which is given the
    # layer, its input, whether it is windowed, and its index.
    private def through(x : Tensor, &) : Tensor
      Tensomite.scope("layers") do
        blocks.each_with_index { |block, layer| x = yield block, x, config.kinds[layer], layer }
      end
      x
    end

    private def layer_windows : Array(Int32?)
      config.kinds.map { |windowed| windowed ? config.window : nil }
    end

    # Returns the dtype the model computes in: its weights', after `#to(dtype)`,
    # or `F32` when they are quantised. Its logits are `F32` either way.
    def compute_dtype : DType
      table = @embed_tokens.weight.value.dtype
      table.block? ? DType::F32 : table
    end

    private def mask(rows : Int32, positions : Int32, window : Int32?) : Tensor
      Tensor.causal_mask(rows, positions, device, window: window, dtype: compute_dtype).named(window ? "window mask" : "causal mask")
    end
  end
end
