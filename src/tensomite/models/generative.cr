module Tensomite
  # What a decoder that generates text shares: a cache of every position run
  # so far, a forward pass through it, and generation. A model includes it
  # and provides `config.layers`, `config.heads`, `config.context`, its
  # parameters as `params`, as a `Module` does, and a private
  # `logits(ids : Array(Int32), cache : Cache, last : Bool = false) : Tensor`,
  # which returns the unrealised logits of *ids* after the positions in
  # *cache*, or with *last* those of the last of them only, and appends their
  # keys and values to it; and a private `packed_logits(ids :
  # Array(Array(Int32)), pasts : Array(Int32), pack : CausalSelfAttention::Pack,
  # cache : BatchCache, last : Bool) : Tensor`, which does the same for several
  # sequences at once, after *pasts* positions each, their new positions packed
  # one after another.
  #
  # ```
  # cache = model.new_cache
  # logits = model.forward(bpe.encode("Hello"), cache) # [5, vocab]
  # model.generate(bpe.encode("Hello"), 12, stop: [eos])
  # ```
  module Generative
    # The size in bytes that `#forward_last` keeps one layer's attention scores
    # to, by running fewer positions at once as a sequence grows, though never
    # fewer than `PREFILL_LEAST_ROWS`.
    PREFILL_SCORES     = 512_i64 << 20
    PREFILL_LEAST_ROWS = 32

    # The most positions `#forward_last` runs at once. Fewer take less memory;
    # which runs a prompt fastest depends on the device (`bench/prefill.cr`).
    property prefill_rows : Int32 = 512

    # Keys and values of the positions run so far, one
    # `CausalSelfAttention::Cache` per block: of every position, or in a block
    # that sees only a window of the latest, of little more than those it sees.
    class Cache
      getter layers : Array(CausalSelfAttention::Cache)

      # Returns the number of positions run so far.
      getter length = 0

      # A cache of *count* layers for up to *capacity* positions, each layer
      # holding them all.
      def initialize(count : Int32, capacity : Int32? = nil)
        @layers = Array.new(count) { CausalSelfAttention::Cache.new(capacity) }
      end

      # A cache for up to *capacity* positions of a layer for each of *windows*:
      # nil holds them all, and a number, how many of the latest a position sees,
      # that many and *slack* more.
      def initialize(windows : Array(Int32?), capacity : Int32, slack : Int32)
        @layers = windows.map { |window| CausalSelfAttention::Cache.new(capacity, window: window, slack: slack) }
      end

      # Returns true when `#rewind(length)` can drop the positions from *length* on.
      def rewinds?(length : Int32) : Bool
        @layers.all?(&.rewinds?(length))
      end

      # Drops the positions from *length* on, so that the next forward pass follows
      # the first *length*. Raises `ShapeError`, changing nothing, when a layer has
      # lost positions that the next one would see; a cache made with
      # `new_cache(whole: true)` loses none.
      def rewind(length : Int32) : Nil
        raise ShapeError.new("cannot rewind to #{length} of #{@length} positions: a layer has lost some it would see") unless rewinds?(length)
        @layers.each(&.rewind(length))
        @length = length
      end

      # Empties the cache, keeping its buffers for the positions appended next.
      def reset : Nil
        @layers.each(&.reset)
        @length = 0
      end

      # Returns every layer's keys and values.
      protected def held : Array(Tensor)
        @layers.flat_map { |layer| [layer.keys, layer.values].compact }
      end

      protected def advance(count : Int32) : Nil
        @length += count
      end
    end

    # The keys and values of several rows, each a sequence of its own length,
    # for `#forward` and `#forward_last` over many sequences at once: one
    # `CausalSelfAttention::SharedCache` per block, holding every row. Its
    # buffers are made on the first append and kept when a row is `#reset`.
    #
    # ```
    # cache = model.new_batch_cache(rows: 64, capacity: 2048)
    # logits = model.forward_last(appends, cache) # appends[row] may be empty
    # cache.reset(3)                              # row 3 starts a new sequence
    # ```
    class BatchCache
      # Returns the number of rows.
      getter size : Int32

      getter capacity : Int32
      getter layers : Array(CausalSelfAttention::SharedCache)

      def initialize(@size : Int32, layers : Int32, @capacity : Int32)
        @layers = Array.new(layers) { CausalSelfAttention::SharedCache.new(size, capacity) }
        @lengths = Array(Int32).new(size, 0)
      end

      # Returns the number of positions row *row* holds.
      def length(row : Int32) : Int32
        @lengths[row]
      end

      # Empties row *row*, keeping the buffers.
      def reset(row : Int32) : Nil
        @lengths[row] = 0
      end

      protected def advance(row : Int32, count : Int32) : Nil
        @lengths[row] += count
      end
    end

    # Returns an empty cache for up to *capacity* positions, by default this
    # model's context. Its buffers are made on the first forward pass.
    #
    # A layer that sees only a window of the latest positions, as most of
    # `Gemma`'s do, holds those and little more than `#prefill_rows` others. With
    # *whole*, every layer holds every position, so that the cache can
    # `Cache#rewind` to any.
    #
    # On a shape-invariant device, a sequence's logits have the same bits however
    # it is cut into forward passes, and up to 4,096 positions the same with
    # *whole* or without; past that, GPUs add the longer rows in another order.
    def new_cache(capacity : Int32 = config.context, *, whole : Bool = false) : Cache
      windows = whole ? Array(Int32?).new(config.layers, nil) : layer_windows
      Cache.new(windows, capacity, slack: Math.max(prefill_rows, 1))
    end

    # Returns how many of the latest positions each layer's positions see,
    # themselves among them, or nil for a layer that sees them all.
    private def layer_windows : Array(Int32?)
      Array(Int32?).new(config.layers, nil)
    end

    # Returns an empty cache of *rows* rows, each holding up to *capacity*
    # positions in place, by default this model's context, in every layer.
    def new_batch_cache(rows : Int32, capacity : Int32 = config.context) : BatchCache
      BatchCache.new(rows, config.layers, capacity)
    end

    # Runs each row's *appends* at the positions following those its row of
    # *cache* holds, appends their keys and values to it, and returns realised
    # logits of every new position, `[total, vocab]`, the rows' one after
    # another. A row with no new tokens is left as it is.
    #
    # Each row's logits have the bits `#forward` gives that sequence alone, on
    # a shape-invariant device: the products run once on every row's new
    # positions, and attention runs per row, on the row's own cache.
    def forward(appends : Array(Array(Int32)), cache : BatchCache) : Tensor
      packed(appends, cache, last: false)
    end

    # Runs *appends* as the batched `#forward` does, and returns realised logits
    # of each row's last new position, `[rows with new tokens, vocab]`, in row
    # order, with the bits `#forward_last` gives each sequence alone. A row's
    # long append runs in pieces, as there, before the rest.
    def forward_last(appends : Array(Array(Int32)), cache : BatchCache) : Tensor
      check_appends(appends, cache)
      loop do
        pieces = appends.map_with_index { |ids, row| piece(ids.size, cache.length(row)) }
        long = appends.map_with_index { |ids, row| pieces[row] < ids.size ? ids.first(pieces[row]) : [] of Int32 }
        break if long.all?(&.empty?)
        packed(long, cache, last: true)
        appends = appends.map_with_index { |ids, row| ids[long[row].size..] }
      end
      packed(appends, cache, last: true)
    end

    # Raises unless *appends* has a list for each row of *cache*, some list has
    # tokens, and each row has room for its own.
    private def check_appends(appends : Array(Array(Int32)), cache : BatchCache) : Nil
      raise ShapeError.new("#{appends.size} appends for #{cache.size} rows") unless appends.size == cache.size
      raise ShapeError.new("forward of no tokens") if appends.all?(&.empty?)
      limit = Math.min(cache.capacity, config.context)
      appends.each_with_index do |ids, row|
        total = cache.length(row) + ids.size
        raise ShapeError.new("#{total} positions exceed the #{limit} a row holds") if total > limit && !ids.empty?
      end
    end

    # Returns how many of *count* new positions after *past* to run at once.
    private def piece(count : Int32, past : Int32) : Int32
      return 0 if count == 0
      rows = Math.min(count, Math.max(prefill_rows, 1))
      fitting = PREFILL_SCORES // (4_i64 * config.heads * (past + rows))
      Math.min(rows, Math.max(fitting, PREFILL_LEAST_ROWS)).to_i
    end

    private def packed(appends : Array(Array(Int32)), cache : BatchCache, last : Bool) : Tensor
      check_appends(appends, cache)
      rows = (0...appends.size).reject { |row| appends[row].empty? }
      ids = rows.map { |row| appends[row] }
      pasts = rows.map { |row| cache.length(row) }
      realize_weights if pasts.includes?(0)
      result = packed_logits(ids, pasts, pack(rows, ids, pasts, cache.capacity), cache, last)
      Tensor.realize([result], release: true)
      rows.each_with_index { |row, i| cache.advance(row, ids[i].size) }
      result
    end

    # Returns a step's `CausalSelfAttention::Pack`: each row's segment of the
    # packed positions, with its causal mask, and each new position's slot and
    # ragged-attention entries.
    private def pack(rows : Array(Int32), ids : Array(Array(Int32)), pasts : Array(Int32), capacity : Int32) : CausalSelfAttention::Pack
      start = 0
      slots, table = [] of Int32, [] of Int32
      segments = rows.map_with_index do |row, i|
        count, past = ids[i].size, pasts[i]
        count.times do |j|
          slots << row * capacity + past + j
          table.push(row, past + j, past + count)
        end
        mask = Tensor.causal_mask(count, past + count, device, dtype: compute_dtype)
        segment = CausalSelfAttention::Segment.new(start, count, mask, row, past + count)
        start += count
        segment
      end
      CausalSelfAttention::Pack.new(segments, slots, table)
    end

    # Returns the rows of *x*, packed rows' positions, that hold each row's last.
    private def last_rows(x : Tensor, ids : Array(Array(Int32))) : Tensor
      return x.slice(0, x.shape[0] - 1, x.shape[0]) if ids.size == 1
      ends = [] of Int32
      ids.reduce(0) { |start, row_ids| ends << start + row_ids.size - 1; start + row_ids.size }
      x.gather(Tensor.from(ends, [ends.size], device))
    end

    # Runs *ids* at the positions following those in *cache*, appends their keys and
    # values to *cache*, and returns realised logits of shape `[ids.size, vocab]`.
    def forward(ids : Array(Int32), cache : Cache) : Tensor
      run(ids, cache, last: false)
    end

    # Runs *ids* as `#forward` does, and returns realised logits of the last
    # position only, `[1, vocab]`: the final norm and the head run on one row,
    # however many *ids* there are. Each row of the head depends only on its
    # own input row, so on a shape-invariant device the row has the bits of
    # `#forward`'s last.
    #
    # Long *ids* run in pieces of at most `#prefill_rows` positions, each after
    # the ones before it in *cache*, since attention's memory grows with the
    # positions run at once times those held.
    def forward_last(ids : Array(Int32), cache : Cache) : Tensor
      total = cache.length + ids.size
      limit = Math.min(cache.layers.first?.try(&.capacity) || config.context, config.context)
      raise ShapeError.new("#{total} positions exceed the #{limit} the cache and the context hold") if total > limit
      start = 0
      while (count = piece(ids.size - start, cache.length)) < ids.size - start
        run(ids[start, count], cache, last: true)
        start += count
      end
      run(start == 0 ? ids : ids[start..], cache, last: true)
    end

    # Returns the realised logits of *ids*, or with *last* of the last of them,
    # and advances *cache*. Everything computed on the way but the cache's keys
    # and values gives its memory back as soon as it has been read.
    private def run(ids : Array(Int32), cache : Cache, last : Bool) : Tensor
      realize_weights if cache.length == 0
      result = logits(ids, cache, last: last)
      Tensor.realize([result] + cache.held, release: true)
      cache.advance(count: ids.size)
      result
    end

    # Gives each parameter its tensor in *file*, by the GGUF name that *key*
    # gives for its own, and changed as the block returns it from the stored one.
    #
    # 1. Raises for a tensor that is missing, or that is left over and does not
    #    match *ignore*.
    # 2. Converts float tensors to *dtype*.
    # 3. Transposes each float weight whose parameter matches *transposed*,
    #    stored `[outputs, inputs]`, into tensomite's `[inputs, outputs]`, as
    #    `Module.transposed` does. Quantised weights stay as they are stored,
    #    the layout `Linear` applies them in.
    protected def read_gguf(file : GGUF, dtype : DType, transposed : Regex, key : String -> String, ignore : Regex? = nil,
                            & : String, Tensor -> Tensor) : Nil
      used = Set(String).new
      named_params.each do |name, param|
        stored = key.call(name)
        raise Error.new("#{file.path} lacks #{stored}") unless file.has_key?(stored)
        used << stored
        value = Module.converted(file[stored, param.value.device], dtype)
        shape = param.shape
        if transposed.matches?(name)
          value = yield name, value
          value.dtype.block? ? (shape = shape.reverse) : (value = Module.transposed(value))
        end
        raise ShapeError.new("#{stored}: #{file.path} holds #{value.shape}, the model #{shape}") unless value.shape == shape
        param.value = value
      end
      extra = file.names.reject { |name| used.includes?(name) || ignore.try(&.matches?(name)) }
      raise Error.new("#{file.path} has #{extra.join(", ")}, which the model lacks") unless extra.empty?
    end

    # Computes any parameter that is still to be computed, so that a forward
    # pass reads it rather than computes it and gives its memory back.
    private def realize_weights : Nil
      pending = params.map(&.value).reject(&.node.realized?)
      Tensor.realize(pending) unless pending.empty?
    end

    # Returns *count* tokens generated after *prompt*, each chosen by *sampler* from
    # the logits of the last position, yielding each as it is chosen. Generation
    # stops early after a token in *stop*, which is then the last one returned.
    def generate(prompt : Array(Int32), count : Int32, sampler : Sampler = Sampler.greedy,
                 stop : Enumerable(Int32) = [] of Int32, & : Int32 ->) : Array(Int32)
      cache = new_cache(Math.min(config.context, prompt.size + count))
      logits = forward_last(prompt, cache)
      tokens = [] of Int32
      count.times do |i|
        token = sampler.pick(logits.to_a(Float32))
        tokens << token
        yield token
        break if stop.includes?(token)
        logits = forward_last([token], cache) if i < count - 1
      end
      tokens
    end

    # :ditto:
    def generate(prompt : Array(Int32), count : Int32, sampler : Sampler = Sampler.greedy,
                 stop : Enumerable(Int32) = [] of Int32) : Array(Int32)
      generate(prompt, count, sampler, stop) { }
    end
  end
end
