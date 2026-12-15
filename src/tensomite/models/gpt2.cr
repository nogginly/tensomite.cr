module Tensomite
  # The GPT-2 decoder, loaded from Hugging Face safetensors weights.
  #
  # ```
  # model = GPT2.load("model.safetensors")
  # cache = model.new_cache
  # logits = model.forward(ids, cache)       # [ids.size, vocab]
  # logits = model.forward([next_id], cache) # one more position, reusing the cache
  # ```
  #
  # It is a `Module` whose parts are named as in Hugging Face's weights file
  # (`wte`, `wpe`, `h.0.attn.c_attn`, `ln_f`), so the file loads by name.
  class GPT2 < Module
    # Sizes of the model: transformer blocks, attention heads, embedding width,
    # longest context and vocabulary.
    record Config, layers : Int32, heads : Int32, width : Int32, context : Int32, vocab : Int32

    # GPT-2's MLP: a `Linear` to four times the width, `gelu`, and a `Linear` back.
    class MLP < Layer
      def initialize(width : Int32, build : Builder)
        @c_fc = build.linear(width, 4 * width)
        @c_proj = build.linear(4 * width, width)
      end

      def forward(x : Tensor, dropout : Dropout? = nil) : Tensor
        output = @c_proj.call(@c_fc.call(x).gelu)
        dropout ? dropout.call(output) : output
      end
    end

    # A transformer block: attention, then an MLP, each after a layer norm and
    # added back to the residual stream.
    class Block < Module
      def initialize(width : Int32, heads : Int32, build : Builder)
        @ln_1 = build.layernorm(width)
        @attn = build.attention(width, heads)
        @ln_2 = build.layernorm(width)
        @mlp = MLP.new(width, build)
      end

      def forward(x : Tensor, mask : Tensor | AttentionBand, cache : CausalSelfAttention::Cache? = nil, dropout : Dropout? = nil) : Tensor
        x = x + @attn.call(@ln_1.call(x), mask, cache, dropout: dropout)
        x + @mlp.call(@ln_2.call(x), dropout: dropout)
      end

      # The block over several sequences' new positions packed together, each
      # segment's attention on its own cache (see `CausalSelfAttention#forward`).
      def forward(x : Tensor, pack : CausalSelfAttention::Pack, cache : CausalSelfAttention::SharedCache) : Tensor
        x = x + @attn.call(@ln_1.call(x), pack, cache)
        x + @mlp.call(@ln_2.call(x))
      end
    end

    include Generative

    # The cache `Generative` keeps: see `Generative::Cache`.
    alias Cache = Generative::Cache

    # Tensors in Hugging Face's file that are not weights: each block's stored causal mask.
    IGNORED = /\.attn\.(masked_)?bias$/

    getter config : Config
    getter device : Device
    # How `#forward` attends: `Composite` (the default) keeps each layer's
    # attention weights for the backward pass; `Band` keeps a few numbers per
    # row instead, with the same bits, where the device fuses band ops; `Flash`
    # keeps as few, in fewer sweeps, within rounding of them (see
    # `AttentionForm`). Dropout on the weights needs them, so `#forward` with a `Dropout` attends as `Composite` either way. Cached forward passes attend as they always do.
    #
    # ```
    # model.attention_form = :band  # train at long contexts in less memory
    # model.attention_form = :flash # the same, faster, within rounding
    # ```
    property attention_form : AttentionForm
    @wte : Embedding
    @wpe : Embedding
    @h : Array(Block)
    @ln_f : LayerNorm

    # Returns the model in the safetensors file at *path*, with *heads* attention
    # heads (12 for GPT-2 small), its weights on *device*.
    #
    # A *path* ending in `.gguf` loads a GGUF file as `Module#save` writes one,
    # quantised weights included, with *heads* from its `gpt2.heads` metadata
    # when it has some (see `#save_gguf`).
    #
    # Float weights load in *dtype*, `F32`, `BF16` or `F16`, whatever the file
    # holds, and the model computes in it (see `Module#to(dtype)`).
    def self.load(path : String, heads : Int32 = 12, device : Device = CPU.default, dtype : DType = DType::F32) : GPT2
      return new(GGUF.open(path), heads, device, dtype) if path.ends_with?(".gguf")
      new(SafeTensors.open(path), heads, device, dtype)
    end

    # Returns the model in *file*, a GGUF file as `#save_gguf` writes one.
    # Sizes other than *heads* come from the weight shapes, and *heads* from the
    # file's `gpt2.heads` metadata when it has some.
    def self.new(file : GGUF, heads : Int32, device : Device, dtype : DType = DType::F32) : GPT2
      vocab, width = file.entries["wte.weight"].shape
      context = file.entries["wpe.weight"].shape[0]
      layers = (0..).index! { |i| !file.has_key?("h.#{i}.ln_1.weight") }
      heads = file.metadata["gpt2.heads"]?.try(&.as_s.to_i) || heads
      new(Config.new(layers, heads, width, context, vocab), Builder.new(device: device, init: Init.placeholder)).load(file, dtype: dtype)
    end

    # Returns the model from *weights*, named as by Hugging Face with or without the
    # `transformer.` prefix. Sizes other than *heads* come from the weight shapes.
    def self.new(weights : SafeTensors, heads : Int32, device : Device, dtype : DType = DType::F32) : GPT2
      prefix = weights.has_key?("transformer.wte.weight") ? "transformer." : ""
      vocab, width = weights.entries[prefix + "wte.weight"].shape
      context = weights.entries[prefix + "wpe.weight"].shape[0]
      layers = (0..).index! { |i| !weights.has_key?("#{prefix}h.#{i}.ln_1.weight") }
      config = Config.new(layers, heads, width, context, vocab)
      new(config, Builder.new(device: device, init: Init.placeholder)).load(weights, prefix: prefix, ignore: IGNORED, dtype: dtype)
    end

    # Returns a model of *config*'s sizes, its parts made by *build*.
    def initialize(@config : Config, build : Builder)
      @device = build.device
      @attention_form = build.attention_form
      @wte = build.embedding(config.vocab, config.width)
      @wpe = build.embedding(config.context, config.width)
      @h = Array.new(config.layers) { Block.new(config.width, config.heads, build) }
      @ln_f = build.layernorm(config.width)
    end

    # Writes the model to a GGUF file at *path*, quantised weights as they are,
    # with its heads as `gpt2.heads` metadata, so that `.load` needs nothing
    # else to read it back.
    #
    # ```
    # model.quantize(DType::Q8_0, embeddings: true).save_gguf("best/model.gguf")
    # ```
    def save_gguf(path : String) : Nil
      raise ArgumentError.new("#{path} is not a .gguf path") unless path.ends_with?(".gguf")
      save(path, {"gpt2.heads" => config.heads.to_s})
    end

    # Returns lazy logits `[batch * length, vocab]` for *ids*, `[batch, length]`
    # token ids, each row its own sequence from position 0, without a cache: the
    # forward pass of training. With *dropout*, it applies after the embeddings,
    # to each block's attention weights, and after each attention and MLP, as
    # GPT-2's training does.
    #
    # ```
    # loss = model.call(ids).cross_entropy(targets) # ids [8, 256], targets [2048]
    # loss = model.call(ids, dropout: Dropout.new(0.1, seed: step.to_u64)).cross_entropy(targets)
    # ```
    def forward(ids : Tensor, dropout : Dropout? = nil) : Tensor
      batch, length = ids.shape
      if length > config.context
        raise ShapeError.new("#{length} positions exceed the context of #{config.context}")
      end
      x = Tensomite.scope("embedding") do
        (@wte.call(ids) + positions(0, length)).reshape([batch * length, config.width])
      end
      x = dropout.call(x) if dropout
      mask = if !attention_form.composite? && dropout.nil?
               AttentionBand.new(length, form: attention_form)
             else
               Tensor.causal_mask(length, length, device, dtype: compute_dtype).named("causal mask")
             end
      @h.each { |block| x = block.call(x, mask, dropout: dropout) }
      Tensomite.scope("head") { @ln_f.call(x).linear(@wte.weight.value, dtype: DType::F32) }
    end

    # Returns the unrealised logits of *ids* from an empty cache, for diagrams
    # (`Tensor#to_mermaid`). The graph is scoped as `embedding`, then `h` for each
    # block, holding `attn` and `mlp`, then `head`.
    def graph(ids : Array(Int32)) : Tensor
      logits(ids, new_cache)
    end

    # Returns the dtype the model computes in: its weights', after `#to(dtype)`,
    # or `F32` when they are quantised. Its logits are `F32` either way.
    def compute_dtype : DType
      table = @wte.weight.value.dtype
      table.block? ? DType::F32 : table
    end

    # Returns the embeddings of positions `start...start + count`: a slice of
    # the table, or, when it is quantised, a lookup that dequantises its rows.
    private def positions(start : Int32, count : Int32) : Tensor
      table = @wpe.weight.value
      return table.slice(0, start, start + count) unless table.dtype.block?
      @wpe.call(Tensor.from(Array.new(count) { |i| start + i }, [count], device).named("positions"))
    end

    # Returns the logits of several sequences' new positions, packed one after
    # another, each after the positions in its cache, as `#logits` does each.
    private def packed_logits(ids : Array(Array(Int32)), pasts : Array(Int32), pack : CausalSelfAttention::Pack,
                              cache : BatchCache, last : Bool) : Tensor
      total = ids.sum(&.size)
      x = Tensomite.scope("embedding") do
        places = ids.zip(pasts).map { |row_ids, past| positions(past, row_ids.size) }
        @wte.call(Tensor.from(ids.flatten, [total], device).named("ids")) + (places.size == 1 ? places.first : Tensor.cat(places, 0))
      end
      @h.each_with_index { |block, layer| x = block.call(x, pack, cache.layers[layer]) }
      x = last_rows(x, ids) if last
      Tensomite.scope("head") { @ln_f.call(x).linear(@wte.weight.value, dtype: DType::F32) }
    end

    # Returns the logits of *ids* after the positions in *cache*, unrealised, and
    # appends their keys and values to it; `#forward` advances it after realising.
    #
    # 1. Embeds tokens and positions.
    # 2. Runs each block: attention then MLP, each after a layer norm and added
    #    back to the residual stream.
    # 3. Applies the final layer norm and projects onto the token embeddings.
    private def logits(ids : Array(Int32), cache : Cache, last : Bool = false) : Tensor
      count, past = ids.size, cache.length
      raise ShapeError.new("forward of no tokens") if count == 0
      if past + count > config.context
        raise ShapeError.new("#{past + count} positions exceed the context of #{config.context}")
      end
      x = Tensomite.scope("embedding") do
        @wte.call(Tensor.from(ids, [count], device).named("ids")) + positions(past, count)
      end
      mask = Tensor.causal_mask(count, past + count, device, dtype: compute_dtype).named("causal mask")
      @h.each_with_index { |block, layer| x = block.call(x, mask, cache.layers[layer]) }
      x = x.slice(0, count - 1, count) if last
      Tensomite.scope("head") { @ln_f.call(x).linear(@wte.weight.value, dtype: DType::F32) }
    end
  end
end
