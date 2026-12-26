require "json"

module Tensomite
  # A Llama-family decoder, such as SmolLM2, Ministral 3 or Qwen3, loaded from a
  # Hugging Face model directory (its `config.json` and `model.safetensors`,
  # whole or in shards) or from a GGUF file.
  #
  # ```
  # model = Llama.load("models/smollm2-135m-instruct")
  # model = Llama.load("models/smollm2-135m-instruct-f16.gguf")
  # cache = model.new_cache
  # logits = model.forward(ids, cache)       # [ids.size, vocab]
  # logits = model.forward([next_id], cache) # one more position, reusing the cache
  # ```
  #
  # It is a `Module` whose parts are named as in Hugging Face's weights file
  # (`model.embed_tokens`, `model.layers.0.self_attn.q_proj`, `model.norm`,
  # and `lm_head` unless the head shares the embeddings), so the file loads by
  # name. PyTorch stores each `Linear`'s weight transposed, so each loads as
  # `[inputs, outputs]`: a transposed view of the stored layout on a GPU, a
  # contiguous copy on the host (see `Device#prefers_transposed_weights?`).
  class Llama < Module
    # Sizes of the model, and the constants of its rotary embeddings and norms.
    # With *qk_norm*, attention normalises each head's queries and keys, as
    # Qwen3's does.
    record Config,
      layers : Int32, heads : Int32, kv_heads : Int32, width : Int32, hidden : Int32,
      head_width : Int32, context : Int32, vocab : Int32,
      rope_theta : Float64 = 10_000.0, eps : Float64 = 1e-5, tied : Bool = true,
      rope_scaling : RotaryEmbedding::Yarn? = nil, qk_norm : Bool = false do
      # Returns the configuration in a Hugging Face `config.json`.
      #
      # Raises `Error` for a configuration this model would run wrongly, such as
      # rotary embeddings scaled other than by YaRN, biases in the MLP, or
      # attention over a sliding window.
      def self.from_json(json : String) : Config
        config = JSON.parse(json)
        unless config["rope_scaling"]?.try(&.raw).nil?
          raise Error.new("rope_scaling #{config["rope_scaling"].to_json} is not supported")
        end
        rope = config["rope_parameters"]? || config
        %w[attention_bias mlp_bias use_sliding_window].each do |flag|
          raise Error.new("#{flag} is not supported") if config[flag]?.try(&.as_bool)
        end
        width, heads = config["hidden_size"].as_i, config["num_attention_heads"].as_i
        new(
          layers: config["num_hidden_layers"].as_i, heads: heads,
          kv_heads: config["num_key_value_heads"]?.try(&.as_i) || heads,
          width: width, hidden: config["intermediate_size"].as_i,
          head_width: config["head_dim"]?.try(&.as_i?) || width // heads,
          context: config["max_position_embeddings"].as_i, vocab: config["vocab_size"].as_i,
          rope_theta: rope["rope_theta"]?.try { |theta| theta.as_f? || theta.as_i.to_f } || 10_000.0,
          eps: config["rms_norm_eps"]?.try { |eps| eps.as_f? || eps.as_i.to_f } || 1e-5,
          tied: config["tie_word_embeddings"]?.try(&.as_bool) || false, rope_scaling: rope_scaling(rope),
          qk_norm: config["model_type"]?.try(&.as_s?) == "qwen3")
      end

      # Returns the scaling in `rope_parameters`, or `nil` for none, with the
      # defaults Hugging Face gives what YaRN's leave out.
      private def self.rope_scaling(rope : JSON::Any) : RotaryEmbedding::Yarn?
        type = rope["rope_type"]?.try(&.as_s) || "default"
        return if type == "default"
        raise Error.new("rope_type #{type} is not supported") unless type == "yarn"
        raise Error.new("YaRN without truncation is not supported") if rope["truncate"]?.try(&.as_bool?) == false
        number = ->(key : String, default : Float64) { rope[key]?.try { |value| value.as_f? || value.as_i?.try(&.to_f) } || default }
        factor, original = number.call("factor", 0.0), number.call("original_max_position_embeddings", 0.0)
        raise Error.new("rope_parameters lacks YaRN's factor or original context") unless factor > 0 && original > 0
        weight, all = number.call("mscale", 0.0), number.call("mscale_all_dim", 0.0)
        weight, all = 1.0, 0.0 if weight == 0 || all == 0
        amplitude = RotaryEmbedding::Yarn.amplitude(factor, weight) / RotaryEmbedding::Yarn.amplitude(factor, all)
        RotaryEmbedding::Yarn.new(factor, original.to_i,
          beta_fast: number.call("beta_fast", 32.0), beta_slow: number.call("beta_slow", 1.0),
          amplitude: number.call("attention_factor", amplitude), query_beta: number.call("llama_4_scaling_beta", 0.0))
      end
    end

    # The GGUF architectures this model runs: Llama, Ministral 3's text model,
    # and Qwen3.
    GGUF_ARCHITECTURES = {"llama", "mistral3", "qwen3"}

    # Returns the configuration in a GGUF file's metadata, whose keys start with
    # its architecture's name, as `llama.block_count`. The head is tied unless
    # the file holds `output.weight`.
    #
    # Raises `Error` for an architecture this model does not run, and for rotary
    # embeddings scaled other than by YaRN.
    def self.config(file : GGUF) : Config
      meta = file.metadata
      arch = meta["general.architecture"]?.try(&.as_s)
      unless arch.in?(GGUF_ARCHITECTURES)
        raise Error.new("#{file.path} holds a #{arch} model, not one of #{GGUF_ARCHITECTURES.join(", ")}")
      end
      find = ->(name : String) { meta["#{arch}.#{name}"]? }
      key = ->(name : String) { find.call(name) || raise Error.new("#{file.path} lacks #{arch}.#{name}") }
      width, heads = key.call("embedding_length").as_i, key.call("attention.head_count").as_i
      Config.new(
        layers: key.call("block_count").as_i, heads: heads,
        kv_heads: find.call("attention.head_count_kv").try(&.as_i) || heads,
        width: width, hidden: key.call("feed_forward_length").as_i,
        head_width: (find.call("rope.dimension_count") || find.call("attention.key_length")).try(&.as_i) || width // heads,
        context: key.call("context_length").as_i,
        vocab: find.call("vocab_size").try(&.as_i) || file.entries["token_embd.weight"].shape[0],
        rope_theta: find.call("rope.freq_base").try(&.as_f) || 10_000.0,
        eps: key.call("attention.layer_norm_rms_epsilon").as_f,
        tied: !file.has_key?("output.weight"), rope_scaling: rope_scaling(file, arch),
        qk_norm: arch == "qwen3")
    end

    # Returns the scaling of rotary embeddings and queries in the metadata of
    # *file*, of architecture *arch*, or `nil` for none.
    private def self.rope_scaling(file : GGUF, arch : String?) : RotaryEmbedding::Yarn?
      type = file.metadata["#{arch}.rope.scaling.type"]?.try(&.as_s) || "none"
      number = ->(name : String, default : Float64) do
        file.metadata["#{arch}.#{name}"]?.try { |value| value.as_f? || value.as_i.to_f } || default
      end
      query_beta = number.call("attention.temperature_scale", 0.0)
      if type == "none"
        raise Error.new("#{file.path}: query scaling without YaRN is not supported") unless query_beta == 0
        return
      end
      raise Error.new("#{file.path}: rope scaling #{type} is not supported") unless type == "yarn"
      factor, original = number.call("rope.scaling.factor", 0.0), number.call("rope.scaling.original_context_length", 0.0)
      raise Error.new("#{file.path} lacks YaRN's factor or original context") unless factor > 0 && original > 0
      weight = number.call("rope.scaling.yarn_log_multiplier", 0.0)
      amplitude = RotaryEmbedding::Yarn.amplitude(factor) / RotaryEmbedding::Yarn.amplitude(factor, weight)
      RotaryEmbedding::Yarn.new(factor, original.to_i,
        beta_fast: number.call("rope.scaling.yarn_beta_fast", 32.0), beta_slow: number.call("rope.scaling.yarn_beta_slow", 1.0),
        amplitude: amplitude * number.call("rope.scaling.attn_factor", 1.0), query_beta: query_beta)
    end

    # The names of GGUF's tensors, by the names of this model's parameters,
    # within each block and outside them.
    GGUF_BLOCK = {
      "input_layernorm.weight"          => "attn_norm.weight",
      "post_attention_layernorm.weight" => "ffn_norm.weight",
      "self_attn.q_proj.weight"         => "attn_q.weight",
      "self_attn.k_proj.weight"         => "attn_k.weight",
      "self_attn.v_proj.weight"         => "attn_v.weight",
      "self_attn.o_proj.weight"         => "attn_output.weight",
      "self_attn.q_norm.weight"         => "attn_q_norm.weight",
      "self_attn.k_norm.weight"         => "attn_k_norm.weight",
      "mlp.gate_proj.weight"            => "ffn_gate.weight",
      "mlp.up_proj.weight"              => "ffn_up.weight",
      "mlp.down_proj.weight"            => "ffn_down.weight",
    }
    GGUF_TOP = {"model.embed_tokens.weight" => "token_embd.weight", "model.norm.weight" => "output_norm.weight", "lm_head.weight" => "output.weight"}

    # Returns the GGUF name of parameter *name*.
    def self.gguf_name(name : String) : String
      if match = name.match(/^model\.layers\.(\d+)\.(.+)$/)
        "blk.#{match[1]}.#{GGUF_BLOCK[match[2]]}"
      else
        GGUF_TOP[name]
      end
    end

    # A transformer block: attention, then an MLP, each after an RMS norm and
    # added back to the residual stream.
    class Block < Module
      def initialize(config : Config, build : Builder)
        @input_layernorm = build.rmsnorm(config.width, config.eps)
        @self_attn = build.grouped_attention(config.width, config.heads, config.kv_heads, config.head_width, bias: false,
          qk_norm_eps: config.qk_norm ? config.eps : nil)
        @post_attention_layernorm = build.rmsnorm(config.width, config.eps)
        @mlp = build.swiglu(config.width, config.hidden)
      end

      def forward(x : Tensor, mask : Tensor | AttentionBand, rope : RotaryEmbedding, cache : CausalSelfAttention::Cache? = nil) : Tensor
        x = x + @self_attn.call(@input_layernorm.call(x), mask, rope, cache)
        x + @mlp.call(@post_attention_layernorm.call(x))
      end

      # The block over several sequences' new positions packed together, each
      # segment's attention on its own cache (see `GroupedQueryAttention#forward`).
      def forward(x : Tensor, pack : CausalSelfAttention::Pack, rope : RotaryEmbedding, angles : RotaryEmbedding::Angles,
                  cache : CausalSelfAttention::SharedCache) : Tensor
        x = x + @self_attn.call(@input_layernorm.call(x), pack, rope, angles, cache)
        x + @mlp.call(@post_attention_layernorm.call(x))
      end

      # Joins the projections that read the same input: queries, keys and
      # values, and the MLP's gate and up (see `Linear.merge`).
      def merge : Nil
        @self_attn.merge
        @mlp.merge
      end
    end

    # The embeddings, blocks and final norm: Hugging Face's `model`.
    class Body < Module
      getter embed_tokens : Embedding
      getter layers : Array(Block)
      getter norm : RMSNorm

      def initialize(config : Config, build : Builder)
        @embed_tokens = build.embedding(config.vocab, config.width)
        @layers = Array.new(config.layers) { Block.new(config, build) }
        @norm = build.rmsnorm(config.width, config.eps)
      end
    end

    include Generative

    # The cache `Generative` keeps: see `Generative::Cache`.
    alias Cache = Generative::Cache

    # Weights stored transposed in Hugging Face's file: every `Linear`'s.
    TRANSPOSED = /_proj\.weight$|^lm_head\.weight$/

    getter config : Config
    getter device : Device
    # How `#forward` attends: `Composite` (the default) keeps each layer's
    # attention weights for the backward pass; `Band` keeps a few numbers per
    # row instead, with the same bits, where the device fuses band ops; `Flash`
    # keeps as few, in fewer sweeps, within rounding of them (see
    # `AttentionForm`). Cached forward passes attend as they always do.
    #
    # ```
    # model.attention_form = :band  # train at long contexts in less memory
    # model.attention_form = :flash # the same, faster, within rounding
    # ```
    property attention_form : AttentionForm
    getter rope : RotaryEmbedding
    @model : Body
    @lm_head : Linear?

    # Returns the model at *path*, with its weights on *device*: a GGUF file
    # when *path* ends in `.gguf`, else a Hugging Face directory, from its
    # `config.json` and `model.safetensors`, or the shards that
    # `model.safetensors.index.json` lists. Float weights load in *dtype*,
    # `F32`, `BF16` or `F16`, whatever the file holds, and the model computes
    # in it (see `Module#to(dtype)`). When the configuration ties the head to
    # the embeddings, a head in the file, as Qwen3-0.6B's has, is not read.
    #
    # ```
    # model = Llama.load("models/smollm2-135m-instruct", dtype: DType::BF16) # as stored, half of F32's memory
    # ```
    def self.load(path : String, device : Device = CPU.default, dtype : DType = DType::F32) : Llama
      return load(GGUF.open(path), device, dtype) if path.ends_with?(".gguf")
      config = Config.from_json(File.read(File.join(path, "config.json")))
      weights = %w[model.safetensors model.safetensors.index.json].map { |file| File.join(path, file) }
      new(config, Builder.new(device: device, init: Init.placeholder))
        .load(weights.find(weights.first) { |file| File.exists?(file) }, transposed: TRANSPOSED, dtype: dtype,
          ignore: config.tied ? /^lm_head\.weight$/ : nil)
        .tap(&.merge_projections)
    end

    # Returns the model in *file*, a GGUF file, with its weights on *device*.
    #
    # 1. Reads the configuration from the metadata.
    # 2. Reads each parameter's tensor by its GGUF name, raising for a missing
    #    one or for any tensor left over, and converts float tensors to *dtype*.
    # 3. Undoes llama.cpp's reordering of each head's query and key rows,
    #    which pairs features `(2i, 2i + 1)` for its own rotary embeddings,
    #    back to Hugging Face's `(i, i + width/2)`. Qwen3's files keep Hugging
    #    Face's order.
    # 4. Transposes each float `Linear` weight, stored `[outputs, inputs]`, into
    #    tensomite's `[inputs, outputs]`, as `Module.transposed` does. Quantised
    #    weights stay as they are stored, the layout `Linear` applies them in.
    def self.load(file : GGUF, device : Device = CPU.default, dtype : DType = DType::F32) : Llama
      config = config(file)
      reordered = file.metadata["general.architecture"].as_s != "qwen3"
      model = new(config, Builder.new(device: device, init: Init.placeholder))
      used = Set(String).new
      model.named_params.each do |name, param|
        key = gguf_name(name)
        raise Error.new("#{file.path} lacks #{key}") unless file.has_key?(key)
        used << key
        value = Module.converted(file[key, device], dtype)
        if TRANSPOSED.matches?(name)
          heads = name.ends_with?("q_proj.weight") ? config.heads : name.ends_with?("k_proj.weight") ? config.kv_heads : nil
          value = unpermute(value, heads) if heads && reordered
          value = Module.transposed(value) unless value.dtype.block?
        end
        expected = value.dtype.block? && TRANSPOSED.matches?(name) ? param.shape.reverse : param.shape
        raise ShapeError.new("#{key}: #{file.path} holds #{value.shape}, the model #{expected}") unless value.shape == expected
        param.value = value
      end
      extra = file.names.reject { |key| used.includes?(key) }
      raise Error.new("#{file.path} has #{extra.join(", ")}, which the model lacks") unless extra.empty?
      model.merge_projections
      model
    end

    # Joins, in every block, the projections that read the same input, so that
    # each block runs four products instead of seven (see `Linear.merge`). A
    # loaded model is already joined; a model whose weights are replaced, as in
    # training, runs its products separately until joined again.
    def merge_projections : self
      @model.layers.each(&.merge)
      self
    end

    # Quantises as `Module#quantize` does, then joins the projections again.
    def quantize(dtype : DType, embeddings : Bool = false, except : Regex? = nil) : self
      super
      merge_projections
    end

    # Returns *weight*, `[heads × head width, inputs]`, with each head's rows
    # reordered from llama.cpp's rotary layout, in which features `2i` and
    # `2i + 1` are paired, to Hugging Face's, in which `i` and `i + width/2` are.
    protected def self.unpermute(weight : Tensor, heads : Int32) : Tensor
      rows, inputs = weight.shape
      half = rows // heads // 2
      unless weight.dtype.block?
        return weight.reshape([heads, half, 2, inputs]).permute([0, 2, 1, 3]).reshape([rows, inputs])
      end
      order = [] of Int32
      heads.times { |head| 2.times { |pair| half.times { |i| order << head * 2 * half + 2 * i + pair } } }
      weight.take_rows(order)
    end

    # Returns a model of *config*'s sizes, its parts made by *build*.
    def initialize(@config : Config, build : Builder)
      @device = build.device
      @attention_form = build.attention_form
      @model = Body.new(config, build)
      @lm_head = build.linear(config.width, config.vocab, bias: false) unless config.tied
      @rope = RotaryEmbedding.new(config.head_width, config.context, config.rope_theta, device, config.rope_scaling)
    end

    # Returns lazy logits `[batch * length, vocab]` for *ids*, `[batch, length]`
    # token ids, each row its own sequence from position 0, without a cache.
    def forward(ids : Tensor) : Tensor
      batch, length = ids.shape
      if length > config.context
        raise ShapeError.new("#{length} positions exceed the context of #{config.context}")
      end
      x = Tensomite.scope("embedding") { @model.embed_tokens.call(ids).reshape([batch * length, config.width]) }
      mask = attention_form.composite? ? Tensor.causal_mask(length, length, device, dtype: compute_dtype).named("causal mask") : AttentionBand.new(length, form: attention_form)
      Tensomite.scope("layers") { @model.layers.each { |block| x = block.call(x, mask, rope) } }
      head(x)
    end

    # Returns the logits of *ids* after the positions in *cache*, unrealised, and
    # appends their keys and values to it; `#forward` advances it after realising.
    #
    # 1. Embeds the tokens.
    # 2. Runs each block: attention then MLP, each after an RMS norm and added
    #    back to the residual stream, with queries and keys rotated by position.
    # 3. Applies the final norm and projects onto the vocabulary.
    private def logits(ids : Array(Int32), cache : Cache, last : Bool = false) : Tensor
      count, past = ids.size, cache.length
      raise ShapeError.new("forward of no tokens") if count == 0
      if past + count > config.context
        raise ShapeError.new("#{past + count} positions exceed the context of #{config.context}")
      end
      x = Tensomite.scope("embedding") { @model.embed_tokens.call(Tensor.from(ids, [count], device).named("ids")) }
      mask = Tensor.causal_mask(count, past + count, device, dtype: compute_dtype).named("causal mask")
      Tensomite.scope("layers") do
        @model.layers.each_with_index { |block, layer| x = block.call(x, mask, rope, cache.layers[layer]) }
      end
      x = x.slice(0, count - 1, count) if last
      head(x)
    end

    # Returns the logits of several sequences' new positions, packed one after
    # another, each after the positions in its cache, as `#logits` does each.
    private def packed_logits(ids : Array(Array(Int32)), pasts : Array(Int32), pack : CausalSelfAttention::Pack,
                              cache : BatchCache, last : Bool) : Tensor
      total = ids.sum(&.size)
      x = Tensomite.scope("embedding") { @model.embed_tokens.call(Tensor.from(ids.flatten, [total], device).named("ids")) }
      angles = rope.angles(ids.zip(pasts).flat_map { |row_ids, past| Array.new(row_ids.size) { |i| past + i } })
      Tensomite.scope("layers") do
        @model.layers.each_with_index { |block, layer| x = block.call(x, pack, rope, angles, cache.layers[layer]) }
      end
      x = last_rows(x, ids) if last
      head(x)
    end

    # Returns the dtype the model computes in: its weights', after `#to(dtype)`,
    # or `F32` when they are quantised. Its logits are `F32` either way.
    def compute_dtype : DType
      table = @model.embed_tokens.weight.value.dtype
      table.block? ? DType::F32 : table
    end

    private def head(x : Tensor) : Tensor
      Tensomite.scope("head") do
        normed = @model.norm.call(x)
        if lm_head = @lm_head
          lm_head.call(normed, DType::F32)
        else
          normed.linear(@model.embed_tokens.weight.value, dtype: DType::F32)
        end
      end
    end
  end
end
