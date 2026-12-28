require "json"

module Tensomite
  # Gemma 4's text model, loaded from a Hugging Face model directory (its
  # `config.json` and `model.safetensors`, whole or in shards) or from a GGUF
  # file. A file's vision and audio parts are not read.
  #
  # ```
  # model = Gemma.load("models/gemma-4-12b-it-gguf/gemma-4-12B-it-Q4_0.gguf")
  # logits = model.forward(ids, model.new_cache(4096)) # [ids.size, vocab]
  # ```
  #
  # Its layers are of two kinds: in some each position sees only a window of the
  # latest ones, and in the others all before it. The kinds differ in their
  # heads and rotary embeddings (see `Kind`). A cache keeps every position in
  # both.
  #
  # It is a `Module` whose parts are named as in Hugging Face's weights file,
  # after `model.` or `model.language_model.`. The head is the embeddings.
  class Gemma < Module
    # What one kind of layer has of its own: its heads' width, its key and value
    # heads, its rotary embeddings, of which the first *pairs* turn, and whether
    # its values are its keys' projection.
    record Kind, head_width : Int32, kv_heads : Int32, theta : Float64, pairs : Int32, shared_values : Bool = false

    # Sizes of the model. *kinds* is each layer's, *windowed* or *global*, true
    # for windowed. A windowed layer's position sees *window* positions, itself
    # among them. *cap*, if any, bounds the logits.
    record Config,
      kinds : Array(Bool), heads : Int32, width : Int32, hidden : Int32, context : Int32, vocab : Int32,
      window : Int32, windowed : Kind, global : Kind, eps : Float64 = 1e-6, cap : Float64? = nil do
      # Returns the number of layers.
      def layers : Int32
        kinds.size
      end

      # Returns the configuration in a Hugging Face `config.json`, whose text
      # model's is under `text_config` or at the top.
      #
      # Raises `Error` for a configuration this model would run wrongly, such as
      # one with experts, per-layer embeddings or shared caches.
      def self.from_json(json : String) : Config
        config = JSON.parse(json)
        config = config["text_config"]? || config
        refuse_unsupported(config)
        kv_heads, shared = config["num_key_value_heads"].as_i, config["attention_k_eq_v"]?.try(&.as_bool?) || false
        global_kv_heads = (config["num_global_key_value_heads"]?.try(&.as_i?) if shared) || kv_heads
        rope = config["rope_parameters"]
        new(
          kinds: config["layer_types"].as_a.map(&.==("sliding_attention")), heads: config["num_attention_heads"].as_i,
          width: config["hidden_size"].as_i, hidden: config["intermediate_size"].as_i,
          context: config["max_position_embeddings"].as_i, vocab: config["vocab_size"].as_i, window: config["sliding_window"].as_i,
          windowed: kind(rope["sliding_attention"], config["head_dim"].as_i, kv_heads, false),
          global: kind(rope["full_attention"], config["global_head_dim"].as_i, global_kv_heads, shared),
          eps: config["rms_norm_eps"].as_f, cap: config["final_logit_softcapping"]?.try { |cap| cap.as_f? || cap.as_i?.try(&.to_f) })
      end

      # Raises `Error` if *config* asks for a part this model lacks.
      private def self.refuse_unsupported(config : JSON::Any) : Nil
        %w[attention_bias enable_moe_block use_double_wide_mlp].each do |flag|
          raise Error.new("#{flag} is not supported") if config[flag]?.try(&.as_bool?)
        end
        %w[hidden_size_per_layer_input num_kv_shared_layers].each do |size|
          raise Error.new("#{size} is not supported") unless (config[size]?.try(&.as_i?) || 0) == 0
        end
        raise Error.new("bidirectional attention is not supported") if config["use_bidirectional_attention"]?.try(&.as_s?) == "all"
        raise Error.new("a head apart from the embeddings is not supported") if config["tie_word_embeddings"]?.try(&.as_bool?) == false
        raise Error.new("per_layer_config is not supported") if config["per_layer_config"]?.try(&.as_h?)
        activation = config["hidden_activation"].as_s
        raise Error.new("hidden_activation #{activation} is not supported") unless activation == "gelu_pytorch_tanh"
      end

      # Returns the kind of layer whose rotary embeddings *rope* describes.
      private def self.kind(rope : JSON::Any, head_width : Int32, kv_heads : Int32, shared : Bool) : Kind
        type = rope["rope_type"].as_s
        factor = rope["factor"]?.try { |value| value.as_f? || value.as_i.to_f } || 1.0
        raise Error.new("rope_type #{type} is not supported") unless type.in?("default", "proportional") && factor == 1
        turning = type == "proportional" ? rope["partial_rotary_factor"]?.try { |value| value.as_f? || value.as_i.to_f } || 1.0 : 1.0
        theta = rope["rope_theta"].as_f? || rope["rope_theta"].as_i.to_f
        Kind.new(head_width, kv_heads, theta, (turning * head_width / 2).to_i, shared)
      end
    end

    # Returns the configuration in the metadata of a GGUF file of architecture
    # `gemma4`.
    #
    # Raises `Error` for another architecture, and for parts this model lacks.
    def self.config(file : GGUF) : Config
      meta = file.metadata
      arch = meta["general.architecture"]?.try(&.as_s)
      raise Error.new("#{file.path} holds a #{arch} model, not a gemma4 one") unless arch == "gemma4"
      key = ->(name : String) { meta["gemma4.#{name}"]? || raise Error.new("#{file.path} lacks gemma4.#{name}") }
      %w[embedding_length_per_layer_input attention.shared_kv_layers expert_count].each do |name|
        raise Error.new("#{file.path}: #{name} is not supported") unless (meta["gemma4.#{name}"]?.try(&.as_i) || 0) == 0
      end
      kinds = key.call("attention.sliding_window_pattern").as_a.map(&.as_bool)
      kv_heads = key.call("attention.head_count_kv")
      kv_heads = kv_heads.as_a?.try(&.map(&.as_i)) || Array.new(kinds.size, kv_heads.as_i)
      layer = {true, false}.map { |windowed| kinds.index(windowed) || raise Error.new("#{file.path} has layers of one kind only") }
      Config.new(
        kinds: kinds, heads: key.call("attention.head_count").as_i,
        width: key.call("embedding_length").as_i, hidden: key.call("feed_forward_length").as_i,
        context: key.call("context_length").as_i, vocab: file.entries["token_embd.weight"].shape[0],
        window: key.call("attention.sliding_window").as_i,
        windowed: Kind.new(key.call("attention.key_length_swa").as_i, kv_heads[layer[0]], key.call("rope.freq_base_swa").as_f,
          key.call("attention.key_length_swa").as_i // 2),
        global: Kind.new(key.call("attention.key_length").as_i, kv_heads[layer[1]], key.call("rope.freq_base").as_f,
          turning_pairs(file), !file.has_key?("blk.#{layer[1]}.attn_v.weight")),
        eps: key.call("attention.layer_norm_rms_epsilon").as_f, cap: meta["gemma4.final_logit_softcapping"]?.try(&.as_f))
    end

    # Returns how many pairs turn in the global layers of *file*: those whose
    # frequency `rope_freqs.weight` divides by 1. It divides the others' by a
    # number so great that they stand still.
    private def self.turning_pairs(file : GGUF) : Int32
      divisors = file["rope_freqs.weight"].to_a(Float32)
      pairs = divisors.index(&.!=(1)) || divisors.size
      raise Error.new("#{file.path}: its rope_freqs.weight is not supported") unless divisors.skip(pairs).all?(&.>=(1e30_f32))
      pairs
    end

    # The names of GGUF's tensors, by the names of this model's parameters,
    # within each layer and outside them.
    GGUF_LAYER = {
      "input_layernorm.weight"            => "attn_norm.weight",
      "post_attention_layernorm.weight"   => "post_attention_norm.weight",
      "pre_feedforward_layernorm.weight"  => "ffn_norm.weight",
      "post_feedforward_layernorm.weight" => "post_ffw_norm.weight",
      "layer_scalar"                      => "layer_output_scale.weight",
      "self_attn.q_proj.weight"           => "attn_q.weight",
      "self_attn.k_proj.weight"           => "attn_k.weight",
      "self_attn.v_proj.weight"           => "attn_v.weight",
      "self_attn.o_proj.weight"           => "attn_output.weight",
      "self_attn.q_norm.weight"           => "attn_q_norm.weight",
      "self_attn.k_norm.weight"           => "attn_k_norm.weight",
      "mlp.gate_proj.weight"              => "ffn_gate.weight",
      "mlp.up_proj.weight"                => "ffn_up.weight",
      "mlp.down_proj.weight"              => "ffn_down.weight",
    }
    GGUF_TOP = {"embed_tokens.weight" => "token_embd.weight", "norm.weight" => "output_norm.weight"}

    # Returns the GGUF name of parameter *name*.
    def self.gguf_name(name : String) : String
      match = name.match(/^layers\.(\d+)\.(.+)$/)
      match ? "blk.#{match[1]}.#{GGUF_LAYER[match[2]]}" : GGUF_TOP[name]
    end

    # A layer: attention, then an MLP, each between two RMS norms and added back
    # to the residual stream, and all of it multiplied by a learned number.
    class Block < Module
      def initialize(config : Config, kind : Kind, build : Builder)
        @input_layernorm = build.rmsnorm(config.width, config.eps)
        @self_attn = build.grouped_attention(config.width, config.heads, kind.kv_heads, kind.head_width, bias: false,
          qk_norm_eps: config.eps, v_norm_eps: config.eps, scale: 1.0, shared_values: kind.shared_values)
        @post_attention_layernorm = build.rmsnorm(config.width, config.eps)
        @pre_feedforward_layernorm = build.rmsnorm(config.width, config.eps)
        @mlp = build.geglu(config.width, config.hidden)
        @post_feedforward_layernorm = build.rmsnorm(config.width, config.eps)
        @layer_scalar = build.parameter([1], Init.constant(1), decay: false)
      end

      def forward(x : Tensor, mask : Tensor | AttentionBand, rope : RotaryEmbedding, cache : CausalSelfAttention::Cache? = nil) : Tensor
        around(x) { |normed| @self_attn.call(normed, mask, rope, cache) }
      end

      # The block over several sequences' new positions packed together, each
      # segment's attention on its own cache (see `GroupedQueryAttention#forward`).
      def forward(x : Tensor, pack : CausalSelfAttention::Pack, rope : RotaryEmbedding, angles : RotaryEmbedding::Angles,
                  cache : CausalSelfAttention::SharedCache) : Tensor
        around(x) { |normed| @self_attn.call(normed, pack, rope, angles, cache) }
      end

      private def around(x : Tensor, & : Tensor -> Tensor) : Tensor
        x = x + @post_attention_layernorm.call(yield @input_layernorm.call(x))
        x = x + @post_feedforward_layernorm.call(@mlp.call(@pre_feedforward_layernorm.call(x)))
        x * @layer_scalar.value
      end

      # Joins the projections that read the same input (see `Linear.merge`).
      def merge : Nil
        @self_attn.merge
        @mlp.merge
      end
    end

    include Generative

    # The cache `Generative` keeps: see `Generative::Cache`.
    alias Cache = Generative::Cache

    # Weights stored transposed in Hugging Face's file: every `Linear`'s.
    TRANSPOSED = /_proj\.weight$/

    # Tensors of a Hugging Face file that are not the text model's.
    OTHER_PARTS = /^model\.(vision|audio|embed_vision|embed_audio)/

    getter config : Config
    getter device : Device
    # How an uncached `#forward` attends: see `Llama#attention_form`.
    property attention_form : AttentionForm
    # The rotary embeddings of each kind of layer.
    getter windowed_rope : RotaryEmbedding
    getter global_rope : RotaryEmbedding
    @embed_tokens : Embedding
    @layers : Array(Block)
    @norm : RMSNorm

    # Returns the model at *path*, with its weights on *device*: a GGUF file
    # when *path* ends in `.gguf`, else a Hugging Face directory. Float weights
    # load in *dtype*, whatever the file holds, and the model computes in it.
    def self.load(path : String, device : Device = CPU.default, dtype : DType = DType::F32) : Gemma
      return load(GGUF.open(path), device, dtype) if path.ends_with?(".gguf")
      config = Config.from_json(File.read(File.join(path, "config.json")))
      weights = %w[model.safetensors model.safetensors.index.json].map { |name| File.join(path, name) }
      file = SafeTensors.open(weights.find(weights.first) { |name| File.exists?(name) })
      prefix = file.names.any?(&.starts_with?("model.language_model.")) ? "model.language_model." : "model."
      new(config, Builder.new(device: device, init: Init.placeholder))
        .load(file, prefix: prefix, transposed: TRANSPOSED, dtype: dtype, ignore: OTHER_PARTS)
        .tap(&.merge_projections)
    end

    # Returns the model in *file*, a GGUF file, with its weights on *device*
    # (see `Generative#read_gguf`).
    def self.load(file : GGUF, device : Device = CPU.default, dtype : DType = DType::F32) : Gemma
      model = new(config(file), Builder.new(device: device, init: Init.placeholder))
      model.read_gguf(file, dtype, TRANSPOSED, ->gguf_name(String), ignore: /^rope_freqs\.weight$/) { |_, value| value }
      model.merge_projections
    end

    # Joins, in every layer, the projections that read the same input: see
    # `Llama#merge_projections`.
    def merge_projections : self
      @layers.each(&.merge)
      self
    end

    # Quantises as `Module#quantize` does, then joins the projections again.
    def quantize(dtype : DType, embeddings : Bool = false, except : Regex? = nil) : self
      super
      merge_projections
    end

    # Returns a model of *config*'s sizes, its parts made by *build*.
    def initialize(@config : Config, build : Builder)
      @device = build.device
      @attention_form = build.attention_form
      @embed_tokens = build.embedding(config.vocab, config.width)
      @layers = config.kinds.map { |windowed| Block.new(config, windowed ? config.windowed : config.global, build) }
      @norm = build.rmsnorm(config.width, config.eps)
      @windowed_rope, @global_rope = {config.windowed, config.global}.map do |kind|
        RotaryEmbedding.new(kind.head_width, config.context, kind.theta, device, pairs: kind.pairs)
      end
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
    # 1. Embeds the tokens, and scales them by √width.
    # 2. Runs each layer, with the mask and the rotary embeddings of its kind.
    # 3. Applies the final norm, projects onto the vocabulary, and caps the
    #    logits.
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
      near, near_angles, angles = pack.windowed(config.window - 1), windowed_rope.angles(positions), global_rope.angles(positions)
      x = through(embed(Tensor.from(ids.flatten, [positions.size], device).named("ids"))) do |block, x, windowed, layer|
        held = cache.layers[layer]
        windowed ? block.call(x, near, windowed_rope, near_angles, held) : block.call(x, pack, global_rope, angles, held)
      end
      head(last ? last_rows(x, ids) : x)
    end

    # Returns *x* after every layer, each run by the block, which is given the
    # layer, its input, whether it is windowed, and its index.
    private def through(x : Tensor, & : Block, Tensor, Bool, Int32 -> Tensor) : Tensor
      Tensomite.scope("layers") do
        @layers.each_with_index { |block, layer| x = yield block, x, config.kinds[layer], layer }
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

    private def embed(ids : Tensor) : Tensor
      Tensomite.scope("embedding") { @embed_tokens.call(ids) * Math.sqrt(config.width) }
    end

    private def head(x : Tensor) : Tensor
      Tensomite.scope("head") do
        logits = @norm.call(x).linear(@embed_tokens.weight.value, dtype: DType::F32)
        cap = config.cap
        cap ? (logits / cap).tanh * cap : logits
      end
    end
  end
end
