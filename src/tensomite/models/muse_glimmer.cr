module Tensomite
  # Muse Glimmer's text model, loaded from a GGUF file.
  #
  # ```
  # model = MuseGlimmer.load("models/muse-glimmer-1.5-30b-gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
  # logits = model.forward(ids, model.new_cache(4096)) # [ids.size, vocab]
  # ```
  #
  # In most layers each position sees only a window of the latest ones; in the
  # others it sees all before it, and those have no rotary embeddings. Give
  # `#new_cache` a capacity: the context is a million positions.
  #
  # It is a `Module` whose parts are named as in Hugging Face's weights file,
  # after `model.language_model.`, beside `lm_head`. The weights of a layer's four
  # norms are held as they multiply, where that file holds them less 1.
  class MuseGlimmer < Module
    # Sizes of the model. *kinds* is true for each windowed layer, whose
    # positions see *window* positions, themselves among them. *query_scale*
    # multiplies the normalised queries, and *logit_scale* the logits, which
    # *cap*, if any, then bounds. *eps* is that of every norm but those after
    # the attention and the MLP, which have *post_eps*.
    record Config,
      kinds : Array(Bool), heads : Int32, kv_heads : Int32, head_width : Int32, width : Int32, hidden : Int32,
      context : Int32, vocab : Int32, window : Int32, theta : Float64, query_scale : Float64, logit_scale : Float64,
      cap : Float64? = nil, eps : Float64 = 1e-5, post_eps : Float64 = 1e-8 do
      # Returns the number of layers.
      def layers : Int32
        kinds.size
      end
    end

    # Returns the configuration in the metadata of a GGUF file of architecture
    # `muse-glimmer`, and, for the queries' scale, in the weights of its query
    # and key norms.
    #
    # Raises `Error` for another architecture.
    def self.config(file : GGUF) : Config
      meta = file.metadata
      arch = meta["general.architecture"]?.try(&.as_s)
      raise Error.new("#{file.path} holds a #{arch} model, not a muse-glimmer one") unless arch == "muse-glimmer"
      key = ->(name : String) { meta["muse-glimmer.#{name}"]? || raise Error.new("#{file.path} lacks muse-glimmer.#{name}") }
      kinds = key.call("attention.sliding_window_pattern").as_a.map(&.as_bool)
      theta = meta["muse-glimmer.rope.freq_base_swa"]? || key.call("rope.freq_base")
      Config.new(
        kinds: kinds, heads: key.call("attention.head_count").as_i, kv_heads: key.call("attention.head_count_kv").as_i,
        head_width: key.call("attention.key_length").as_i, width: key.call("embedding_length").as_i,
        hidden: key.call("feed_forward_length").as_i, context: key.call("context_length").as_i,
        vocab: file.entries["token_embd.weight"].shape[0], window: key.call("attention.sliding_window").as_i,
        theta: theta.as_f, query_scale: query_scale(file, kinds.size), logit_scale: key.call("logit_scale").as_f,
        cap: meta["muse-glimmer.final_logit_softcapping"]?.try(&.as_f), eps: key.call("attention.layer_norm_rms_epsilon").as_f)
    end

    # Returns the number that every query norm's weight in *file* repeats,
    # raising when they differ or a key norm's is not 1.
    private def self.query_scale(file : GGUF, layers : Int32) : Float64
      queries, keys = {"q", "k"}.map do |part|
        (0...layers).flat_map { |layer| file["blk.#{layer}.attn_#{part}_norm.weight"].to_a(Float32) }.uniq!
      end
      raise Error.new("#{file.path}: its query and key norms' weights are not supported") unless queries.size == 1 && keys == [1]
      # The decimal the file's `F32` stands for, such as 3.87.
      queries.first.to_s.to_f
    end

    # The names of GGUF's tensors, by the names of this model's parameters,
    # within each layer and outside them.
    GGUF_LAYER = {
      "input_layernorm.weight"            => "attn_norm.weight",
      "post_attention_layernorm.weight"   => "post_attention_norm.weight",
      "pre_feedforward_layernorm.weight"  => "ffn_norm.weight",
      "post_feedforward_layernorm.weight" => "post_ffw_norm.weight",
      "self_attn.q_proj.weight"           => "attn_q.weight",
      "self_attn.k_proj.weight"           => "attn_k.weight",
      "self_attn.v_proj.weight"           => "attn_v.weight",
      "self_attn.gate_proj.weight"        => "attn_gate.weight",
      "self_attn.o_proj.weight"           => "attn_output.weight",
      "mlp.gate_proj.weight"              => "ffn_gate.weight",
      "mlp.up_proj.weight"                => "ffn_up.weight",
      "mlp.down_proj.weight"              => "ffn_down.weight",
    }
    GGUF_TOP = {"embed_tokens.weight" => "token_embd.weight", "norm.weight" => "output_norm.weight", "lm_head.weight" => "output.weight"}

    # Returns the GGUF name of parameter *name*.
    def self.gguf_name(name : String) : String
      match = name.match(/^layers\.(\d+)\.(.+)$/)
      match ? "blk.#{match[1]}.#{GGUF_LAYER[match[2]]}" : GGUF_TOP[name]
    end

    # A layer: gated attention, then a gated MLP, each between two RMS norms and
    # added back to the residual stream.
    class Block < Module
      @self_attn : GroupedQueryAttention

      def initialize(config : Config, build : Builder)
        @input_layernorm = build.rmsnorm(config.width, config.eps)
        scale = config.query_scale / Math.sqrt(config.head_width)
        @self_attn = build.grouped_attention(config.width, config.heads, config.kv_heads, config.head_width, bias: false,
          qk_norm_eps: config.eps, scale: scale, qk_norm_weights: false, gated: true)
        @post_attention_layernorm = build.rmsnorm(config.width, config.post_eps)
        @pre_feedforward_layernorm = build.rmsnorm(config.width, config.eps)
        @mlp = build.swiglu(config.width, config.hidden)
        @post_feedforward_layernorm = build.rmsnorm(config.width, config.post_eps)
      end

      def forward(x : Tensor, mask : Tensor | AttentionBand, rope : RotaryEmbedding?, cache : CausalSelfAttention::Cache? = nil) : Tensor
        around(x) { |normed| @self_attn.call(normed, mask, rope, cache) }
      end

      # The block over several sequences' new positions packed together, each
      # segment's attention on its own cache (see `GroupedQueryAttention#forward`).
      def forward(x : Tensor, pack : CausalSelfAttention::Pack, rope : RotaryEmbedding?, angles : RotaryEmbedding::Angles?,
                  cache : CausalSelfAttention::SharedCache) : Tensor
        around(x) { |normed| @self_attn.call(normed, pack, rope, angles, cache) }
      end

      private def around(x : Tensor, & : Tensor -> Tensor) : Tensor
        x = x + @post_attention_layernorm.call(yield @input_layernorm.call(x))
        x + @post_feedforward_layernorm.call(@mlp.call(@pre_feedforward_layernorm.call(x)))
      end

      # Joins the projections that read the same input (see `Linear.merge`).
      def merge : Nil
        @self_attn.merge
        @mlp.merge
      end
    end

    include Windowed

    # The cache `Generative` keeps: see `Generative::Cache`.
    alias Cache = Generative::Cache

    # Weights a GGUF file stores `[outputs, inputs]`: every `Linear`'s.
    TRANSPOSED = /_proj\.weight$|^lm_head\.weight$/

    getter config : Config
    getter device : Device
    # How an uncached `#forward` attends: see `Llama#attention_form`.
    property attention_form : AttentionForm
    # The rotary embeddings of the windowed layers.
    getter windowed_rope : RotaryEmbedding
    @embed_tokens : Embedding
    @layers : Array(Block)
    @norm : RMSNorm
    @lm_head : Linear

    # Returns the model in the GGUF file at *path*, with its weights on
    # *device*. Float weights load in *dtype*, whatever the file holds, and the
    # model computes in it; quantised ones stay so.
    def self.load(path : String, device : Device = CPU.default, dtype : DType = DType::F32) : MuseGlimmer
      load(GGUF.open(path), device, dtype)
    end

    # Returns the model in *file*, as above. The file holds each head's query and
    # key rows in llama.cpp's order for rotary embeddings, which this undoes (see
    # `Llama.load`).
    def self.load(file : GGUF, device : Device = CPU.default, dtype : DType = DType::F32) : MuseGlimmer
      model = new(config(file), Builder.new(device: device, init: Init.placeholder))
      model.read_gguf(file, dtype, TRANSPOSED, ->gguf_name(String), ignore: /\.attn_[qk]_norm\.weight$/) do |name, value|
        heads = name.ends_with?("q_proj.weight") ? model.config.heads : name.ends_with?("k_proj.weight") ? model.config.kv_heads : nil
        heads ? Llama.unpermute(value, heads) : value
      end
      model.merge_projections
    end

    # Returns a model of *config*'s sizes, its parts made by *build*.
    def initialize(@config : Config, build : Builder)
      @device = build.device
      @attention_form = build.attention_form
      @embed_tokens = build.embedding(config.vocab, config.width)
      @layers = config.kinds.map { Block.new(config, build) }
      @norm = build.rmsnorm(config.width, config.eps)
      @lm_head = build.linear(config.width, config.vocab, bias: false)
      @windowed_rope = RotaryEmbedding.new(config.head_width, config.context, config.theta, device)
    end

    # Global layers rotate nothing.
    def global_rope : RotaryEmbedding?
      nil
    end

    private def blocks : Array(Block)
      @layers
    end

    private def embed(ids : Tensor) : Tensor
      Tensomite.scope("embedding") { @embed_tokens.call(ids).rmsnorm(config.eps) }
    end

    private def head(x : Tensor) : Tensor
      Tensomite.scope("head") do
        logits = @lm_head.forward(@norm.call(x), dtype: DType::F32)
        cap = config.cap
        cap ? (logits * (config.logit_scale / cap)).tanh * cap : logits * config.logit_scale
      end
    end
  end
end
