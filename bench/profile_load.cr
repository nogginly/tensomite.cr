# What bench/profile_decode.cr and bench/profile_decode_cuda.cr share: the
# command line, the model, and the workload.
require "json"

module ProfileBench
  PROMPT   = 64
  DECODE   = 32
  PREFILLS =  4

  USAGE = "usage: PATH [HEADS] [--prefill N | --prompt N] [--quantize TYPE | --dtype BF16|F16]: a GPT-2 model.safetensors (with its heads, " \
          "12 by default), a Llama-family or Gemma 4 directory or GGUF file, or a Muse Glimmer GGUF file"

  # Returns the model path, GPT-2's heads, the prefill length, if any, and the
  # block format to quantise to, if any.
  def self.arguments : {String, Int32, Int32?, Tensomite::DType?}
    path = ARGV[0]? || abort USAGE
    prefill = option("--prefill").try(&.to_i)
    quantize = option("--quantize").try { |name| Tensomite::DType.parse(name) }
    heads = ARGV[1]?.try { |arg| arg.starts_with?("--") ? nil : arg.to_i } || 12
    {path, heads, prefill, quantize}
  end

  # Returns the dtype to load the model in, from `--dtype`, `F32` by default.
  def self.dtype : Tensomite::DType
    dtype = option("--dtype").try { |name| Tensomite::DType.parse(name) } || Tensomite::DType::F32
    abort "--dtype is F32, BF16 or F16" unless dtype.float?
    abort "--quantize computes in F32; leave out --dtype" if option("--quantize") && !dtype.f32?
    dtype
  end

  # Returns the value given for option *name*, as `--name VALUE`, if any.
  def self.option(name : String) : String?
    ARGV.index(name).try { |i| ARGV[i + 1]? || abort "#{name} needs a value" }
  end

  # Loads the model at *path* on *device*, in `--dtype`, quantises its matrices
  # and embeddings to *quantize*, if not nil, and calls the caller's `profile`
  # with it, the device and *args*. *heads* are GPT-2's.
  macro profile_model(path, heads, device, quantize, *args)
    case ProfileBench.family({{ path }})
    {% for family, load in {"gpt2"   => "GPT2.load(#{path}, #{heads}, #{device}, ProfileBench.dtype)",
                            "gemma4" => "Gemma.load(#{path}, #{device}, ProfileBench.dtype)",
                            "muse"   => "MuseGlimmer.load(#{path}, #{device}, ProfileBench.dtype)",
                            "llama"  => "Llama.load(#{path}, #{device}, ProfileBench.dtype)"} %}
    when {{ family }}
      %model = Tensomite::{{ load.id }}
      {{ quantize }}.try { |dtype| %model.quantize(dtype, embeddings: true) }
      profile(%model, {{ device }}, {{ args.splat }})
    {% end %}
    end
  end

  # Returns the family of the model at *path*, from its GGUF metadata or its
  # directory's config.json: `gemma4`, `muse`, `llama` for any other it names, or `gpt2`
  # when neither says.
  def self.family(path : String) : String
    config = File.join(path, "config.json")
    name = if path.ends_with?(".gguf")
             Tensomite::GGUF.open(path).metadata["general.architecture"].as_s
           elsif File.exists?(config)
             JSON.parse(File.read(config))["model_type"]?.try(&.as_s?)
           end
    return "gpt2" if name.nil? || name == "gpt2"
    {"gemma4", "muse"}.find { |family| name.starts_with?(family) } || "llama"
  end

  # Runs the workload on *model* and returns its wall seconds, calling *watch*
  # with true when the measured part starts and false when it ends: *decode*
  # tokens after a fresh prompt of *prompt_length* tokens (fewer if the context
  # is short), or PREFILLS prefills of *prefill* tokens, each into an empty
  # cache, in the pieces `forward_last` cuts them into.
  def self.run(model : M, prefill : Int32?, prompt_length : Int32 = PROMPT, decode : Int32 = DECODE, &watch : Bool ->) : Float64 forall M
    vocab = model.config.vocab
    if prefill
      prompt = Array.new(prefill) { |i| (i * 37) % vocab }
      watch.call(true)
      start = Time.instant
      PREFILLS.times { model.forward_last(prompt, model.new_cache(prefill)) }
    else
      length = Math.min(prompt_length, model.config.context - decode)
      prompt = Array.new(length) { |i| (i * 37) % vocab }
      cache = model.new_cache(length + decode)
      model.forward_last(prompt, cache)
      watch.call(true)
      start = Time.instant
      decode.times { |i| model.forward([i], cache) }
    end
    (Time.instant - start).total_seconds.tap { watch.call(false) }
  end
end
