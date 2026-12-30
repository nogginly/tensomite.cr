require "json"
require "../tensomite"
require "./serve/chat_template"

module Tensomite
  # Runs a model for people to write to: completions and chats, streamed as text.
  # Opt in with `require "tensomite/serve"`; HTTP is left to the app, as in
  # `apps/server`.
  #
  # ```
  # require "tensomite/serve"
  #
  # engine = Tensomite::Serve::Engine.load("models/smollm2-135m-instruct")
  # question = [Tensomite::Serve::Message.new("user", "What is a tensor?")]
  # engine.complete(Tensomite::Serve::Request.new("", max_tokens: 64, messages: question)) { |text| print text }
  # ```
  module Serve
    # A request a client may get wrong, such as an empty prompt; `apps/server`
    # answers it with status 400.
    class RequestError < Exception
    end

    # What a model that cannot chat answers.
    NO_TEMPLATE = "this model has no chat template of a kind known here (#{ChatTemplate::KNOWN}), so it cannot chat"

    # One message of a chat: who wrote it (`system`, `user` or `assistant`) and its text.
    record Message, role : String, content : String

    # What a completion asks for, with OpenAI's defaults where it has them. With
    # *messages*, it is a chat, and *prompt* is ignored; *thinking* says whether
    # the model should think before it answers, and nil leaves it to the default of
    # its chat template.
    record Request,
      prompt : String,
      max_tokens : Int32 = 16,
      temperature : Float64 = 1.0,
      top_k : Int32 = 0,
      stop : Array(String) = [] of String,
      seed : Int32 = 0,
      messages : Array(Message)? = nil,
      top_p : Float64 = 1.0,
      min_p : Float64 = 0.0,
      thinking : Bool? = nil

    # A finished completion: its text, the tokens it read and wrote, and why it
    # ended, `"stop"` for the end-of-text token or a stop string and `"length"` for
    # the token limit or the end of the context.
    record Completion,
      text : String,
      prompt_tokens : Int32,
      completion_tokens : Int32,
      finish_reason : String

    # A model as the engine runs it: its context, and sessions that each run one
    # sequence through a cache of their own.
    abstract class Decoder
      abstract def context : Int32

      # Returns a function that runs the next ids of a new sequence, with room for
      # *capacity* positions, and returns the logits of the last of them, `[1, vocab]`.
      abstract def session(capacity : Int32) : Proc(Array(Int32), Tensor)
    end

    # A `Decoder` for a model with `config.context`, `new_cache(capacity)` and
    # `forward_last(ids, cache)`, as every `Generative` one has.
    class ModelDecoder(M) < Decoder
      def initialize(@model : M)
      end

      def context : Int32
        @model.config.context
      end

      def session(capacity : Int32) : Proc(Array(Int32), Tensor)
        cache = @model.new_cache(capacity)
        ->(ids : Array(Int32)) { @model.forward_last(ids, cache) }
      end
    end

    # Runs completions on one GPT-2, Llama-family, Gemma 4 or Muse Glimmer model, one
    # request at a time, and chats with a model whose template is of a family `ChatTemplate` has.
    #
    # ```
    # engine = Serve::Engine.load("models/gpt2", heads: 12)
    # engine.complete(Serve::Request.new("Once upon a time", max_tokens: 20)) { |text| print text }
    # ```
    class Engine
      # The model's name, as completions report it.
      getter name : String

      # The system message a chat starts with when it has none of its own, by
      # default the chat template's. `{today}` and `{yesterday}` in it become
      # the local dates of each request, as `2026-12-26`.
      property system : String?

      # How a chat becomes tokens, or nil for a model that cannot chat.
      getter template : ChatTemplate?

      @end_tokens : Array(Int32)
      @suppressed : Array(Int32)

      # Returns an engine running *model*. Generation ends at any of *end_tokens*,
      # by default whichever of `<|endoftext|>` and `<|im_end|>` the tokeniser
      # has, and at the template's own. A completion's prompt starts with
      # *begin_token*, if any, for a model trained to expect one. The model never
      # writes a token of *suppressed*.
      def initialize(model : M, @tokenizer : BPE, @name : String, end_tokens : Array(Int32)? = nil, system : String? = nil,
                     @template : ChatTemplate? = ChatTemplate.for(nil, tokenizer), @begin_token : Int32? = nil, @suppressed : Array(Int32) = [] of Int32) forall M
        @decoder = ModelDecoder(M).new(model).as(Decoder)
        @system = system || @template.try(&.default_system)
        ends = end_tokens || ["<|endoftext|>", "<|im_end|>"].compact_map { |token| tokenizer.id?(token) }
        @end_tokens = ends | (@template.try(&.end_tokens) || [] of Int32)
        @lock = Mutex.new
      end

      # Returns an engine for the model in *dir*, named after the directory.
      #
      # A directory whose `config.json` has `model_type` `llama` or `qwen3` holds a
      # Llama-family model, and one with `gemma4` or a kind of it a Gemma 4, with
      # `model.safetensors`, whole or in shards, and `tokenizer.json`; generation
      # also ends at its `eos_token_id`, never writes the `suppress_tokens` of its
      # `generation_config.json`, and chats follow its chat template, in
      # `chat_template.jinja` or `tokenizer_config.json`. Otherwise it holds a
      # GPT-2, with `model.gguf`, as `finetune --quantize` exports one, or else
      # `model.safetensors`; its tokeniser is `tokenizer.json`, with its special
      # tokens, when it has one, and otherwise `vocab.json` and `merges.txt`;
      # generation also ends at `eos_token_id` in `config.json`, if any; and its
      # attention *heads* are, unless given, `n_head` in `config.json`, or 12.
      def self.load(dir : String, heads : Int32? = nil, device : Device = CPU.default) : Engine
        return load_gguf(dir, device) if dir.ends_with?(".gguf")
        name = File.basename(File.expand_path(dir))
        type = Serve.model_type(dir)
        return published(Llama.load(dir, device), dir, name) if type.in?("llama", "qwen3")
        return published(Gemma.load(dir, device), dir, name, begins: "<bos>") if type.try(&.starts_with?("gemma4"))
        raise Error.new("#{dir}: Muse Glimmer loads from a GGUF file only") if type.try(&.starts_with?("muse_glimmer"))
        heads ||= Serve.configured_heads(dir) || 12
        weights = %w[model.gguf model.safetensors].map { |file| File.join(dir, file) }.find { |path| File.exists?(path) }
        model = GPT2.load(weights || File.join(dir, "model.safetensors"), heads: heads, device: device)
        json = File.join(dir, "tokenizer.json")
        tokenizer = File.exists?(json) ? BPE.from_json(json) : BPE.from_files(File.join(dir, "vocab.json"), File.join(dir, "merges.txt"))
        ends = ["<|endoftext|>", "<|im_end|>"].compact_map { |token| tokenizer.id?(token) } | Serve.configured_eos(dir)
        new(model, tokenizer, name, ends)
      end

      # Returns an engine for *model*, with the tokeniser, end tokens and chat
      # template published beside it in *dir*.
      private def self.published(model, dir : String, name : String, begins : String? = nil) : Engine
        tokenizer = BPE.from_json(File.join(dir, "tokenizer.json"))
        ends = ["<|endoftext|>", "<|im_end|>"].compact_map { |token| tokenizer.id?(token) } | Serve.configured_eos(dir)
        new(model, tokenizer, name, ends, template: ChatTemplate.for(Serve.chat_template(dir), tokenizer),
          begin_token: begins.try { |token| tokenizer.id?(token) }, suppressed: Serve.configured_suppressed(dir))
      end

      # Returns an engine for the Llama-family, Gemma 4 or Muse Glimmer model in the
      # GGUF file at *path*, named after the file, with the tokeniser, the begin and end tokens,
      # those never to write, and the chat template its metadata holds.
      def self.load_gguf(path : String, device : Device = CPU.default) : Engine
        file = GGUF.open(path)
        case file.metadata["general.architecture"]?.try(&.as_s)
        when "gemma4"       then described(Gemma.load(file, device), file)
        when "muse-glimmer" then described(MuseGlimmer.load(file, device), file)
        else                     described(Llama.load(file, device), file)
        end
      end

      # Returns an engine for *model*, with what the metadata of its *file* says.
      private def self.described(model, file : GGUF) : Engine
        tokenizer = BPE.from_gguf(file)
        ends = ["<|endoftext|>", "<|im_end|>"].compact_map { |token| tokenizer.id?(token) }
        file.metadata["tokenizer.ggml.eos_token_id"]?.try { |eos| ends |= [eos.as_i] }
        template = ChatTemplate.for(file.metadata["tokenizer.chat_template"]?.try(&.as_s), tokenizer)
        starts = file.metadata["tokenizer.ggml.add_bos_token"]?.try(&.raw) == true
        start = file.metadata["tokenizer.ggml.bos_token_id"]?.try(&.as_i) if starts
        suppressed = file.metadata["tokenizer.ggml.suppress_tokens"]?.try(&.as_a.map(&.as_i)) || [] of Int32
        new(model, tokenizer, File.basename(file.path, ".gguf"), ends, template: template, begin_token: start, suppressed: suppressed)
      end

      # Returns true when the model has a chat template the engine knows.
      def chat? : Bool
        !@template.nil?
      end

      # Returns the token ids of *messages* in the model's chat template, with
      # `#system` first when they do not start with a system message, its dates
      # those of *now*, and *thinking* first, not, or as its template has it (see
      # `ChatTemplate#ids`).
      # Raises `RequestError` for a model that cannot chat, or a chat its
      # template does not allow.
      def chat_ids(messages : Array(Message), now : Time = Time.local, thinking : Bool? = nil) : Array(Int32)
        template = @template || raise RequestError.new(Serve::NO_TEMPLATE)
        system = @system.try do |text|
          text.gsub("{today}", now.to_s("%F")).gsub("{yesterday}", now.shift(days: -1).to_s("%F"))
        end
        template.ids(messages, system, thinking, now)
      end

      # Returns the token ids *request* starts from, its chat's or its prompt's.
      # Raises `RequestError` when there are none, or no room after them.
      private def prompt_ids(request : Request) : Array(Int32)
        ids = request.messages.try { |messages| chat_ids(messages, thinking: request.thinking) } || completion_ids(request.prompt)
        raise RequestError.new("the prompt is empty") if ids.empty?
        context = @decoder.context
        raise RequestError.new("the prompt's #{ids.size} tokens leave no room in the context of #{context}") if ids.size >= context
        ids
      end

      private def completion_ids(text : String) : Array(Int32)
        ids = @tokenizer.encode(text)
        start = @begin_token
        start.nil? || ids.empty? || ids.first == start ? ids : [start] + ids
      end

      # Runs *request* and returns its completion, yielding its text as it is
      # written, in pieces whose concatenation is the completion's text. A request
      # waits for any other to finish.
      #
      # Text is yielded only up to the last whole character, and held back while it
      # could still be the start of a stop string. Raises `RequestError` for an
      # empty prompt or one that fills the context.
      def complete(request : Request, & : String ->) : Completion
        @lock.synchronize { run(request) { |text| yield text } }
      end

      # :ditto:
      def complete(request : Request) : Completion
        complete(request) { }
      end

      # 1. Prefills the prompt, then decodes a token at a time, up to the token limit
      #    or the end of the context.
      # 2. Keeps the bytes written so far, as the template's reader has them in a
      #    chat, of which the text is the longest whole
      #    UTF-8 prefix, and ends at the first stop string in it.
      # 3. Yields the text not yet yielded, less the tail that could begin a stop
      #    string.
      private def run(request : Request, & : String ->) : Completion
        prompt = prompt_ids(request)
        limit = Math.min(request.max_tokens, @decoder.context - prompt.size)
        sampler = Sampler.new(temperature: request.temperature, top_k: request.top_k, seed: request.seed,
          top_p: request.top_p, min_p: request.min_p)
        held = request.stop.max_of?(&.size).try { |size| size - 1 } || 0
        forward = @decoder.session(prompt.size + limit)
        logits = forward.call(prompt)
        reader = @template.try(&.reader) if request.messages
        bytes = IO::Memory.new
        text, sent, count, reason, cut_at_stop = "", 0, 0, "length", false
        while count < limit
          scores = logits.to_a(Float32)
          @suppressed.each { |id| scores[id] = -Float32::INFINITY }
          token = sampler.pick(scores)
          if @end_tokens.includes?(token)
            reason = "stop"
            break
          end
          count += 1
          bytes.write(reader ? reader.read(token) : @tokenizer.decode_bytes({token}))
          text = Serve.whole_characters(bytes.to_slice)
          if cut = Serve.first_stop(text, request.stop)
            text, reason, cut_at_stop = text[0, cut], "stop", true
            break
          end
          ready = Math.max(sent, text.size - held)
          yield text[sent...ready] if ready > sent
          sent = ready
          logits = forward.call([token]) if count < limit
        end
        # A character cut by the end of the completion becomes U+FFFD.
        text = String.new(bytes.to_slice).scrub unless cut_at_stop
        yield text[sent..] if text.size > sent
        Completion.new(text, prompt.size, count, reason)
      end
    end

    # Returns `n_head` from *dir*'s `config.json`, or `nil` when it has none.
    def self.configured_heads(dir : String) : Int32?
      config(dir).try(&.["n_head"]?).try(&.as_i?)
    end

    # Returns `model_type` from *dir*'s `config.json`, or `nil` when it has none.
    def self.model_type(dir : String) : String?
      config(dir).try(&.["model_type"]?).try(&.as_s?)
    end

    # Returns the ids of `eos_token_id` in *dir*'s `config.json`, one or several.
    def self.configured_eos(dir : String) : Array(Int32)
      case eos = config(dir).try(&.["eos_token_id"]?)
      when Nil then [] of Int32
      else          eos.as_a?.try(&.map(&.as_i)) || eos.as_i?.try { |id| [id] } || [] of Int32
      end
    end

    # Returns the `suppress_tokens` of *dir*'s `generation_config.json`, tokens the
    # model must never write; none without one.
    def self.configured_suppressed(dir : String) : Array(Int32)
      config(dir, "generation_config.json").try(&.["suppress_tokens"]?).try(&.as_a?).try(&.map(&.as_i)) || [] of Int32
    end

    # Returns the chat template *dir* publishes, the text of its
    # `chat_template.jinja` or else `chat_template` in its
    # `tokenizer_config.json`, or nil when it has neither.
    def self.chat_template(dir : String) : String?
      file, config = File.join(dir, "chat_template.jinja"), File.join(dir, "tokenizer_config.json")
      return File.read(file) if File.exists?(file)
      JSON.parse(File.read(config))["chat_template"]?.try(&.as_s?) if File.exists?(config)
    end

    private def self.config(dir : String, file : String = "config.json") : JSON::Any?
      path = File.join(dir, file)
      JSON.parse(File.read(path)) if File.exists?(path)
    end

    # Returns the longest prefix of *bytes* that ends on a whole UTF-8 character, as
    # text.
    def self.whole_characters(bytes : Bytes) : String
      (0..Math.min(3, bytes.size)).each do |cut|
        text = String.new(bytes[0, bytes.size - cut])
        return text if text.valid_encoding?
      end
      String.new(bytes).scrub
    end

    # Returns where the first of *stops* begins in *text*, or `nil` if none does.
    def self.first_stop(text : String, stops : Array(String)) : Int32?
      stops.compact_map { |stop| text.index(stop) unless stop.empty? }.min?
    end
  end
end
