module Tensomite::Serve
  # Turns a chat into the token ids its model was trained to answer.
  #
  # There is one subclass per family of models, written in Crystal rather than
  # run from the Jinja template a model publishes. `.for` reads that template
  # only to tell which family it is and what its default system message says.
  #
  # Roles and contents are encoded as plain text, so text that looks like a
  # special token cannot end a message early or forge another.
  #
  # ```
  # template = Serve::ChatTemplate.for(source, tokenizer).not_nil!
  # ids = template.ids([Serve::Message.new("user", "What is a tensor?")])
  # model.generate(ids, 64, stop: template.end_tokens)
  # ```
  abstract class ChatTemplate
    # The families `.for` can return, for messages to people.
    KNOWN = "ChatML, Qwen3's or Mistral's"

    # The system message the published template adds to a chat without one, if any.
    getter default_system : String?

    # Returns the template for a model whose published Jinja template is
    # *source*, or nil when its family is not one of ours or *tokenizer* lacks
    # its special tokens. Without a *source*, a tokeniser with ChatML's tokens
    # gets ChatML.
    def self.for(source : String?, tokenizer : BPE) : ChatTemplate?
      if source && Qwen3.template?(source)
        Qwen3.new(tokenizer) if Qwen3.tokens?(tokenizer)
      elsif source.nil? || (source.includes?("<|im_start|>") && !source.includes?("<think>"))
        ChatML.new(tokenizer, source) if ChatML.tokens?(tokenizer)
      elsif source.includes?("'[INST]'") && source.includes?("'[SYSTEM_PROMPT]'")
        Mistral.new(tokenizer, source) if Mistral.tokens?(tokenizer)
      end
    end

    # Returns the token ids of *messages*, up to where the model's answer
    # begins. *system* comes first when they do not start with a system message
    # of their own. Without *thinking*, a model that thinks before it answers is
    # told not to; other families ignore it. Raises `RequestError` for a chat
    # the family does not allow.
    abstract def ids(messages : Array(Message), system : String? = default_system, thinking : Bool = true) : Array(Int32)

    # Returns the tokens that end an answer.
    abstract def end_tokens : Array(Int32)

    private def with_system(messages : Array(Message), system : String?) : Array(Message)
      raise RequestError.new("`messages` is empty") if messages.empty?
      return messages if system.nil? || messages.first.role == "system"
      [Message.new("system", system)] + messages
    end

    # ChatML, as SmolLM2 uses it: each message is
    # `<|im_start|>role\ncontent<|im_end|>\n`, and the answer follows
    # `<|im_start|>assistant\n`.
    class ChatML < ChatTemplate
      @start : Int32
      @stop : Int32

      # Returns true when *tokenizer* has ChatML's special tokens.
      def self.tokens?(tokenizer : BPE) : Bool
        {"<|im_start|>", "<|im_end|>"}.all? { |token| tokenizer.id?(token) }
      end

      # Returns the template with the default system message of *source*, if any.
      def initialize(@tokenizer : BPE, source : String? = nil)
        @start = @tokenizer.specials["<|im_start|>"]
        @stop = @tokenizer.specials["<|im_end|>"]
        @default_system = source.try(&.match(/'<\|im_start\|>system\n(.*?)<\|im_end\|>/m)).try(&.[1])
      end

      def ids(messages : Array(Message), system : String? = default_system, thinking : Bool = true) : Array(Int32)
        with_system(messages, system).flat_map { |message| message_ids(message) } + answer_ids
      end

      def end_tokens : Array(Int32)
        [@stop]
      end

      private def message_ids(message : Message) : Array(Int32)
        turn(plain("#{message.role}\n#{message.content}"))
      end

      private def turn(body : Array(Int32)) : Array(Int32)
        [@start] + body + [@stop] + plain("\n")
      end

      private def answer_ids : Array(Int32)
        [@start] + plain("assistant\n")
      end

      private def plain(text : String) : Array(Int32)
        @tokenizer.encode(text, special: false)
      end
    end

    # Qwen3's template: ChatML, for a model that writes its thoughts between
    # `<think>` and `</think>` before it answers.
    #
    # Thoughts in the assistant's messages before the user's last are left out,
    # since the model was trained not to see them; those after it are kept.
    # Without *thinking*, the answer starts after an empty pair of thoughts.
    class Qwen3 < ChatML
      @think : Int32
      @thought : Int32

      # Returns true when *source* is Qwen3's template, which leaves the model
      # to open its own thoughts, unlike Qwen3.5's.
      def self.template?(source : String) : Bool
        source.includes?("<|im_start|>") && source.includes?("last_query_index") &&
          source.includes?(%q('<think>\n\n</think>\n\n')) && !source.includes?(%q('<think>\n' ))
      end

      # Returns true when *tokenizer* has the template's special tokens.
      def self.tokens?(tokenizer : BPE) : Bool
        super && {"<think>", "</think>"}.all? { |token| tokenizer.id?(token) }
      end

      def initialize(tokenizer : BPE)
        super(tokenizer)
        @think = tokenizer.specials["<think>"]
        @thought = tokenizer.specials["</think>"]
      end

      def ids(messages : Array(Message), system : String? = default_system, thinking : Bool = true) : Array(Int32)
        messages = with_system(messages, system)
        asked = messages.rindex { |message| message.role == "user" && !tool_response?(message.content) } || messages.size - 1
        ids = messages.each_with_index.flat_map do |message, index|
          next message_ids(message) unless message.role == "assistant"
          assistant_ids(message.content, recent: index > asked, last: index == messages.size - 1)
        end.to_a + answer_ids
        thinking ? ids : ids + [@think] + plain("\n\n") + [@thought] + plain("\n\n")
      end

      private def tool_response?(content : String) : Bool
        content.starts_with?("<tool_response>") && content.ends_with?("</tool_response>")
      end

      # Returns the ids of an assistant's message. One after the user's last,
      # *recent*, keeps its thoughts, and when *last* has a place for them even
      # if there are none.
      private def assistant_ids(content : String, recent : Bool, last : Bool) : Array(Int32)
        thoughts = ""
        if content.includes?("</think>")
          parts = content.split("</think>")
          thoughts, content = parts.first.split("<think>").last.strip('\n'), parts.last.lstrip('\n')
        end
        if recent && (last || !thoughts.empty?)
          turn(plain("assistant\n") + [@think] + plain("\n#{thoughts}\n") + [@thought] + plain("\n\n#{content.lstrip('\n')}"))
        else
          turn(plain("assistant\n#{content}"))
        end
      end
    end

    # Mistral's template for its Tekken models, as Ministral 3 uses it: `<s>`,
    # then `[SYSTEM_PROMPT]…[/SYSTEM_PROMPT]` for a system message,
    # `[INST]…[/INST]` for a user's, and `…</s>` for an assistant's. The answer
    # follows the last `[/INST]`.
    #
    # Consecutive messages of a user or an assistant become one, a blank line
    # between them. A chat must end with a user or system message, no assistant
    # message may be empty, and no system message may follow an assistant's.
    class Mistral < ChatTemplate
      @specials : Hash(String, Int32)

      private TOKENS = {"<s>", "</s>", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[INST]", "[/INST]"}

      # Returns true when *tokenizer* has the template's special tokens.
      def self.tokens?(tokenizer : BPE) : Bool
        TOKENS.all? { |token| tokenizer.id?(token) }
      end

      # Returns the template with the default system message of *source*, if any,
      # in which `{today}` and `{yesterday}` stand for dates.
      def initialize(@tokenizer : BPE, source : String? = nil)
        @specials = @tokenizer.specials
        @default_system = source.try { |text| Mistral.default_system(text) }
      end

      # Returns the string *source* sets `default_system_message` to, with
      # `{today}` and `{yesterday}` where it joins in those variables, or nil.
      def self.default_system(source : String) : String?
        joined = source.gsub(/' ~ (today|yesterday) ~ '/) { "{#{$1}}" }
        literal = joined.match(/set default_system_message = '((?:[^'\\]|\\.)*)'/m).try(&.[1])
        return if literal.nil? || literal.empty?
        literal.gsub(/\\(.)/m) { $1 == "n" ? "\n" : $1 == "t" ? "\t" : $1 }
      end

      def ids(messages : Array(Message), system : String? = default_system, thinking : Bool = true) : Array(Int32)
        raise RequestError.new("a chat must end with a user message") if messages.last?.try(&.role) == "assistant"
        previous = nil
        turns = merge(with_system(messages, system))
        turns.reduce([@specials["<s>"]]) do |ids, turn|
          raise RequestError.new("a system message cannot follow an assistant's") if turn.role == "system" && previous == "assistant"
          previous = turn.role
          ids.concat(turn_ids(turn))
        end
      end

      def end_tokens : Array(Int32)
        [@specials["</s>"]]
      end

      private def turn_ids(turn : Message) : Array(Int32)
        content = @tokenizer.encode(turn.content, special: false)
        case turn.role
        when "system" then [@specials["[SYSTEM_PROMPT]"]] + content + [@specials["[/SYSTEM_PROMPT]"]]
        when "user"   then [@specials["[INST]"]] + content + [@specials["[/INST]"]]
        when "assistant"
          raise RequestError.new("an assistant message is empty") if turn.content.empty?
          content + [@specials["</s>"]]
        else raise RequestError.new("a message's role must be system, user or assistant, not #{turn.role}")
        end
      end

      # Returns *messages* with each run of a user's or an assistant's joined,
      # the empty ones left out.
      private def merge(messages : Array(Message)) : Array(Message)
        messages.chunk_while { |a, b| a.role == b.role && a.role != "system" }.map do |run|
          Message.new(run.first.role, run.map(&.content).reject(&.empty?).join("\n\n"))
        end.to_a
      end
    end
  end
end
