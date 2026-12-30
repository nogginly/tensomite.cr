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
    KNOWN = "ChatML, Qwen3's, Gemma 4's, Muse Glimmer's or Mistral's"

    # The system message the published template adds to a chat without one, if any.
    getter default_system : String?

    # Returns the template for a model whose published Jinja template is
    # *source*, or nil when its family is not one of ours or *tokenizer* lacks
    # its special tokens. Without a *source*, a tokeniser with ChatML's tokens
    # gets ChatML.
    def self.for(source : String?, tokenizer : BPE) : ChatTemplate?
      if source.nil? || ChatML.template?(source)
        ChatML.new(tokenizer, source) if ChatML.tokens?(tokenizer)
      elsif Qwen3.template?(source)
        Qwen3.new(tokenizer) if Qwen3.tokens?(tokenizer)
      elsif Gemma.template?(source)
        Gemma.new(tokenizer) if Gemma.tokens?(tokenizer)
      elsif MuseGlimmer.template?(source)
        MuseGlimmer.new(tokenizer, source) if MuseGlimmer.tokens?(tokenizer)
      elsif Mistral.template?(source)
        Mistral.new(tokenizer, source) if Mistral.tokens?(tokenizer)
      end
    end

    # Returns the token ids of *messages*, up to where the model's answer
    # begins. *system* comes first when they do not start with a system message
    # of their own. *thinking* says whether a model that can think before it
    # answers should, and nil leaves it to the family's default; families that
    # cannot ignore it. *now* gives the date to a family that tells its model.
    # Raises `RequestError` for a chat the family does not allow.
    abstract def ids(messages : Array(Message), system : String? = default_system, thinking : Bool? = nil, now : Time = Time.local) : Array(Int32)

    # Returns the tokens that end an answer.
    abstract def end_tokens : Array(Int32)

    # Returns a new reader of one answer, for a family whose model writes more
    # than text to show, or nil when its tokens' text is the answer.
    def reader : Reader?
      nil
    end

    # Turns the tokens of one answer, given in order, into the text to show.
    abstract class Reader
      # Returns the bytes that *token* adds to the text, perhaps none.
      abstract def read(token : Int32) : Bytes
    end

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

      # Returns true when *source* is ChatML for a model that does not think.
      def self.template?(source : String) : Bool
        source.includes?("<|im_start|>") && !source.includes?("<think>")
      end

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

      def ids(messages : Array(Message), system : String? = default_system, thinking : Bool? = nil, now : Time = Time.local) : Array(Int32)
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
    # It thinks unless *thinking* is false, when the answer starts after an empty
    # pair of thoughts.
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

      def ids(messages : Array(Message), system : String? = default_system, thinking : Bool? = nil, now : Time = Time.local) : Array(Int32)
        messages = with_system(messages, system)
        asked = messages.rindex { |message| message.role == "user" && !tool_response?(message.content) } || messages.size - 1
        ids = messages.each_with_index.flat_map do |message, index|
          next message_ids(message) unless message.role == "assistant"
          assistant_ids(message.content, recent: index > asked, last: index == messages.size - 1)
        end.to_a + answer_ids
        thinking != false ? ids : ids + [@think] + plain("\n\n") + [@thought] + plain("\n\n")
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

    # Gemma 4's template: `<bos>`, then each message as
    # `<|turn>role\ncontent<turn|>\n`, without the white space around its content
    # and with an assistant's role written `model`. The answer follows
    # `<|turn>model\n`.
    #
    # The model thinks only when *thinking* is true, which `<|think|>` at the head
    # of the first system message tells it, and writes its thoughts between
    # `<|channel>thought\n` and `<channel|>`. Otherwise the answer starts after an
    # empty pair of them. Thoughts in the assistant's messages are left out, and
    # its consecutive messages become one.
    class Gemma < ChatTemplate
      @specials : Hash(String, Int32)

      private TOKENS = {"<bos>", "<|turn>", "<turn|>", "<|think|>", "<|channel>", "<channel|>"}

      # Returns true when *source* is Gemma 4's template, with its empty pair of
      # thoughts.
      def self.template?(source : String) : Bool
        source.includes?(%q('<|turn>system\n')) && source.includes?(%q('<|think|>\n')) &&
          source.includes?(%q('<|channel>thought\n<channel|>'))
      end

      # Returns true when *tokenizer* has the template's special tokens.
      def self.tokens?(tokenizer : BPE) : Bool
        TOKENS.all? { |token| tokenizer.id?(token) }
      end

      def initialize(@tokenizer : BPE)
        @specials = @tokenizer.specials
      end

      # 1. Opens with a system turn if the chat has one or the model is to think.
      # 2. Writes each message as a turn, an assistant's consecutive ones as one.
      # 3. Opens the model's turn, past an empty pair of thoughts unless it is to
      #    think.
      def ids(messages : Array(Message), system : String? = default_system, thinking : Bool? = nil, now : Time = Time.local) : Array(Int32)
        messages = with_system(messages, system)
        first = messages.first.role == "system" ? messages.first.content.strip : nil
        messages = messages.skip(1) if first
        ids = [@specials["<bos>"]]
        if thinking
          ids.concat(turn(plain("system\n") + [@specials["<|think|>"]] + plain("\n#{first}")))
        elsif first
          ids.concat(turn(plain("system\n#{first}")))
        end
        messages.chunk_while { |a, b| a.role == "assistant" && b.role == "assistant" }.each { |run| ids.concat(turn(run_ids(run))) }
        ids.concat([@specials["<|turn>"]] + plain("model\n"))
        thinking ? ids : ids + [@specials["<|channel>"]] + plain("thought\n") + [@specials["<channel|>"]]
      end

      # Returns the end of a turn, the end of text, and the token that opens a
      # tool's response, which only the caller could go on to write.
      def end_tokens : Array(Int32)
        {"<turn|>", "<eos>", "<|tool_response>"}.compact_map { |token| @specials[token]? }.to_a
      end

      private def run_ids(run : Array(Message)) : Array(Int32)
        case role = run.first.role
        when "assistant"      then plain("model\n#{run.map { |message| without_thoughts(message.content) }.join}")
        when "system", "user" then plain("#{role}\n#{run.first.content.strip}")
        else                       raise RequestError.new("a message's role must be system, user or assistant, not #{role}")
        end
      end

      private def without_thoughts(content : String) : String
        content.split("<channel|>").map(&.split("<|channel>").first).join.strip
      end

      private def turn(body : Array(Int32)) : Array(Int32)
        [@specials["<|turn>"]] + body + [@specials["<turn|>"]] + plain("\n")
      end

      private def plain(text : String) : Array(Int32)
        @tokenizer.encode(text, special: false)
      end
    end

    # Muse Glimmer's template: each message is
    # `<|start|>role<|message|>content<|eot|>`, and an assistant's names whom it
    # is for, as in `assistant to=user`. Thoughts are messages `to=self`, which end
    # in `<|eom|>`. The answer follows `<|start|>assistant`, and the model writes
    # the recipient itself.
    #
    # Its system message always comes first, with the date, the chat's own system
    # message, if any, and how hard to think, on a scale where the published
    # levels are 8, 32, 256 and 512. It thinks at 512, or at 8 when *thinking* is
    # false, since it has no level at which it does not; a system message that
    # says `Reasoning strength:` itself decides instead.
    #
    # In the text of an answer, and in an assistant's message, thoughts stand
    # before the answer between `<think>` and `</think>`, as Qwen3 writes them.
    # Those of earlier turns are kept, as in the published template.
    class MuseGlimmer < ChatTemplate
      @specials : Hash(String, Int32)
      @cutoff : String

      private TOKENS = {"<|begin_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"}
      private CUTOFF = /cutoff_date \| default\('([^']*)'\)/

      private OPEN  = "<think>\n"
      private CLOSE = "\n</think>"

      private INTRODUCTION = "You are an open source large language model trained by Meta Superintelligence Labs"
      private RECIPIENTS   = <<-TEXT
        Use the appropriate recipient for each message:

        - "self": private reasoning and tool planning.
        - "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
        - "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

        # Valid recipients: "self", "commentary", "user".
        TEXT

      # Returns true when *source* is Muse Glimmer 1.5's template, with its
      # levels of thinking.
      def self.template?(source : String) : Bool
        source.includes?("'<|start|>assistant to=self<|message|>'") && source.includes?(INTRODUCTION) &&
          source.includes?("{'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}") && source.matches?(CUTOFF)
      end

      # Returns true when *tokenizer* has the template's special tokens.
      def self.tokens?(tokenizer : BPE) : Bool
        TOKENS.all? { |token| tokenizer.id?(token) }
      end

      # Returns the template with the date *source* says the model's knowledge
      # ends.
      def initialize(@tokenizer : BPE, source : String)
        @specials = @tokenizer.specials
        @cutoff = source.match!(CUTOFF)[1]
      end

      def ids(messages : Array(Message), system : String? = default_system, thinking : Bool? = nil, now : Time = Time.local) : Array(Int32)
        messages = with_system(messages, system)
        first = messages.first.role == "system" ? messages.first.content : nil
        messages = messages.skip(1) if first
        ids = [@specials["<|begin_of_text|>"]] + message("system", system_text(first, thinking, now))
        messages.each do |message|
          case role = message.role
          when "assistant"      then ids.concat(assistant_ids(message.content))
          when "system", "user" then ids.concat(message(role, escape(message.content)))
          else                       raise RequestError.new("a message's role must be system, user or assistant, not #{role}")
          end
        end
        ids << @specials["<|start|>"]
        ids.concat(plain("assistant"))
      end

      def end_tokens : Array(Int32)
        {"<|eot|>", "<|end_of_text|>"}.compact_map { |token| @specials[token]? }.to_a
      end

      def reader : Reader?
        AnswerReader.new(@tokenizer)
      end

      private def system_text(own : String?, thinking : Bool?, now : Time) : String
        parts = [INTRODUCTION, "Knowledge cutoff: #{@cutoff}.", "Current date: #{now.to_s("%F")}."]
        if own && !own.empty?
          own = escape(own).gsub("Reasoning effort", "Reasoning strength").gsub("Reasoning Effort", "Reasoning Strength")
            .gsub("reasoning effort", "reasoning strength").gsub("REASONING EFFORT", "REASONING STRENGTH")
          parts << own
        end
        parts << "Reasoning strength: #{thinking == false ? 8 : 512}." unless own.try(&.downcase.includes?("reasoning strength:"))
        parts << RECIPIENTS
        parts.join("\n\n")
      end

      # Returns the ids of an assistant's message: one to itself for each stretch
      # of thoughts *content* starts with, then one to the user, unless there is
      # nothing but thoughts.
      private def assistant_ids(content : String) : Array(Int32)
        ids = [] of Int32
        while content.starts_with?(OPEN)
          thoughts, _, content = content.lchop(OPEN).partition(CLOSE)
          content = content.lchop("\n\n")
          ids.concat(message("assistant to=self", escape(thoughts), "<|eom|>")) unless thoughts.empty?
        end
        ids.concat(message("assistant to=user", escape(content))) if ids.empty? || !content.empty?
        ids
      end

      private def message(header : String, body : String, ending : String = "<|eot|>") : Array(Int32)
        [@specials["<|start|>"]] + plain(header) + [@specials["<|message|>"]] + plain(body) + [@specials[ending]]
      end

      # Breaks what the published template breaks: the start of a special token,
      # and the names that stand for media.
      private def escape(text : String) : String
        text.gsub("<|", "< |").gsub("<image>", "< image>").gsub("<video>", "< video>")
      end

      private def plain(text : String) : Array(Int32)
        @tokenizer.encode(text, special: false)
      end

      # Leaves out the headers of an answer's messages, and puts those to the
      # model itself between `<think>` and `</think>`.
      private class AnswerReader < Reader
        @header : IO::Memory? = IO::Memory.new
        @thinking = false
        @start : Int32
        @message : Int32
        @end : Int32

        def initialize(@tokenizer : BPE)
          @start, @message, @end = {"<|start|>", "<|message|>", "<|eom|>"}.map { |token| @tokenizer.specials[token] }
        end

        # 1. A message's header, which the first token is already in, is kept
        #    until `<|message|>`, and tells whether it is thoughts.
        # 2. Its content is passed on.
        # 3. After `<|eom|>`, `<|start|>` opens the next header.
        def read(token : Int32) : Bytes
          case token
          when @start
            @header = IO::Memory.new
            Bytes.empty
          when @message
            @thinking = @header.to_s.includes?("to=self")
            @header = nil
            @thinking ? OPEN.to_slice : Bytes.empty
          when @end
            @thinking ? "#{CLOSE}\n\n".to_slice : "\n\n".to_slice
          else
            bytes = @tokenizer.decode_bytes({token})
            header = @header
            return bytes unless header
            header.write(bytes)
            Bytes.empty
          end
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

      # Returns true when *source* is Mistral's template without spaces around its
      # tokens.
      def self.template?(source : String) : Bool
        source.includes?("'[INST]'") && source.includes?("'[SYSTEM_PROMPT]'")
      end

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

      def ids(messages : Array(Message), system : String? = default_system, thinking : Bool? = nil, now : Time = Time.local) : Array(Int32)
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
