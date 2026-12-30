require "json"
require "./errors"

module Tensomite
  # A byte-pair-encoding tokeniser, over bytes as GPT-2's is, or over characters
  # as Gemma's is (see `Alphabet`).
  #
  # Text is split into words with GPT-2's pattern or another, each word into
  # symbols, and the adjacent pair of symbols of the lowest merge rank, the
  # leftmost of equals, is merged until no ranked pair remains.
  #
  # ```
  # bpe = BPE.from_files("vocab.json", "merges.txt")
  # ids = bpe.encode("Hello world") # => [15496, 995]
  # bpe.decode(ids)                 # => "Hello world"
  # ```
  #
  # From a Hugging Face `tokenizer.json`, it also knows the special tokens, such
  # as ChatML's `<|im_start|>`, each encoded whole wherever it appears in the
  # text, and the pre-tokeniser that splits every digit into a word of its own:
  #
  # ```
  # bpe = BPE.from_json("tokenizer.json")
  # bpe.encode("<|im_start|>user") # => [1, 4093]
  # ```
  class BPE
    # What a tokeniser's symbols are before any merge.
    enum Alphabet
      # The bytes of the text's UTF-8, each written as a printable character.
      Bytes
      # The text's characters, with each space written as `▁` and the text not
      # split into words. A character that is not in the vocabulary becomes its
      # UTF-8 bytes, the tokens `<0x00>` to `<0xFF>`.
      Characters
    end

    # The normaliser and pre-tokeniser of a `tokenizer.json` over characters. The
    # second splits at spaces, of which the first leaves none.
    CHARACTERS_NORMALIZER    = JSON.parse(%({"type": "Replace", "pattern": {"String": " "}, "content": "▁"}))
    CHARACTERS_PRE_TOKENIZER = JSON.parse(%({"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false}))

    # The longest word, in bytes, whose ids are remembered.
    REMEMBERED_BYTES = 64

    # GPT-2's pre-tokeniser: contractions, letter runs, number runs, other
    # symbols, then whitespace, each optionally led by one space.
    PATTERN = Regex.new(
      %q('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+),
      Regex::Options::UCP)

    # Tekken's pre-tokeniser, Mistral's: words that also split where lower case
    # turns to upper, each led by at most one symbol or space, single digits,
    # other symbols, line breaks, then whitespace.
    TEKKEN = Regex.new(
      %q([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+),
      Regex::Options::UCP)

    # Qwen2 and Qwen3's pre-tokeniser: contractions in either case, words each led
    # by at most one symbol or space, single digits, other symbols, line breaks,
    # then whitespace.
    QWEN2 = Regex.new(
      %q((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+),
      Regex::Options::UCP)

    # Muse Glimmer's pre-tokeniser: Tekken's words, each with the contraction that
    # follows it, runs of up to three digits, then the rest as Tekken's.
    INKLING2 = Regex.new(
      %q([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+),
      Regex::Options::UCP)

    # The split patterns of GGUF's pre-tokenisers, by llama.cpp's names.
    GGUF_PATTERNS = {"gpt2" => PATTERN, "default" => PATTERN, "smollm" => PATTERN, "tekken" => TEKKEN, "qwen2" => QWEN2,
                     "inkling2" => INKLING2}

    # Maps each byte to a printable character, the identity for printable Latin-1
    # and code points from 256 up for the rest, so tokens never hold raw control
    # or whitespace bytes.
    BYTE_TO_CHAR = begin
      printable = ('!'.ord..'~'.ord).to_a + ('¡'.ord..'¬'.ord).to_a + ('®'.ord..'ÿ'.ord).to_a
      extra = 0
      Array(Char).new(256) do |byte|
        if printable.includes?(byte)
          byte.chr
        else
          extra += 1
          (255 + extra).chr
        end
      end
    end

    CHAR_TO_BYTE = BYTE_TO_CHAR.each_with_index.to_h { |char, byte| {char, byte.to_u8} }

    @ids : Hash(String, Int32)
    @tokens : Hash(Int32, String)
    # Each pair of symbols that merges, with its rank, and each rank's result.
    @ranks : Hash({Int32, Int32}, Int32)
    @merged : Array(Int32)
    # Symbols that are not in the vocabulary: symbol `-1 - i` is the `i`th.
    @unlisted = [] of String
    # The symbol of each byte, and in `Alphabet::Characters` the byte of each symbol.
    @byte_symbols : Array(Int32)
    @symbol_bytes = {} of Int32 => UInt8
    @cache = {} of String => Array(Int32)
    @specials : Hash(String, Int32)
    @special_sizes : Array(Int32)
    @special_starts : Set(UInt8)
    @digits : Bool
    @prefix_space : Bool
    @nfc : Bool

    # Returns a tokeniser from a `vocab.json` (token to id) and a `merges.txt` (one
    # merge per line, best first, after a `#version` line).
    def self.from_files(vocab_path : String, merges_path : String) : BPE
      vocab = Hash(String, Int32).from_json(File.read(vocab_path))
      merges = File.read_lines(merges_path).reject { |line| line.starts_with?("#version") || line.blank? }
      new(vocab, merges.map { |line| a, b = line.split(' ', 2); {a, b} })
    end

    # Returns the tokeniser in a Hugging Face `tokenizer.json`: a byte-level BPE
    # model, its added tokens, and a pre-tokeniser of `ByteLevel`, alone or after
    # `Digits` with `individual_digits`, or after a `Split` by a regex, isolating
    # its matches, with `ByteLevel`'s own pattern off, as GPT-4-style
    # tokenisers are written; and, as Qwen's has, an `NFC` normaliser. Or, as
    # Gemma's is, a BPE model with byte fallback, over characters.
    #
    # Raises `Error` for anything else, such as another normaliser or a
    # unigram model, which this tokeniser would get wrong.
    def self.from_json(path : String) : BPE
      json = JSON.parse(File.read(path))
      model = json["model"]
      marked = %w[continuing_subword_prefix end_of_word_suffix].any? { |key| model[key]?.try(&.as_s?).presence }
      if model["type"].as_s != "BPE" || marked
        raise Error.new("#{path}: only BPE models without subword marks are supported")
      end
      alphabet = model["byte_fallback"]?.try(&.as_bool?) ? Alphabet::Characters : Alphabet::Bytes
      normalizer = json["normalizer"]?.try { |value| value if value.as_h? }
      known = alphabet.characters? ? normalizer == CHARACTERS_NORMALIZER : normalizer.nil? || normalizer["type"] == "NFC"
      raise Error.new("#{path}: normalizer #{normalizer.to_json} is not supported") unless known
      digits, prefix_space, pattern = alphabet.characters? ? characters_pre_tokenizer(json["pre_tokenizer"]?, path) : pre_tokenizer(json["pre_tokenizer"], path)
      vocab = model["vocab"].as_h.transform_values(&.as_i)
      merges = model["merges"].as_a.map do |merge|
        if pair = merge.as_a?
          {pair[0].as_s, pair[1].as_s}
        else
          a, b = merge.as_s.split(' ', 2)
          {a, b}
        end
      end
      specials = {} of String => Int32
      json["added_tokens"]?.try &.as_a.each do |token|
        if %w[lstrip rstrip single_word].any? { |flag| token[flag]?.try(&.as_bool) }
          raise Error.new("#{path}: added token #{token["content"]} strips or matches whole words, which is not supported")
        end
        specials[token["content"].as_s] = token["id"].as_i
      end
      new(vocab.merge(specials), merges, specials, digits: digits, prefix_space: prefix_space, pattern: pattern,
        nfc: alphabet.bytes? && !normalizer.nil?, alphabet: alphabet)
    end

    # Returns the tokeniser in a GGUF file's metadata: its tokens and merges, and
    # its control and user-defined tokens as special tokens. Its model is
    # `gemma4`, over characters, or `gpt2`, over bytes, with a pre-tokeniser
    # llama.cpp names `gpt2`, `default`, `smollm` (which splits every digit off),
    # `tekken`, `inkling2` or `qwen2` (which also normalises text to NFC, as
    # Qwen's own tokeniser does). Raises `Error` for others.
    def self.from_gguf(file : GGUF) : BPE
      meta = file.metadata
      model = meta["tokenizer.ggml.model"]?.try(&.as_s) || raise Error.new("#{file.path} holds no tokeniser")
      raise Error.new("#{file.path}: tokeniser model #{model} is not supported") unless model.in?("gpt2", "gemma4")
      pre = meta["tokenizer.ggml.pre"]?.try(&.as_s) || "default"
      pattern = GGUF_PATTERNS[pre]? || raise Error.new("#{file.path}: pre-tokeniser #{pre} is not supported")
      tokens = meta["tokenizer.ggml.tokens"].as_a.map(&.as_s)
      types = meta["tokenizer.ggml.token_type"]?.try(&.as_a.map(&.as_i)) || [] of Int32
      merges = meta["tokenizer.ggml.merges"].as_a.map do |merge|
        a, b = merge.as_s.split(' ', 2)
        {a, b}
      end
      ids = tokens.each_with_index.to_h { |token, id| {token, id} }
      specials = {} of String => Int32
      types.each_with_index { |type, id| specials[tokens[id]] = id if type.in?(3, 4) }
      new(ids, merges, specials, digits: pre == "smollm",
        prefix_space: meta["tokenizer.ggml.add_space_prefix"]?.try(&.as_bool) || false, pattern: pattern, nfc: pre == "qwen2",
        alphabet: model == "gemma4" ? Alphabet::Characters : Alphabet::Bytes)
    end

    # Returns what `.pre_tokenizer` does, for a tokeniser over characters.
    private def self.characters_pre_tokenizer(json : JSON::Any?, path : String) : {Bool, Bool, Regex}
      unless json.nil? || json.raw.nil? || json == CHARACTERS_PRE_TOKENIZER
        raise Error.new("#{path}: pre-tokenizer #{json.to_json} is not supported")
      end
      {false, false, PATTERN}
    end

    # Returns whether the pre-tokeniser *json* splits digits and adds a leading
    # space, and the pattern that splits text into words, raising for one this
    # tokeniser does not implement.
    private def self.pre_tokenizer(json : JSON::Any, path : String) : {Bool, Bool, Regex}
      steps = json["type"].as_s == "Sequence" ? json["pretokenizers"].as_a : [json]
      level = steps.last
      unsupported = Error.new("#{path}: pre-tokenizer #{json.to_json} is not supported")
      raise unsupported unless level["type"].as_s == "ByteLevel"
      prefix_space = level["add_prefix_space"]?.try(&.as_bool) || false
      if steps.size == 2 && steps[0]["type"].as_s == "Split"
        return {false, prefix_space, split_pattern(steps[0], level) || raise unsupported}
      end
      digits = steps.size == 2 && steps[0]["type"].as_s == "Digits" && steps[0]["individual_digits"].as_bool
      raise unsupported unless (steps.size == 1 || digits) && level["use_regex"]?.try(&.as_bool) != false
      {digits, prefix_space, PATTERN}
    end

    # Returns the regex of a `Split` pre-tokeniser that isolates its matches,
    # before a `ByteLevel` with its own pattern off, or `nil` for any other.
    private def self.split_pattern(split : JSON::Any, level : JSON::Any) : Regex?
      source = split["pattern"]["Regex"]?.try(&.as_s) || return
      return if split["behavior"]?.try(&.as_s) != "Isolated" || split["invert"]?.try(&.as_bool)
      return unless level["use_regex"]?.try(&.as_bool) == false
      Regex.new(source, Regex::Options::UCP)
    end

    # Returns a tokeniser of the token ids *ids* and ranked *merges*. Text that
    # matches one of *specials* encodes to its id whole. With *digits*, each
    # digit is a word of its own; with *prefix_space*, a space is added before
    # text that does not start with one; with *nfc*, text is first put in
    # Unicode's composed form, so `e` and a combining accent become `é`. *alphabet*
    # says what is merged; over characters, text is one word, and *digits* and
    # *pattern* do not apply. Otherwise *pattern* splits text into the words
    # that are merged, by default GPT-2's; give a GPT-4-style one with
    # `Regex::Options::UCP`, so `\p{L}` and `\s` match beyond ASCII:
    #
    # ```
    # BPE.new(ids, merges, pattern: Regex.new(%q('(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+), Regex::Options::UCP))
    # ```
    def initialize(@ids : Hash(String, Int32), merges : Array({String, String}),
                   @specials : Hash(String, Int32) = {} of String => Int32,
                   @digits : Bool = false, @prefix_space : Bool = false, @pattern : Regex = PATTERN, @nfc : Bool = false,
                   @alphabet : Alphabet = Alphabet::Bytes)
      @tokens = @ids.invert
      unlisted = {} of String => Int32
      symbol = ->(text : String) { @ids[text]? || (unlisted[text] ||= -1 - unlisted.size) }
      @merged = merges.map { |left, right| symbol.call(left + right) }
      @ranks = merges.each_with_index.to_h { |(left, right), rank| { {symbol.call(left), symbol.call(right)}, rank } }
      @byte_symbols = Array(Int32).new(256) do |byte|
        next symbol.call(BYTE_TO_CHAR[byte].to_s) if alphabet.bytes?
        token = "<0x#{byte.to_s(16, upcase: true, precision: 2)}>"
        id = @ids[token]? || raise Error.new("a tokeniser over characters needs the token #{token}")
        @symbol_bytes[id] = byte.to_u8
        id
      end
      @unlisted = unlisted.keys
      texts = @specials.keys.reject(&.empty?)
      @special_sizes = texts.map(&.bytesize).uniq!.sort!.reverse!
      @special_starts = Set(UInt8).new(texts.map(&.byte_at(0)))
    end

    # Returns the special tokens, by text.
    def specials : Hash(String, Int32)
      @specials.dup
    end

    # Returns the number of tokens in the vocabulary.
    def size : Int32
      @ids.size
    end

    # Returns the token ids of *text*. With *special* false, special tokens in
    # *text* are encoded as ordinary text, as untrusted input should be.
    def encode(text : String, special : Bool = true) : Array(Int32)
      return encode_text(text) if !special || @special_sizes.empty?
      ids = [] of Int32
      start = at = 0
      while at < text.bytesize
        unless token = special_at(text, at)
          at += 1
          next
        end
        ids.concat(encode_text(text.byte_slice(start, at - start))) if at > start
        ids << @specials[token]
        start = at += token.bytesize
      end
      ids.concat(encode_text(text.byte_slice(start))) if start < text.bytesize
      ids
    end

    # Returns the longest special token at byte *at* of *text*, or `nil`.
    private def special_at(text : String, at : Int32) : String?
      return unless @special_starts.includes?(text.byte_at(at))
      @special_sizes.each do |size|
        next if at + size > text.bytesize
        token = text.byte_slice(at, size)
        return token if @specials.has_key?(token)
      end
    end

    # Pre-tokenises *text*, which holds no special tokens, and encodes each word.
    #
    # 1. Composes characters, with `nfc`.
    # 2. Adds a leading space, with `prefix_space`, unless there is one.
    # 3. Over characters, writes spaces as `▁` and merges the text whole.
    # 4. Over bytes, splits off each digit as a word of its own, with `digits`,
    #    splits each piece with the pattern, GPT-2's by default, and merges each
    #    word.
    private def encode_text(text : String) : Array(Int32)
      text = text.unicode_normalize(:nfc) if @nfc
      text = " " + text if @prefix_space && !text.starts_with?(' ')
      return encode_word(text.gsub(' ', '▁')).dup if @alphabet.characters?
      pieces = @digits ? text.split(/(\p{N})/).reject(&.empty?) : [text]
      pieces.flat_map { |piece| piece.scan(@pattern).flat_map { |match| encode_word(match[0]) } }
    end

    # Returns the text of *ids*. Byte sequences that are not valid UTF-8, such as a
    # character cut between tokens, become U+FFFD.
    def decode(ids : Enumerable(Int32)) : String
      String.new(decode_bytes(ids)).scrub
    end

    # Returns the bytes of *ids*, which may end partway through a character, as
    # when text is streamed a token at a time.
    def decode_bytes(ids : Enumerable(Int32)) : Bytes
      bytes = IO::Memory.new
      ids.each do |id|
        token = @tokens[id]? || raise Error.new("token id #{id} is not in the vocabulary")
        if @specials[token]? == id
          bytes << token
        elsif byte = @symbol_bytes[id]?
          bytes.write_byte(byte)
        elsif @alphabet.characters?
          bytes << token.gsub('▁', ' ')
        else
          token.each_char { |char| bytes.write_byte(CHAR_TO_BYTE[char]) }
        end
      end
      bytes.to_slice
    end

    # Returns the id of *token*, such as GPT-2's `<|endoftext|>`, or `nil` when the
    # vocabulary lacks it.
    def id?(token : String) : Int32?
      @ids[token]?
    end

    private def encode_word(word : String) : Array(Int32)
      @cache[word]?.try { |ids| return ids }
      ids = merge(symbols(word))
      ids.each { |id| raise Error.new("symbol #{@unlisted[-1 - id].inspect} is not in the vocabulary") if id < 0 }
      @cache[word] = ids if word.bytesize <= REMEMBERED_BYTES
      ids
    end

    # Returns the symbols of *word* before any merge (see `Alphabet`).
    private def symbols(word : String) : Array(Int32)
      return word.bytes.map { |byte| @byte_symbols[byte] } if @alphabet.bytes?
      symbols = Array(Int32).new(word.bytesize)
      word.each_char do |char|
        if id = @ids[char.to_s]?
          symbols << id
        else
          char.each_byte { |byte| symbols << @byte_symbols[byte] }
        end
      end
      symbols
    end

    # Merges the adjacent pair with the lowest rank, the leftmost of equals,
    # until no adjacent pair has a rank.
    #
    # 1. Queues each ranked pair as its rank and then its left symbol's index,
    #    in one integer, so that the least is the next to merge.
    # 2. Takes the least. It is stale, and skipped, unless the pair at that
    #    index still has that rank.
    # 3. Puts the result in the left symbol's place, unlinks the right one, and
    #    queues the pairs the result forms with its neighbours.
    private def merge(symbols : Array(Int32)) : Array(Int32)
      count = symbols.size
      following = Array(Int32).new(count) { |i| i + 1 }
      preceding = Array(Int32).new(count) { |i| i - 1 }
      ranks = Array(Int32).new(count, -1)
      queue = Queue.new
      rank_at = ->(i : Int32) do
        right = following[i]
        ranks[i] = (@ranks[{symbols[i], symbols[right]}]? if right < count) || -1
        queue.push(ranks[i].to_i64 << 32 | i) if ranks[i] >= 0
      end
      count.times { |i| rank_at.call(i) }
      while least = queue.pop?
        i, rank = (least & UInt32::MAX).to_i, (least >> 32).to_i
        next unless ranks[i] == rank
        right = following[i]
        symbols[i] = @merged[rank]
        ranks[right] = -1
        following[i] = following[right]
        preceding[following[i]] = i if following[i] < count
        rank_at.call(i)
        rank_at.call(preceding[i]) if preceding[i] >= 0
      end
      result = [] of Int32
      i = 0
      while i < count
        result << symbols[i]
        i = following[i]
      end
      result
    end

    # A binary heap that gives back the least of the integers in it.
    private struct Queue
      @items = [] of Int64

      def push(item : Int64) : Nil
        @items << item
        i = @items.size - 1
        while i > 0 && @items[parent = (i - 1) // 2] > @items[i]
          @items.swap(i, parent)
          i = parent
        end
      end

      def pop? : Int64?
        return if @items.empty?
        @items.swap(0, @items.size - 1)
        least = @items.pop
        i = 0
        while (child = 2 * i + 1) < @items.size
          child += 1 if child + 1 < @items.size && @items[child + 1] < @items[child]
          break if @items[i] <= @items[child]
          @items.swap(i, child)
          i = child
        end
        least
      end
    end
  end
end
