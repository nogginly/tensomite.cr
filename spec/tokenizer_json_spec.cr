require "./spec_helper"
require "json"

private record TokenCase, text : String, ids : Array(Int32), decoded : String

private def token_cases(path : String) : Array(TokenCase)
  json = JSON.parse(File.read(path))
  texts = json["texts"].as_a.map(&.as_s)
  ids = json["ids"].as_a.map(&.as_a.map(&.as_i))
  decoded = json["decoded"].as_a.map(&.as_s)
  texts.each_index.map { |i| TokenCase.new(texts[i], ids[i], decoded[i]) }.to_a
end

private def write_json(json : String) : String
  File.tempname("tensomite", ".json").tap { |path| File.write(path, json) }
end

describe "BPE.from_json" do
  dir = "#{__DIR__}/fixtures/tokenizer"
  bpe = BPE.from_json("#{dir}/tokenizer.json")
  cases = token_cases("#{dir}/expected.json")

  it "encodes like Hugging Face's tokenizers, digits and special tokens included" do
    cases.each { |example| bpe.encode(example.text).should eq example.ids }
  end

  it "decodes special tokens as their text" do
    cases.each { |example| bpe.decode(bpe.encode(example.text)).should eq example.decoded }
  end

  it "finds the longest of thousands of special tokens" do
    ids = {} of String => Int32
    256.times { |byte| ids[BPE::BYTE_TO_CHAR[byte].to_s] = byte }
    specials = (0...4000).to_h { |i| {"<|reserved_special_token_#{i}", 1000 + i} }
    many = BPE.new(ids.merge(specials), [] of {String, String}, specials)
    many.encode("é<|reserved_special_token_3999<|reserved_special_token_12x<|reserved").should eq(
      many.encode("é", special: false) + [4999, 1012] + many.encode("x<|reserved", special: false))
  end

  it "finds special tokens, and encodes them as text when told to" do
    bpe.specials.keys.should eq ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    start = bpe.specials["<|im_start|>"]
    bpe.encode("<|im_start|>").should eq [start]
    plain = bpe.encode("<|im_start|>", special: false)
    plain.should_not contain start
    bpe.decode(plain).should eq "<|im_start|>"
  end

  it "rejects tokenisers it would get wrong" do
    json = JSON.parse(File.read("#{dir}/tokenizer.json")).as_h
    json["normalizer"] = JSON.parse(%({"type": "NFKC"}))
    expect_raises(Error, /normalizer/) { BPE.from_json(write_json(json.to_json)) }
    json["normalizer"] = JSON::Any.new(nil)
    json["pre_tokenizer"] = JSON.parse(%({"type": "Whitespace"}))
    expect_raises(Error, /pre-tokenizer/) { BPE.from_json(write_json(json.to_json)) }
  end
end

describe "BPE.from_json with a tiktoken tokeniser" do
  dir = "#{__DIR__}/fixtures/tiktoken"
  bpe = BPE.from_json("#{dir}/tokenizer.json")
  expected = JSON.parse(File.read("#{dir}/expected.json"))
  texts = expected["texts"].as_a.map(&.as_s)
  ids = expected["ids"].as_a.map(&.as_a.map(&.as_i))
  special_ids = expected["special_ids"].as_a.map(&.as_a.map(&.as_i))
  decoded = expected["decoded"].as_a.map(&.as_s)

  it "encodes like tiktoken's encode_ordinary, with its split pattern" do
    texts.each_with_index { |text, i| bpe.encode(text, special: false).should eq ids[i] }
  end

  it "encodes special tokens like tiktoken's encode, and decodes them back" do
    texts.each_with_index do |text, i|
      bpe.encode(text).should eq special_ids[i]
      bpe.decode(bpe.encode(text)).should eq decoded[i]
    end
  end

  it "splits numbers into pairs of digits, unlike GPT-2" do
    bpe.encode("12345", special: false).map { |id| bpe.decode([id]) }.should eq ["12", "34", "5"]
  end
end

describe "BPE.from_json with Tekken's pre-tokeniser" do
  dir = "#{__DIR__}/fixtures/tekken"
  bpe = BPE.from_json("#{dir}/tokenizer.json")

  it "encodes and decodes like Hugging Face's tokenizers" do
    token_cases("#{dir}/expected.json").each do |example|
      bpe.encode(example.text).should eq example.ids
      bpe.decode(example.ids).should eq example.decoded
    end
  end
end

describe "BPE.from_json with Muse Glimmer's pre-tokeniser" do
  dir = "#{__DIR__}/fixtures/inkling2"
  bpe = BPE.from_json("#{dir}/tokenizer.json")

  it "encodes and decodes like Hugging Face's tokenizers" do
    token_cases("#{dir}/expected.json").each do |example|
      bpe.encode(example.text).should eq example.ids
      bpe.decode(example.ids).should eq example.decoded
    end
  end
end

describe "BPE.from_json with Qwen's pre-tokeniser and NFC" do
  dir = "#{__DIR__}/fixtures/tiny_qwen3"
  bpe = BPE.from_json("#{dir}/tokenizer.json")

  it "encodes and decodes like Hugging Face's tokenizers" do
    token_cases("#{dir}/expected.json").each do |example|
      bpe.encode(example.text).should eq example.ids
      bpe.decode(example.ids).should eq example.decoded
    end
  end

  it "takes an empty subword prefix or suffix, as Qwen3's file has, for none" do
    json = JSON.parse(File.read("#{dir}/tokenizer.json")).as_h
    model = json["model"].as_h
    marked = ->(text : String) do
      marks = {"continuing_subword_prefix" => JSON::Any.new(text), "end_of_word_suffix" => JSON::Any.new(text)}
      BPE.from_json(write_json(json.merge({"model" => JSON::Any.new(model.merge(marks))}).to_json))
    end
    marked.call("").encode("Hello").should eq bpe.encode("Hello")
    expect_raises(Error, /without subword marks/) { marked.call("##") }
  end

  it "encodes composed and decomposed text alike" do
    bpe.encode("cafe\u0301").should eq bpe.encode("caf\u00e9")
  end
end

describe "BPE.from_json over characters, as Gemma's" do
  dir = "#{__DIR__}/fixtures/characters"
  bpe = BPE.from_json("#{dir}/tokenizer.json")
  json = JSON.parse(File.read("#{dir}/tokenizer.json")).as_h

  it "encodes and decodes like Hugging Face's tokenizers" do
    token_cases("#{dir}/expected.json").each do |example|
      bpe.encode(example.text).should eq example.ids
      bpe.decode(example.ids).should eq example.decoded
    end
  end

  it "merges the leftmost pair of the lowest rank first, though its parts' own merges rank later" do
    ids = %w[a aa aaa aaaa].each_with_index.to_h { |token, id| {token, id} }
    BPE.new(ids, [{"aa", "aa"}, {"aa", "a"}, {"a", "a"}]).encode("aaaaa").should eq [2, 1]
  end

  it "gives ids that are the caller's to change" do
    small = BPE.new({"a" => 0}.merge((0...256).to_h { |byte| {"<0x%02X>" % byte, byte + 1} }), [] of {String, String}, alphabet: :characters)
    small.encode("a") << 7
    small.encode("a").should eq [0]
  end

  it "writes a character it lacks as bytes, and streams them" do
    ids = bpe.encode("\u{1F9E0}")
    ids.map { |id| bpe.decode_bytes([id]).to_a }.should eq [[0xF0_u8], [0x9F_u8], [0xA7_u8], [0xA0_u8]]
    bpe.decode(ids).should eq "\u{1F9E0}"
  end

  it "rejects tokenisers it would get wrong" do
    changed = ->(key : String, value : String) { BPE.from_json(write_json(json.merge({key => JSON.parse(value)}).to_json)) }
    changed.call("pre_tokenizer", "null").encode("a b").should eq bpe.encode("a b")
    expect_raises(Error, /normalizer/) { changed.call("normalizer", "null") }
    expect_raises(Error, /normalizer/) { changed.call("normalizer", %({"type": "Prepend", "prepend": "▁"})) }
    expect_raises(Error, /pre-tokenizer/) { changed.call("pre_tokenizer", %({"type": "Whitespace"})) }
    expect_raises(Error, /needs the token <0x00>/) { BPE.new({"a" => 0}, [] of {String, String}, alphabet: :characters) }
  end
end

describe "M15: Gemma 4's tokeniser" do
  dir = ENV["TENSOMITE_GEMMA4_DIR"]? || ""
  if File.exists?("#{dir}/tokenizer.json")
    it "encodes and decodes like Hugging Face's tokenizers" do
      bpe = BPE.from_json("#{dir}/tokenizer.json")
      token_cases("#{__DIR__}/fixtures/gemma4/expected.json").each do |example|
        bpe.encode(example.text).should eq example.ids
        bpe.decode(example.ids).should eq example.decoded
      end
    end
  else
    pending "needs TENSOMITE_GEMMA4_DIR, with Gemma 4's tokenizer.json"
  end
end

describe "M9: SmolLM2's tokeniser" do
  dir = ENV["TENSOMITE_SMOLLM2_DIR"]? || ""
  if File.exists?("#{dir}/tokenizer.json")
    bpe = BPE.from_json("#{dir}/tokenizer.json")
    cases = token_cases("#{__DIR__}/fixtures/smollm2/expected.json")

    it "encodes the corpus and ChatML like Hugging Face's tokenizers" do
      cases.each { |example| bpe.encode(example.text).should eq example.ids }
    end

    it "decodes them back" do
      cases.each { |example| bpe.decode(bpe.encode(example.text)).should eq example.decoded }
    end
  else
    pending "needs TENSOMITE_SMOLLM2_DIR (see scripts/fetch_smollm2.sh)"
  end
end
