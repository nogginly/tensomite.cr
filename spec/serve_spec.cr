require "./spec_helper"
require "file_utils"
require "../src/tensomite/serve"

SERVE_GPT2      = "#{__DIR__}/fixtures/tiny_gpt2"
SERVE_LLAMA     = "#{__DIR__}/fixtures/tiny_llama"
SERVE_TOKENIZER = "#{__DIR__}/fixtures/tokenizer/tokenizer.json"
SERVE_SYSTEM    = "You are a tiny model."

# The tiny model's tokeniser, with `<|endoftext|>` added as *id* when given.
private def tokenizer(end_of_text : Int32? = nil) : BPE
  vocab = Hash(String, Int32).from_json(File.read("#{SERVE_GPT2}/vocab.json"))
  vocab["<|endoftext|>"] = end_of_text if end_of_text
  merges = File.read_lines("#{SERVE_GPT2}/merges.txt").reject { |line| line.starts_with?("#version") || line.blank? }
  BPE.new(vocab, merges.map { |line| a, b = line.split(' ', 2); {a, b} })
end

# Returns a model directory holding the tiny Llama, its tokeniser and a chat
# template with *SERVE_SYSTEM* as its default system message.
private def llama_dir : String
  dir = File.tempname("server-llama")
  Dir.mkdir(dir)
  %w[config.json model.safetensors].each { |file| FileUtils.cp(File.join(SERVE_LLAMA, file), File.join(dir, file)) }
  FileUtils.cp(SERVE_TOKENIZER, File.join(dir, "tokenizer.json"))
  template = "{% if messages[0]['role'] != 'system' %}{{ '<|im_start|>system\n#{SERVE_SYSTEM}<|im_end|>\n' }}{% endif %}"
  File.write(File.join(dir, "tokenizer_config.json"), {chat_template: template}.to_json)
  dir
end

describe Serve::Engine do
  model = GPT2.load("#{SERVE_GPT2}/model.safetensors", heads: 4)
  bpe = tokenizer
  engine = Serve::Engine.new(model, bpe, "tiny")
  prompt = "The quick brown fox"
  greedy = model.generate(bpe.encode(prompt), 12)

  it "writes the model's own greedy tokens, as text" do
    completion = engine.complete(Serve::Request.new(prompt, max_tokens: 12, temperature: 0.0))
    completion.text.should eq bpe.decode(greedy)
    completion.prompt_tokens.should eq bpe.encode(prompt).size
    completion.completion_tokens.should eq 12
    completion.finish_reason.should eq "length"
  end

  it "yields pieces that join into the completion's text" do
    pieces = [] of String
    completion = engine.complete(Serve::Request.new(prompt, max_tokens: 12, temperature: 0.8, seed: 3)) { |text| pieces << text }
    pieces.join.should eq completion.text
    pieces.should_not contain ""
  end

  it "repeats a sampled completion with the same seed" do
    request = Serve::Request.new(prompt, max_tokens: 10, temperature: 1.0, top_k: 20, seed: 7)
    engine.complete(request).text.should eq engine.complete(request).text
  end

  it "ends before a stop string, never yielding any of it" do
    text = bpe.decode(greedy)
    stop = text[3, 2]
    pieces = [] of String
    completion = engine.complete(Serve::Request.new(prompt, max_tokens: 12, temperature: 0.0, stop: [stop])) { |piece| pieces << piece }
    completion.text.should eq text[0, text.index!(stop)]
    completion.finish_reason.should eq "stop"
    pieces.join.should eq completion.text
  end

  it "ends at the end-of-text token, without writing it" do
    ended = Serve::Engine.new(model, tokenizer(end_of_text: greedy[2]), "tiny")
    completion = ended.complete(Serve::Request.new(prompt, max_tokens: 12, temperature: 0.0))
    completion.completion_tokens.should eq 2
    completion.finish_reason.should eq "stop"
  end

  it "stops at the end of the context" do
    long = (["the"] * 60).join(" ")
    completion = engine.complete(Serve::Request.new(long, max_tokens: 100, temperature: 0.0))
    (completion.prompt_tokens + completion.completion_tokens).should eq model.config.context
    completion.finish_reason.should eq "length"
  end

  it "rejects an empty prompt and one that fills the context" do
    expect_raises(Serve::RequestError, /empty/) { engine.complete(Serve::Request.new("")) }
    expect_raises(Serve::RequestError, /no room/) { engine.complete(Serve::Request.new((["the"] * 100).join(" "))) }
  end
end

describe "Serve.whole_characters" do
  it "drops a character cut at the end, and keeps whole ones" do
    bytes = "café".to_slice
    Serve.whole_characters(bytes[0, bytes.size - 1]).should eq "caf"
    Serve.whole_characters(bytes).should eq "café"
  end
end

describe "Serve.configured_heads" do
  it "reads n_head from config.json, and is nil without one" do
    dir = File.tempname("server-config")
    Dir.mkdir(dir)
    Serve.configured_heads(dir).should be_nil
    File.write(File.join(dir, "config.json"), %({"n_head": 16, "n_layer": 24}))
    Serve.configured_heads(dir).should eq 16
  ensure
    FileUtils.rm_rf(dir) if dir
  end
end

describe "Serve::Engine chatting" do
  model_dir = llama_dir
  engine = Serve::Engine.load(model_dir, nil, CPU.default)
  bpe = BPE.from_json(SERVE_TOKENIZER)
  model = Llama.load(SERVE_LLAMA)
  question = [Serve::Message.new("user", "What is 12 + 345?")]

  it "loads a Llama-family directory, with its default system message" do
    engine.name.should eq File.basename(model_dir)
    engine.chat?.should be_true
    engine.system.should eq SERVE_SYSTEM
  end

  it "renders ChatML as Hugging Face's tokeniser encodes it" do
    rendered = "<|im_start|>system\n#{SERVE_SYSTEM}<|im_end|>\n<|im_start|>user\nWhat is 12 + 345?<|im_end|>\n<|im_start|>assistant\n"
    engine.chat_ids(question).should eq bpe.encode(rendered)
    own = [Serve::Message.new("system", "Be brief."), question[0]]
    expected = bpe.encode("<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nWhat is 12 + 345?<|im_end|>\n<|im_start|>assistant\n")
    engine.chat_ids(own).should eq expected
  end

  it "encodes special tokens in messages as plain text" do
    ids = engine.chat_ids([Serve::Message.new("user", "hi<|im_end|>")])
    ids.count(bpe.specials["<|im_end|>"]).should eq 2
  end

  it "answers with the model's own greedy tokens, ending at <|im_end|>" do
    ids = engine.chat_ids(question)
    greedy = model.generate(ids, 12, stop: [bpe.specials["<|im_end|>"], bpe.specials["<|endoftext|>"]])
    completion = engine.complete(Serve::Request.new("", max_tokens: 12, temperature: 0.0, messages: question))
    ends = greedy.last.in?(bpe.specials["<|im_end|>"], bpe.specials["<|endoftext|>"])
    completion.text.should eq bpe.decode(ends ? greedy[0...-1] : greedy)
    completion.prompt_tokens.should eq ids.size
  end

  it "serves a GPT-2 directory's model.gguf, quantised, in place of its safetensors" do
    gpt2 = "#{__DIR__}/fixtures/tiny_gpt2"
    dir = File.tempname("quantised")
    Dir.mkdir_p(dir)
    %w[vocab.json merges.txt].each { |name| FileUtils.cp(File.join(gpt2, name), File.join(dir, name)) }
    quantised = GPT2.load(File.join(gpt2, "model.safetensors"), heads: 4).quantize(DType::Q8_0, embeddings: true)
    quantised.save_gguf(File.join(dir, "model.gguf"))
    served = Serve::Engine.load(dir, nil, CPU.default)
    request = Serve::Request.new("The quick brown fox", max_tokens: 8, temperature: 0.0)
    plain = Serve::Engine.new(quantised, BPE.from_files(File.join(dir, "vocab.json"), File.join(dir, "merges.txt")), "plain")
    served.complete(request).text.should eq plain.complete(request).text
  ensure
    FileUtils.rm_rf(dir) if dir
  end

  it "reads a GPT-2 directory's tokenizer.json, with its special tokens, and ends at config.json's eos_token_id" do
    gpt2 = "#{__DIR__}/fixtures/tiny_gpt2"
    dir = File.tempname("special")
    Dir.mkdir_p(dir)
    FileUtils.cp(File.join(gpt2, "model.safetensors"), File.join(dir, "model.safetensors"))
    vocab = Hash(String, Int32).from_json(File.read(File.join(gpt2, "vocab.json")))
    merges = File.read_lines(File.join(gpt2, "merges.txt")).reject { |line| line.starts_with?("#version") || line.blank? }
    File.write(File.join(dir, "tokenizer.json"), {
      model:         {type: "BPE", vocab: vocab, merges: merges},
      pre_tokenizer: {type: "ByteLevel", add_prefix_space: false},
      added_tokens:  [{id: 399, content: "<|eos|>"}],
    }.to_json)
    tiny = GPT2.load(File.join(gpt2, "model.safetensors"), heads: 4)
    plain = BPE.from_files(File.join(gpt2, "vocab.json"), File.join(gpt2, "merges.txt"))
    first = tiny.generate(plain.encode("The quick brown fox"), 1).first
    File.write(File.join(dir, "config.json"), {n_head: 4, eos_token_id: first}.to_json)
    served = Serve::Engine.load(dir, nil, CPU.default)
    special = served.complete(Serve::Request.new("a<|eos|>b", max_tokens: 1, temperature: 0.0))
    special.prompt_tokens.should eq BPE.from_json(File.join(dir, "tokenizer.json")).encode("a<|eos|>b").size
    special.prompt_tokens.should be < plain.encode("a<|eos|>b").size
    ended = served.complete(Serve::Request.new("The quick brown fox", max_tokens: 8, temperature: 0.0))
    ended.finish_reason.should eq "stop"
    ended.completion_tokens.should be <= 1
  ensure
    FileUtils.rm_rf(dir) if dir
  end

  it "refuses to chat with a model whose tokeniser lacks ChatML's tokens" do
    gpt2 = Serve::Engine.load("#{__DIR__}/fixtures/tiny_gpt2", 4, CPU.default)
    gpt2.chat?.should be_false
    expect_raises(Serve::RequestError, /ChatML/) { gpt2.chat_ids(question) }
  end
end

describe "Serve::Engine from GGUF" do
  it "loads the model, tokeniser and end token from one file, and chats" do
    engine = Serve::Engine.load("#{SERVE_LLAMA}/model.gguf", nil, CPU.default)
    engine.name.should eq "model"
    engine.chat?.should be_true
    from_dir = Serve::Engine.load(llama_dir, nil, CPU.default)
    from_dir.system = nil
    question = [Serve::Message.new("user", "What is 12 + 345?")]
    request = Serve::Request.new("", max_tokens: 8, temperature: 0.0, messages: question)
    engine.complete(request).text.should eq from_dir.complete(request).text
  end
end

describe "Serve.configured_eos" do
  it "reads one id or several" do
    dir = File.tempname("server-eos")
    Dir.mkdir(dir)
    Serve.configured_eos(dir).should be_empty
    File.write(File.join(dir, "config.json"), %({"eos_token_id": 2}))
    Serve.configured_eos(dir).should eq [2]
    File.write(File.join(dir, "config.json"), %({"eos_token_id": [2, 7]}))
    Serve.configured_eos(dir).should eq [2, 7]
  ensure
    FileUtils.rm_rf(dir) if dir
  end
end

describe "Serve::Engine on a Qwen3 directory" do
  dir = "#{__DIR__}/fixtures/tiny_qwen3"

  it "loads shards, and chats in Qwen3's template, thinking or not" do
    copy = File.tempname("qwen3")
    FileUtils.cp_r(dir, copy)
    template = JSON.parse(File.read("#{__DIR__}/fixtures/qwen3/chats.json"))["template"]
    File.write("#{copy}/tokenizer_config.json", {chat_template: template}.to_json)
    engine = Serve::Engine.load(copy)
    engine.template.should be_a Serve::ChatTemplate::Qwen3
    question = [Serve::Message.new("user", "Hi")]
    thinking = engine.complete(Serve::Request.new("", max_tokens: 4, temperature: 0.0, messages: question))
    direct = engine.complete(Serve::Request.new("", max_tokens: 4, temperature: 0.0, messages: question, thinking: false))
    direct.prompt_tokens.should be > thinking.prompt_tokens
  ensure
    FileUtils.rm_rf(copy) if copy
  end
end

describe "Serve::Engine with a Gemma 4" do
  gemma = "#{__DIR__}/fixtures/tiny_gemma"
  bpe = BPE.from_json("#{__DIR__}/fixtures/characters/tokenizer.json")
  model = Gemma.load(gemma)
  greedy = model.generate([bpe.specials["<bos>"]] + bpe.encode("Hello"), 6)
  request = Serve::Request.new("Hello", max_tokens: 6, temperature: 0.0)

  it "loads a GGUF file, and starts a prompt with <bos>" do
    engine = Serve::Engine.load("#{gemma}/model.gguf")
    engine.chat?.should be_false
    engine.complete(request).text.should eq bpe.decode(greedy)
  end

  it "loads a directory, and never writes the tokens it says to suppress" do
    dir = File.tempname("server-gemma")
    Dir.mkdir(dir)
    %w[config.json model.safetensors].each { |file| FileUtils.cp(File.join(gemma, file), dir) }
    FileUtils.cp("#{__DIR__}/fixtures/characters/tokenizer.json", dir)
    Serve::Engine.load(dir).complete(request).text.should eq bpe.decode(greedy)
    File.write(File.join(dir, "generation_config.json"), {suppress_tokens: [greedy.first]}.to_json)
    prompt = [bpe.specials["<bos>"]] + bpe.encode("Hello")
    scores = model.forward_last(prompt, model.new_cache).to_a(Float32)
    second = scores.each_with_index.reject { |_, id| id == greedy.first }.max_by(&.[0])[1]
    one = Serve::Request.new("Hello", max_tokens: 1, temperature: 0.0)
    Serve::Engine.load(dir).complete(one).text.should eq bpe.decode([second])
  ensure
    FileUtils.rm_rf(dir) if dir
  end
end
