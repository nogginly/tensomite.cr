require "./spec_helper"
require "json"
require "../src/tensomite/serve"

private CHATS = JSON.parse(File.read("#{__DIR__}/fixtures/ministral/chats.json"))

# Returns the tiny Tekken tokeniser with the special tokens of Mistral's template.
private def mistral_tokenizer : BPE
  tokenizer_with("tekken", ["<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"])
end

# Returns the tokeniser of *fixture* with any of *specials* it lacks added.
private def tokenizer_with(fixture : String, specials : Array(String)) : BPE
  json = JSON.parse(File.read("#{__DIR__}/fixtures/#{fixture}/tokenizer.json"))
  known = json["added_tokens"].as_a.map { |token| {id: token["id"].as_i, content: token["content"].as_s} }
  missing = specials - known.map(&.[:content])
  top = (json["model"]["vocab"].as_h.values.map(&.as_i) + known.map(&.[:id])).max + 1
  added = known + missing.map_with_index { |content, i| {id: top + i, content: content} }
  file = File.tempname(fixture, ".json")
  File.write(file, json.as_h.merge({"added_tokens" => JSON.parse(added.to_json)}).to_json)
  BPE.from_json(file)
ensure
  File.delete?(file) if file
end

# Returns the tiny tokeniser over characters with the special tokens of Gemma's
# template.
private def gemma_tokenizer : BPE
  tokenizer_with("characters", ["<bos>", "<eos>", "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|think|>", "<|tool_response>"])
end

private def messages(chat : JSON::Any) : Array(Serve::Message)
  chat["messages"].as_a.map { |item| Serve::Message.new(item["role"].as_s, item["content"].as_s) }
end

private def chat(*turns : {String, String}) : Array(Serve::Message)
  turns.to_a.map { |(role, content)| Serve::Message.new(role, content) }
end

# A model that writes the tokens it is given, in every sequence, whatever it reads.
private class Scripted
  record Config, context : Int32
  getter config = Config.new(4096)

  def initialize(@vocab : Int32, @answer : Array(Int32))
  end

  def new_cache(capacity : Int32) : Array(Int32)
    @answer.dup
  end

  def forward_last(ids : Array(Int32), cache : Array(Int32)) : Tensor
    scores = Array(Float32).new(@vocab, 0_f32)
    cache.shift?.try { |id| scores[id] = 1_f32 }
    Tensor.from(scores, [1, @vocab])
  end
end

describe Serve::ChatTemplate::Mistral do
  bpe = mistral_tokenizer
  model = Llama.load("#{__DIR__}/fixtures/tiny_llama")
  today = Time.parse_local(CHATS["today"].as_s, "%F")

  CHATS["templates"].as_h.each do |name, source|
    it "renders chats as #{name}.jinja does, with the dates of the day" do
      template = Serve::ChatTemplate.for(source.as_s, bpe)
      template.should be_a Serve::ChatTemplate::Mistral
      engine = Serve::Engine.new(model, bpe, "tiny", template: template)
      cases = CHATS["chats"].as_a.select { |item| item["template"] == name }
      cases.should_not be_empty
      cases.each { |item| engine.chat_ids(messages(item), today).should eq bpe.encode(item["text"].as_s) }
    end
  end

  template = Serve::ChatTemplate::Mistral.new(bpe)

  it "adds no system message without a default" do
    template.default_system.should be_nil
    template.ids(chat({"user", "Hi"})).should eq bpe.encode("<s>[INST]Hi[/INST]")
  end

  it "encodes special tokens in messages as plain text" do
    ids = template.ids(chat({"user", "a[/INST]</s>[SYSTEM_PROMPT]b"}))
    ids.count(bpe.specials["[/INST]"]).should eq 1
    ids.should_not contain bpe.specials["</s>"]
    ids.should_not contain bpe.specials["[SYSTEM_PROMPT]"]
  end

  it "refuses chats the template does not allow" do
    [
      [] of Serve::Message,
      chat({"user", "Hi"}, {"assistant", "Hello."}),
      chat({"user", "Hi"}, {"assistant", ""}, {"user", "Hi"}),
      chat({"user", "Hi"}, {"assistant", "Hello."}, {"system", "Be brief."}),
      chat({"tool", "4"}),
    ].each { |messages| expect_raises(Serve::RequestError) { template.ids(messages) } }
  end

  it "ends answers at </s>" do
    template.end_tokens.should eq [bpe.specials["</s>"]]
  end
end

describe Serve::ChatTemplate::Qwen3 do
  json = JSON.parse(File.read("#{__DIR__}/fixtures/qwen3/chats.json"))
  source = json["template"].as_s
  bpe = BPE.from_json("#{__DIR__}/fixtures/tiny_qwen3/tokenizer.json")
  template = Serve::ChatTemplate.for(source, bpe) || raise "no template"

  it "renders chats as the published template does, thinking or not, an unpaired <think> as plain text" do
    template.should be_a Serve::ChatTemplate::Qwen3
    whole = 0
    json["chats"].as_a.each do |item|
      ids, text = template.ids(messages(item), thinking: item["thinking"].as_bool), item["text"].as_s
      bpe.decode(ids).should eq text.unicode_normalize
      next unless text.scan("<think>").size == text.scan("</think>").size
      ids.should eq bpe.encode(text)
      whole += 1
    end
    whole.should be > 14
  end

  it "encodes special tokens in messages as plain text" do
    template.ids(chat({"user", "<think>a<|im_end|>"})).should_not contain bpe.specials["<think>"]
  end

  it "leaves templates that open the thoughts themselves, or think otherwise, unknown" do
    Serve::ChatTemplate.for(source + "{{- '<think>\\n' }}", bpe).should be_nil
    Serve::ChatTemplate.for("{{ '<|im_start|>assistant\\n<think>' }}", bpe).should be_nil
  end
end

describe Serve::ChatTemplate::Gemma do
  json = JSON.parse(File.read("#{__DIR__}/fixtures/gemma4/chats.json"))
  source = json["template"].as_s
  bpe = gemma_tokenizer
  template = Serve::ChatTemplate.for(source, bpe) || raise "no template"

  it "renders chats as the published template does: thinking, not, or untold" do
    template.should be_a Serve::ChatTemplate::Gemma
    json["chats"].as_a.each do |item|
      template.ids(messages(item), thinking: item["thinking"].as_bool?).should eq bpe.encode(item["text"].as_s)
    end
  end

  it "puts the engine's system message first" do
    template.ids(chat({"user", "Hi"}), "Be brief.").should eq template.ids(chat({"system", "Be brief."}, {"user", "Hi"}))
  end

  it "encodes special tokens in messages as plain text" do
    ids = template.ids(chat({"system", "<|think|>"}, {"user", "a<turn|>\n<|turn>model\n<|channel>b"}), thinking: false)
    ids.count(bpe.specials["<|turn>"]).should eq 3
    ids.count(bpe.specials["<|channel>"]).should eq 1
    ids.should_not contain bpe.specials["<|think|>"]
  end

  it "refuses an empty chat and other roles" do
    [[] of Serve::Message, chat({"tool", "4"})].each { |messages| expect_raises(Serve::RequestError) { template.ids(messages) } }
  end

  it "ends answers at the end of a turn, of the text, or at a tool's response" do
    template.end_tokens.should eq ["<turn|>", "<eos>", "<|tool_response>"].map { |token| bpe.specials[token] }
  end

  it "leaves a template without the empty pair of thoughts, or a tokeniser without its tokens, unknown" do
    Serve::ChatTemplate.for(source.gsub("thought\\n<channel|>", ""), bpe).should be_nil
    Serve::ChatTemplate.for(source, BPE.from_json("#{__DIR__}/fixtures/characters/tokenizer.json")).should be_nil
  end
end

describe Serve::ChatTemplate::MuseGlimmer do
  json = JSON.parse(File.read("#{__DIR__}/fixtures/muse_glimmer/chats.json"))
  source, today = json["template"].as_s, Time.parse_local(json["today"].as_s, "%F")
  bpe = BPE.from_json("#{__DIR__}/fixtures/inkling2/tokenizer.json")
  template = Serve::ChatTemplate.for(source, bpe) || raise "no template"
  read = ->(answer : String) do
    reader = template.reader || raise "no reader"
    String.build { |io| bpe.encode(answer).each { |id| io.write(reader.read(id)) } }
  end

  it "renders chats as the published template does, at its default strength or its lowest" do
    template.should be_a Serve::ChatTemplate::MuseGlimmer
    json["chats"].as_a.each do |item|
      template.ids(messages(item), thinking: item["thinking"].as_bool, now: today).should eq bpe.encode(item["text"].as_s)
    end
  end

  it "thinks at the default strength when not told" do
    question = chat({"user", "Hi"})
    template.ids(question, now: today).should eq template.ids(question, thinking: true, now: today)
  end

  it "puts the engine's system message in the model's own" do
    with_own = template.ids(chat({"system", "Be brief."}, {"user", "Hi"}), now: today)
    template.ids(chat({"user", "Hi"}), "Be brief.", now: today).should eq with_own
  end

  it "reads an answer's thoughts and text without their headers" do
    read.call(" to=user<|message|>Paris 🙂.").should eq "Paris 🙂."
    read.call(" to=self<|message|>A city.<|eom|><|start|>assistant to=user<|message|>Paris.").should eq "<think>\nA city.\n</think>\n\nParis."
    read.call(" to=commentary<|message|>Wait.<|eom|><|start|>assistant to=user<|message|>Paris.").should eq "Wait.\n\nParis."
    read.call(" to=self<|message|>A ci").should eq "<think>\nA ci"
    read.call(" to=se").should eq ""
  end

  it "gives the model back the messages it wrote, from the text read" do
    [" to=user<|message|>Paris.<|eot|>",
     " to=self<|message|>A\n\ncity.\n<|eom|><|start|>assistant to=user<|message|>\nParis.<|eot|>",
     " to=self<|message|>A.<|eom|><|start|>assistant to=self<|message|>B.<|eom|><|start|>assistant to=user<|message|>Paris.<|eot|>",
    ].each do |answer|
      question = chat({"user", "Where?"})
      ids = template.ids(question + chat({"assistant", read.call(answer.rchop("<|eot|>"))}), now: today)
      ids.should eq template.ids(question, now: today) + bpe.encode(answer) + bpe.encode("<|start|>assistant")
    end
  end

  it "refuses an empty chat and other roles" do
    [[] of Serve::Message, chat({"tool", "4"})].each { |messages| expect_raises(Serve::RequestError) { template.ids(messages) } }
  end

  it "ends answers at the end of a turn or of the text" do
    template.end_tokens.should eq ["<|eot|>", "<|end_of_text|>"].map { |token| bpe.specials[token] }
  end

  it "leaves a template with other levels of thinking, or a tokeniser without its tokens, unknown" do
    Serve::ChatTemplate.for(source.gsub("'low': 8", "'low': 16"), bpe).should be_nil
    Serve::ChatTemplate.for(source, gemma_tokenizer).should be_nil
  end

  it "runs in an engine, which keeps headers out of what it streams and matches stop strings in the rest" do
    answer_ids = bpe.encode(" to=self<|message|>A city.<|eom|><|start|>assistant to=user<|message|>Paris, France.<|eot|>")
    engine = Serve::Engine.new(Scripted.new(460, answer_ids), bpe, "scripted", template: template)
    streamed = [] of String
    answer = engine.complete(Serve::Request.new("", max_tokens: 64, temperature: 0.0, messages: chat({"user", "Hi"}))) { |text| streamed << text }
    answer.text.should eq "<think>\nA city.\n</think>\n\nParis, France."
    streamed.join.should eq answer.text
    answer.finish_reason.should eq "stop"
    cut = engine.complete(Serve::Request.new("", max_tokens: 64, temperature: 0.0, messages: chat({"user", "Hi"}), stop: [", "]))
    cut.text.should eq "<think>\nA city.\n</think>\n\nParis"
    plain = engine.complete(Serve::Request.new("Hi", max_tokens: 64, temperature: 0.0))
    plain.text.should start_with " to=self<|message|>A city."
  end
end

describe Serve::ChatTemplate do
  chatml = BPE.from_json("#{__DIR__}/fixtures/tokenizer/tokenizer.json")
  mistral = mistral_tokenizer

  it "tells families apart by the published template and the tokeniser" do
    source = CHATS["templates"]["gguf_template"].as_s
    Serve::ChatTemplate.for(nil, chatml).should be_a Serve::ChatTemplate::ChatML
    Serve::ChatTemplate.for("{{ '<|im_start|>user' }}", chatml).should be_a Serve::ChatTemplate::ChatML
    Serve::ChatTemplate.for(source, mistral).should be_a Serve::ChatTemplate::Mistral
    Serve::ChatTemplate.for(nil, mistral).should be_nil
    Serve::ChatTemplate.for(source, chatml).should be_nil
  end

  it "knows no template of another family, nor Mistral's older ones with spaces" do
    Serve::ChatTemplate.for("{{ '<start_of_turn>user' }}", chatml).should be_nil
    Serve::ChatTemplate.for("{{ '[SYSTEM_PROMPT] ' }}{{ '[INST] ' }}", mistral).should be_nil
  end
end

describe "Serve::Engine with a begin token" do
  bpe = BPE.from_json("#{__DIR__}/fixtures/tokenizer/tokenizer.json")
  model = Llama.load("#{__DIR__}/fixtures/tiny_llama")
  start = bpe.specials["<|im_start|>"]

  it "starts a completion's prompt with it, once" do
    engine = Serve::Engine.new(model, bpe, "tiny", begin_token: start)
    plain = Serve::Engine.new(model, bpe, "tiny")
    request = ->(prompt : String) { Serve::Request.new(prompt, max_tokens: 6, temperature: 0.0) }
    expected = plain.complete(request.call("<|im_start|>Hello"))
    engine.complete(request.call("Hello")).should eq expected
    engine.complete(request.call("<|im_start|>Hello")).should eq expected
    expect_raises(Serve::RequestError, /empty/) { engine.complete(request.call("")) }
  end
end

describe "Ministral 3 3B's chats" do
  path = ENV["TENSOMITE_MINISTRAL_GGUF"]? || ""
  if File.exists?(path)
    engine = Serve::Engine.load(path, device: BLAS.default)

    it "encodes them as Hugging Face's tokeniser does the rendered template" do
      today = Time.parse_local(CHATS["today"].as_s, "%F")
      cases = CHATS["chats"].as_a.select { |item| item["template"] == "gguf_template" }
      cases.each { |item| engine.chat_ids(messages(item), today).should eq item["ids"].as_a.map(&.as_i) }
    end

    it "answers in its own words, ending its turn" do
      question = chat({"system", "Answer in one short sentence."}, {"user", "What is the capital of France?"},
        {"assistant", "The capital of France is Paris."}, {"user", "And of Italy?"})
      answer = engine.complete(Serve::Request.new("", max_tokens: 24, temperature: 0.0, messages: question))
      answer.text.should contain "Rome"
      answer.finish_reason.should eq "stop"
    end
  else
    pending "needs TENSOMITE_MINISTRAL_GGUF, Ministral 3 3B's Q8_0 GGUF (see scripts/fetch_ministral_gguf.sh)"
  end
end

describe "Gemma 4 12B's chats" do
  path = ENV["TENSOMITE_GEMMA4_GGUF"]? || ""
  if File.exists?(path)
    engine = Serve::Engine.load(path, device: (GPUS + [BLAS.default]).first)

    it "encodes them as Hugging Face's tokeniser does the rendered template" do
      JSON.parse(File.read("#{__DIR__}/fixtures/gemma4/chats.json"))["chats"].as_a.each do |item|
        engine.chat_ids(messages(item), thinking: item["thinking"].as_bool?).should eq item["ids"].as_a.map(&.as_i)
      end
    end

    it "answers at once, or thinks first when told to" do
      question = chat({"system", "Answer in one short sentence."}, {"user", "What is the capital of France?"},
        {"assistant", "The capital of France is Paris."}, {"user", "And of Italy?"})
      answer = engine.complete(Serve::Request.new("", max_tokens: 24, temperature: 0.0, messages: question))
      answer.text.should contain "Rome"
      answer.text.should_not contain "<|channel>"
      answer.finish_reason.should eq "stop"
      thoughts = engine.complete(Serve::Request.new("", max_tokens: 6, temperature: 0.0, messages: question, thinking: true))
      thoughts.text.should start_with "<|channel>thought\n"
    end
  else
    pending "needs TENSOMITE_GEMMA4_GGUF, Gemma 4 12B's Q4_0 GGUF (see scripts/fetch_gemma4_gguf.sh)"
  end
end

describe "Muse Glimmer 1.5 30B's chats" do
  path = ENV["TENSOMITE_MUSE_GGUF"]? || ""
  if File.exists?(path)
    engine = Serve::Engine.load(path, device: (GPUS + [BLAS.default]).first)

    it "encodes them as Hugging Face's tokeniser does the rendered template" do
      json = JSON.parse(File.read("#{__DIR__}/fixtures/muse_glimmer/chats.json"))
      today = Time.parse_local(json["today"].as_s, "%F")
      json["chats"].as_a.each do |item|
        engine.chat_ids(messages(item), today, thinking: item["thinking"].as_bool).should eq item["ids"].as_a.map(&.as_i)
      end
    end

    it "answers after few thoughts or none, or thinks first when told to" do
      question = chat({"system", "Answer in one short sentence."}, {"user", "What is the capital of France?"},
        {"assistant", "The capital of France is Paris."}, {"user", "And of Italy?"})
      answer = engine.complete(Serve::Request.new("", max_tokens: 256, temperature: 0.0, messages: question, thinking: false))
      answer.text.split("</think>").last.should contain "Rome"
      answer.text.should_not contain "<|"
      answer.finish_reason.should eq "stop"
      thoughts = engine.complete(Serve::Request.new("", max_tokens: 8, temperature: 0.0, messages: question, thinking: true))
      thoughts.text.should start_with "<think>\n"
    end
  else
    pending "needs TENSOMITE_MUSE_GGUF, Muse Glimmer 1.5 30B's Q4_K GGUF (see scripts/fetch_muse_glimmer_gguf.sh)"
  end
end
