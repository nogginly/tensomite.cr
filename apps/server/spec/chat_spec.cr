require "spec"
require "http/client"
require "../src/http"

include Tensomite

LLAMA_GGUF = "#{__DIR__}/../../../spec/fixtures/tiny_llama/model.gguf"

private def post_chat(url : String, body) : HTTP::Client::Response
  HTTP::Client.post("#{url}/v1/chat/completions", headers: HTTP::Headers{"Content-Type" => "application/json"}, body: body.to_json)
end

describe "Server::Handler chatting" do
  engine = Serve::Engine.load(LLAMA_GGUF, nil, CPU.default)
  question = [Serve::Message.new("user", "What is 12 + 345?")]
  server = HTTP::Server.new(Server::Handler.new(engine))
  address = server.bind_tcp("127.0.0.1", 0)
  spawn { server.listen }
  url = "http://#{address}"
  body = {messages: [{role: "user", content: "What is 12 + 345?"}], max_tokens: 8, temperature: 0}

  it "answers a chat completion with the assistant's message" do
    response = post_chat(url, body)
    response.status_code.should eq 200
    json = JSON.parse(response.body)
    json["object"].should eq "chat.completion"
    json["choices"][0]["message"]["role"].should eq "assistant"
    expected = engine.complete(Serve::Request.new("", max_tokens: 8, temperature: 0.0, messages: question))
    json["choices"][0]["message"]["content"].should eq expected.text
    json["usage"]["prompt_tokens"].should eq expected.prompt_tokens
  end

  it "streams deltas, the first naming the role, then the finish reason and [DONE]" do
    response = post_chat(url, body.merge({stream: true}))
    events = response.body.split("\n\n", remove_empty: true).map(&.lchop("data: "))
    events.last.should eq "[DONE]"
    chunks = events[0...-1].map { |event| JSON.parse(event) }
    chunks.first["object"].should eq "chat.completion.chunk"
    chunks.first["choices"][0]["delta"]["role"].should eq "assistant"
    chunks.last["choices"][0]["delta"].as_h.should be_empty
    text = chunks[0...-1].map(&.["choices"][0]["delta"]["content"].as_s).join
    text.should eq engine.complete(Serve::Request.new("", max_tokens: 8, temperature: 0.0, messages: question)).text
  end

  it "samples with top_p and min_p" do
    likeliest = JSON.parse(post_chat(url, body).body)["choices"][0]["message"]["content"]
    [{0, 0}, {1, 1}].each do |(top_p, min_p)|
      answer = JSON.parse(post_chat(url, body.merge({temperature: 1, top_p: top_p, min_p: min_p})).body)
      answer["choices"][0]["message"]["content"].should eq likeliest
    end
    post_chat(url, body.merge({top_p: 1.5})).status_code.should eq 400
    post_chat(url, body.merge({min_p: "a"})).status_code.should eq 400
  end

  it "reads whether to think from chat_template_kwargs" do
    thinking = ->(kwargs : String) do
      json = %({"messages": [{"role": "user", "content": "Hi"}], "chat_template_kwargs": #{kwargs}})
      Server.parse_chat_request(JSON.parse(json))[0].thinking
    end
    thinking.call(%({"enable_thinking": false})).should be_false
    thinking.call(%({"enable_thinking": true})).should be_true
    ["{}", "null", %({"enable_thinking": null})].each { |kwargs| thinking.call(kwargs).should be_nil }
    ["1", %({"enable_thinking": "no"})].each { |kwargs| expect_raises(Serve::RequestError) { thinking.call(kwargs) } }
  end

  it "rejects malformed chats with 400" do
    post_chat(url, {messages: [] of String}).status_code.should eq 400
    post_chat(url, {messages: [{role: "robot", content: "hi"}]}).status_code.should eq 400
    post_chat(url, {messages: [{role: "user"}]}).status_code.should eq 400
    post_chat(url, {prompt: "hi"}).status_code.should eq 400
  end
end
