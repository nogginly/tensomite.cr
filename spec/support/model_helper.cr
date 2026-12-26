require "../spec_helper"
require "json"

# Reference outputs from scripts/make_fixtures.py: PyTorch's model run on the
# same weights and Hugging Face's tokenizers on the same tokeniser.
record ModelExpected, prompt : String, prompt_ids : Array(Int32), logit_rows : Array(Int32),
  logits : Array(Array(Float32)), greedy : Array(Int32) do
  def self.read(path : String) : ModelExpected
    json = JSON.parse(File.read(path))
    ints = ->(any : JSON::Any) { any.as_a.map(&.as_i) }
    new(json["prompt"].as_s, ints.call(json["prompt_ids"]), ints.call(json["logit_rows"]),
      json["logits"].as_a.map { |row| row.as_a.map(&.as_f.to_f32) }, ints.call(json["greedy"]))
  end

  # Returns the largest absolute difference between the expected rows and *logits*.
  def error(logits : Tensor) : Float32
    width = logits.shape[1]
    values = logits.to_a(Float32)
    logit_rows.zip(logits_expected).max_of do |row, want|
      want.each_with_index.max_of { |value, col| (values[row * width + col] - value).abs }
    end
  end

  private def logits_expected : Array(Array(Float32))
    logits
  end
end

# Runs *ids* one position at a time and returns the logits of every position.
def decode_one_by_one(model : Generative, ids : Array(Int32)) : Array(Float32)
  cache = model.new_cache(ids.size)
  ids.flat_map { |id| model.forward([id], cache).to_a(Float32) }
end
