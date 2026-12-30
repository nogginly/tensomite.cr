---
name: run-a-model
description: Use when asked to load and run a pretrained GPT-2 or Llama-family model (such as SmolLM2, Ministral 3 or Qwen3), Gemma 4, or Muse Glimmer, with the tensomite shard in Crystal, from safetensors or GGUF files, to generate or stream text, chat with an instruct model, decode many sequences at once, quantise weights to Q8_0, Q4_0 or Q4_1, or serve a model over HTTP with apps/server. Not for training (use train-a-model) or fine-tuning GPT-2 (use finetune-a-model).
---

# Run a pretrained model with tensomite

Tensomite loads GPT-2 and Llama-family models from Hugging Face's files or from GGUF, tokenises with their own BPE vocabularies, and generates text on the CPU, BLAS, Metal or CUDA. In a dependent project the shard is in `lib/tensomite/`; paths below are relative to the tensomite checkout, so prefix them with `lib/tensomite/` there.

## Steps

1. **Add the shard** (`github: nogginly/tensomite.cr` under `dependencies:` in `shard.yml`, then `shards install`), `require "tensomite"` and `include Tensomite`. For speed, also `require "tensomite/blas"` and pass `BLAS.default`, or `require "tensomite/metal"` and `Metal.default` on Apple Silicon, or `require "tensomite/cuda"` and `CUDA.default` in a build with `-Dcuda`.

2. **Get weights.** The scripts skip files already downloaded:

   Script                                       |Downloads
   ---------------------------------------------|--------------------------------------------------------------------
   `scripts/fetch_gpt2.sh models/gpt2`          |GPT-2 small (124M): `model.safetensors`, `vocab.json`, `merges.txt`, `config.json`
   `scripts/fetch_gpt2.sh medium`               |into `models/gpt2-medium`; also `large`, `xl`
   `scripts/fetch_smollm2.sh`                   |SmolLM2-135M-Instruct into `models/smollm2-135m-instruct`
   `scripts/fetch_smollm2_gguf.sh`              |the same as GGUF at F16, Q8_0 and Q4_0
   `scripts/fetch_ministral_gguf.sh`            |Ministral 3 3B Instruct as GGUF at Q8_0 (3.7 GB)
   `scripts/fetch_qwen3_gguf.sh`                |Qwen3 4B as GGUF at Q8_0 (4.3 GB)
   `scripts/fetch_gemma4_gguf.sh`               |Gemma 4 12B as GGUF at Q4_0 (7.2 GB), for `Gemma.load`
   `scripts/fetch_muse_glimmer_gguf.sh`         |Muse Glimmer 1.5 30B as GGUF at Q4_K (15.7 GB), for `MuseGlimmer.load`

3. **Load the model and its tokeniser.**

   ```crystal
   # GPT-2: heads from n_head in config.json (12, 16, 20, 25 for small to XL)
   model = GPT2.load("models/gpt2/model.safetensors", heads: 12, device: BLAS.default)
   bpe = BPE.from_files("models/gpt2/vocab.json", "models/gpt2/merges.txt")

   # Llama family, from a Hugging Face directory or a GGUF file
   model = Llama.load("models/smollm2-135m-instruct", BLAS.default)
   bpe = BPE.from_json("models/smollm2-135m-instruct/tokenizer.json")
   file = GGUF.open("models/smollm2-135m-instruct-gguf/SmolLM2-135M-Instruct-Q8_0.gguf")
   model, bpe = Llama.load(file, BLAS.default), BPE.from_gguf(file)
   ```

4. **Generate.** `generate(prompt_ids, count, sampler, stop)` returns only the new tokens. Without a sampler it is greedy and always the same; a `Sampler` picks at random among the `top_k` likeliest (0 for all), and the same seed gives the same text. `stop:` ends after one of the given ids, which it returns last.

   ```crystal
   ids = bpe.encode("The meaning of life is", special: false)
   puts bpe.decode(model.generate(ids, 20))
   sampler = Sampler.new(temperature: 0.8, top_k: 40, seed: 1)
   puts bpe.decode(model.generate(ids, 20, sampler, stop: [bpe.id?("<|endoftext|>").not_nil!]))
   ```

   Encode text from users with `special: false`, so typed special tokens such as `<|im_end|>` stay plain text.

5. **Stream** by passing a block, which receives each token as it is chosen. A token can end partway through a UTF-8 character, so collect `bpe.decode_bytes([token])` and print only once the bytes decode (`example.cr` does this).

6. **Chat with an instruct model** by writing its template. SmolLM2 uses ChatML and ends a turn at `<|im_end|>`:

   ```crystal
   prompt = bpe.encode("<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n")
   puts bpe.decode(model.generate(prompt, 64, stop: [bpe.specials["<|im_end|>"]]))
   ```

   Here the template's own special tokens must encode as tokens, so this `encode` keeps the default `special: true`; encode the user's words separately with `special: false` when they come from outside.

7. **Many sequences at once.** A batch cache holds a row per sequence; each call appends tokens to any rows and returns each active row's last logits, so the weights are read once a step for all rows. Its buffers take every row's full `capacity` from the first call, so size it to need: 64 rows of 2,048 positions for 8 layers of width 512 take about 4.3 GB.

   ```crystal
   cache = model.new_batch_cache(rows: 32, capacity: 512)
   logits = model.forward_last(appends, cache)   # appends : Array(Array(Int32)), one per row, maybe empty
   cache.reset(3)                                # row 3 starts a new sequence
   ```

   Sampling from `logits` is the caller's, a row at a time (`Sampler#pick(row_values)`).

8. **Quantise** to cut memory and speed up the CPU: `model.quantize(DType::Q8_0)` quantises every `Linear`; add `embeddings: true` for the tables too, at more cost in quality. Q8_0 costs almost nothing (KL 0.005 nats a token on SmolLM2), Q4_0 noticeably more. Save with a `.gguf` path to keep the block formats; a quantised GGUF from llama.cpp loads as it is. `TENSOMITE_THREADS` sets the CPU threads for quantised products.

9. **Serve over HTTP** with `apps/server`, an OpenAI-style completions and chat API that streams:

   ```sh
   crystal build --release -o bin/server lib/tensomite/apps/server/server.cr
   bin/server --model models/gpt2 --device blas          # http://127.0.0.1:8080
   bin/server chat --model models/smollm2-135m-instruct --temperature 0
   ```

   To serve a model in an app of your own, `require "tensomite/serve"` and call `Serve::Engine.load(path, device: device)`, then `engine.complete(Serve::Request.new(prompt, max_tokens: 64)) { |text| print text }`; `messages:` with `Serve::Message`s makes it a chat, in ChatML, Qwen3's, Gemma 4's, Muse Glimmer's or Mistral's template as the model publishes it; `thinking: false` has Qwen3 answer without thinking first, and `thinking: true` has Gemma 4 think; `temperature:`, `top_k:`, `top_p:` and `min_p:` set the sampling.

10. **Build with `--release`.** Debug builds of tensor code are far slower.

## A complete program

`skills/run-a-model/example.cr` loads a GPT-2 directory, a Llama-family directory or a GGUF file, prints a greedy continuation and streams a sampled one: `crystal run --release example.cr -- models/gpt2 "The meaning of life is"`.

## Limits

- Byte-level BPE tokenisers (GPT-2's kind, with or without SmolLM2's digit rule, and GPT-4-style `Split` tokenisers) and Gemma's, over characters; any other raises rather than encoding wrongly. A `tiktoken` tokeniser converts with `scripts/tiktoken_to_json.py`.
- Weights load in `F32` by default. `GPT2.load(path, dtype: DType::BF16)`, `Llama.load(dir, dtype: DType::BF16)` or `model.to(DType::BF16)` keep them, the activations and the KV cache in half the memory, with `F32` logits; on the CPU such a model decodes several times slower, on CUDA and Metal it reads half the bytes. Quantised weights stay in their block formats, and a quantised model computes in `F32`.
- The server runs one request at a time.
- Muse Glimmer thinks first at full strength, between `<think>` and `</think>`: give it thousands of `max_tokens`, or `thinking: false` for its lowest strength. Give its `new_cache` a capacity, since its context is 1,048,576 positions.
- A Gemma 4 or Muse Glimmer cache from `new_cache(capacity)` keeps only the latest positions in the layers that see no further back; `new_cache(capacity, whole: true)` keeps them all, for `cache.rewind(length)`, at about four times the memory for 8,192 positions. Other models' caches always rewind.
- Results repeat exactly run to run on each device; different devices can differ in the last bits of the logits, which can change a greedy choice between two near-equal tokens.

## Where to read more

- `GUIDE.md`: "Pretrained models: GPT-2" and "Pretrained models: Llama family", including tokenisers, the batch cache and quantisation.
- `apps/server/README.md`: the server's options, HTTP API and chat handling.
- `skills/finetune-a-model/SKILL.md`: fine-tune GPT-2 and serve the result.
