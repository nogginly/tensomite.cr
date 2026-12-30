# tensomite.cr

A small pure-Crystal tensor maths runtime with a minimal native seam to BLAS and the GPU.

Tensomite gives Crystal lazy tensors with automatic gradients, for training models and running them. Its kernels run on the CPU, written in Crystal, through BLAS (Accelerate or OpenBLAS), on Apple GPUs through Metal, or on NVIDIA GPUs through CUDA, and repeat their results exactly from run to run.

It loads GPT-2 and Llama-family models, such as SmolLM2, Ministral 3 and Qwen3, and Gemma 4, from Hugging Face's safetensors files, whole or in shards (`F32`, `F16` or `BF16`, with `tokenizer.json`) and from GGUF files, and Muse Glimmer 1.5 from a GGUF file, and reads `tiktoken` tokenisers converted by a script. Weights can be quantised to `Q8_0`, `Q4_0` or `Q4_1`, with ggml's bytes, and multiplied in those formats on every device; on the CPU, quantised decoding runs on all cores.

```crystal
require "tensomite"
include Tensomite

x = Tensor.from([1, 2, 3].map(&.to_f32), [3])
loss = (x * x).sum
Tensomite.grad(loss, [x]).first.to_a(Float32)   # => [2.0, 4.0, 6.0]
```

## Using it

- [User's guide](GUIDE.md): the API, with small examples.
- [Tutorial](TUTORIAL.md): train a tiny network to multiply, then use it.
- `examples/shakespeare.cr` trains a character-level GPT; `examples/gpt2_diagram.cr` draws GPT-2's structure; `examples/fit_trajectory.cr` recovers a ball's drag and launch speed by differentiating through a simulation of its flight, no neural network involved.
- `require "tensomite/core"` brings the tensors, gradients and devices alone, for work without neural networks; `tensomite/serve` adds an engine for completions and chats ([what to require](GUIDE.md#installing)).
- [`apps/server`](apps/server/README.md) serves GPT-2, Llama-family, Gemma 4 and Muse Glimmer models over HTTP, in an OpenAI-style API, and chats in the terminal.
- [`apps/finetune`](apps/finetune/README.md) fine-tunes GPT-2 on a text, with checkpoints that resume bit for bit.
- [Task guides](skills/README.md): `use-tensomite` for tensors, gradients and devices, `train-a-model`, `run-a-model` for pretrained models and serving, and `finetune-a-model`, each with a working example. They are also Agent Skills, which a coding agent such as Claude Code can install from `lib/tensomite/skills/`.

## Working on it

- [`PLAN.md`](PLAN.md): goals, milestones, and an index of decisions.
- [`DECISIONS.md`](DECISIONS.md): every decision in full, with its reasoning and measurements.
- [`DESIGN.md`](DESIGN.md): how it works, and its measured performance.
- [`DEVELOPMENT.md`](DEVELOPMENT.md): setup, commands, conventions and workflow.
- [`HANDOFF.md`](HANDOFF.md): where things stand, for the next session.
- [`faq/`](faq/README.md): short questions and answers on how and why it works, grouped by theme.

Licensed under the MPL-2.0.
