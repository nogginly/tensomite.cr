# Tensomite: development

A guide for maintaining tensomite, fixing bugs and adding features. `DESIGN.md` explains how the code works, `PLAN.md` explains where it's going, and `HANDOFF.md` says where things stand and how we work.

## Setup

1. **Install Crystal 1.22 or later**, which includes `shards`. On macOS, use `brew install crystal`.
2. **Install a BLAS library** for the `BLAS` device, which the specs use. macOS already has Accelerate. On Debian or Ubuntu, `sudo apt-get install libopenblas-dev`.
3. **Install development dependencies:** `shards install`.
4. **Build the linter:**

   ```sh
   mkdir -p bin && cp lib/ameba/bin/ameba.cr bin && crystal build -o bin/ameba bin/ameba.cr
   ```

   If you use [`ops`](https://github.com/nickthecook/ops), `ops up` does steps 3 and 4 from `ops.yml`.

## Everyday commands

Task                                         |Command                                                          |With `ops`                                              
---------------------------------------------|-----------------------------------------------------------------|--------------------------------------------------------
Run specs                                    |`crystal spec`                                                   |`ops test_specs`                                        
Run the core's specs with nothing else loaded|`scripts/spec_core.sh`                                           |`ops test_core`                                         
Run the apps' specs                          |`crystal spec apps/server/spec apps/finetune/spec`               |`ops test_apps`                                         
Lint                                         |`bin/ameba src/ spec/ bench/ examples/ apps/ skills/`            |`ops lint` (all but `bench/`)                           
Check formatting                             |`crystal tool format --check src spec bench examples apps skills`|                                                        
Fix formatting                               |`crystal tool format src spec bench examples apps skills`        |                                                        
Build the apps                               |`shards build --release`, into `bin/`                            |`ops br` into `bin/release/`, `ops bd` into `bin/debug/`
Build for this CPU                           |`shards build --release --mcpu=native`, into `bin/`              |`ops bn` into `bin/native/`                             
Run the server app                           |`bin/release/server …`                                           |`ops run-server …` builds, then runs it                 
Everything before a PR                       |all of the above but building                                    |`ops test` (specs, the core's alone, apps' and lint)    

All three must be clean before a PR.

**Building for this CPU.** Builds are portable by default: they run on any CPU of the target's architecture. `--mcpu=native` lets LLVM use every instruction, and tune for the core, of the machine that builds, so the binary may not run on an older CPU of the same architecture. On SmolLM2-1.7B at Q4_0, it decodes on the CPU 11% faster on the GB10 and 17% faster on the M5 Pro, with all threads (Decision DE). `ops bn` builds the apps so into `bin/native/`, `ops run-native-server` builds and runs the server so, and `ops run-native` runs a source file so, as `ops run-native bench/profile_decode_cpu.cr -- MODEL`.

Benchmarks live in `bench/` and examples in `examples/`. Both run in release mode, for example `crystal run --release bench/matmul.cr`. CI type-checks, formats and lints them with everything else, but does not run them. `bench/dispatch_metal.cr` times a chain of small additions and quantised products of growing size on Metal, to separate the cost of a dispatch from the cost of a product. `bench/prefill.cr` times a long prompt in pieces of several sizes, with each one's peak memory, on a Llama-family model you name (`-- MODEL metal 4096`). `bench/batched_decode.cr` times batched decoding against the number of rows on a 20M-parameter Llama with random weights (`-- metal`, `-- blas`, or `-- cuda` in a `-Dcuda` build), and with `--profile ROWS` on Metal or CUDA profiles a step of that many rows. `bench/indexing.cr DEVICE` times dense, strided and broadcast reads, reductions and a matmul, the baseline for 64-bit sizes (Decision EE). `scripts/time_builds.sh PROGRAM [FLAGS]` times a program's builds, cold, warm and after an edit, for `--release` and `-O3` (see "Building" in `DESIGN.md`'s baselines). `bench/train_gpt2.cr` fine-tunes a pretrained GPT-2 on a text file for a few steps and reports a step's milliseconds, tokens a second and memory, with `--dtype BF16` or `F16` to train in 16 bits and `--profile N` on Metal or CUDA. `bench/attention.cr` trains a small random GPT-2 at contexts up to 2,048 and reports each step's time and peak memory, with `--band` for band attention; `bench/band_attention.cr` times one layer's attention as band ops, flash and the composite, with a window as its second argument, and with `--profile T` on Metal or CUDA times each op. `bench/code_eval.cr` compares GPT-2 models on completing methods held out of a `finetune` run on a code corpus (see `apps/finetune/README.md`), and `scripts/compare_first_lines.py` lists the methods where two models' first lines differ in its `--verbose` output. Apps live in `apps/`, each with its own specs, which CI runs: `crystal spec apps/server/spec apps/finetune/spec`. Each is a `shards` target in `shard.yml`, so `shards build` builds it into `bin/`; with `ops`, release builds go to `bin/release/` and debug builds to `bin/debug/`.

**Training on Tiny Shakespeare** (the M5 exit):

```sh
scripts/fetch_shakespeare.sh
crystal build --release examples/shakespeare.cr -o shakespeare
./shakespeare --steps 2000
```

`--help` lists the model and training options. `--device cuda --profile 10`, in a build with `-Dcuda`, or `--device metal --profile 10`, on Apple Silicon, profiles ten training steps and exits, printing the report `bench/profile_decode_cuda.cr` and `bench/profile_decode.cr` print for GPT-2 (see "Profiling" in `DESIGN.md`). `--device` picks `cpu`, `blas` (the default), `metal` on Apple Silicon, or `cuda` in a build with `-Dcuda` (`crystal build --release -Dcuda examples/shakespeare.cr -o shakespeare`). The trainer calls `GC.collect` after each step, so that the step's buffers return to the device's pool (see "Buffer pool" in `DESIGN.md`) before the next step allocates. `GC_UNMAP_THRESHOLD=0` still saves a few per cent on Linux, by keeping the collector from returning freed pages to the system.

**High system time is OpenBLAS, not the collector.** OpenBLAS's worker threads busy-wait between calls, so `time` reports several times the wall time in `user` and `sys`. `OPENBLAS_NUM_THREADS=1` removes it, at little cost to the wall time of these small models.

**Random order.** `ops test_specs`, `ops test_apps` and CI run `crystal spec --order random`, which ends with `Randomized with seed: N`. To replay that order, as when a failure appears only sometimes, run `crystal spec --order N` with the same files. A failure that comes and goes under one seed depends on something else, such as when the garbage collector runs.

## Continuous integration

`.github/workflows/ci.yml` runs on every push to `main` and on every pull request, whatever its base, so stacked PRs are checked too. It runs on Linux, with OpenBLAS installed, and on macOS, with Accelerate:

Step                                           |Linux|macOS
-----------------------------------------------|-----|-----
`crystal spec --release`, and the apps' specs  |yes  |yes  
The core's specs alone (`scripts/spec_core.sh`)|yes  |yes  
Type-check `bench/`, `examples/`               |yes  |yes  
Cross-compile the Metal path                   |yes  |     
CUDA specs on the host stub                    |yes  |     
Formatting check                               |yes  |     
`bin/ameba src/ spec/ bench/ examples/`        |yes  |     

- **Crystal is pinned** in the job matrix (currently 1.22.0). Bump it there, together with `crystal:` in `shard.yml` when the minimum changes.
- **The cache** holds `lib/`, `shard.lock` and `bin/ameba`. Its key combines the OS, the Crystal version and a hash of `shard.yml`. `shard.lock` is not committed (this is a library), so `shard.yml` stands in for it. The Crystal version is in the key because `bin/ameba` is compiled with it.

## Layout

```
src/tensomite.cr            the core, then modules, optimisers, model files and models
src/tensomite/core.cr       tensors, gradients and host devices alone; defines VERSION
src/tensomite/errors.cr     error classes
src/tensomite/dtype.cr      DType
src/tensomite/view.cr       View: shape, strides, offset
src/tensomite/device.cr     Buffer and Device interfaces
src/tensomite/node.cr       Op, Node and AttentionForm
src/tensomite/tensor.cr     Tensor: construction, views, transfers, reading data
src/tensomite/tensor/       Tensor ops by kind: elementwise, reduce, structural, composite, quantised
src/tensomite/scheduler.cr  realisation
src/tensomite/autograd.cr   Tensomite.grad and the chain rule for every op
src/tensomite/scope.cr      Tensomite.scope and Scope
src/tensomite/diagram.cr    Tensor#to_mermaid: graphs and summaries as Mermaid
src/tensomite/module.cr     Parameter, Init, Module and Layer
src/tensomite/modules.cr    Linear, Embedding, LayerNorm, Activation, Sequential
src/tensomite/builder.cr    Builder and Sequential.build: built-in modules with shared settings
src/tensomite/kernel.cr     the Tensomite.kernel macro and the Kernel class
src/tensomite/kernels.cr    the kernels tensomite's own ops use: gelu and AdamW's steps
src/tensomite/buffer_pool.cr  BufferPool
src/tensomite/optim.cr      SGD and AdamW
src/tensomite/dropout.cr    Dropout: seeded masks for a forward pass
src/tensomite/maths.cr      Maths: exp, log and tanh in pure Crystal, so host loops vectorise
src/tensomite/f16.cr, bf16.cr   F16 and BF16: half-precision values, converted to and from F32
src/tensomite/quant.cr      Quant: block formats, the oracle and threaded quantised matmul, gathers
src/tensomite/profile_report.cr  ProfileReport: the GPU profilers' Markdown tables
src/tensomite/cuda.cr       opt-in CUDA (-Dcuda): versions, GPUs, NVRTC, contexts, the device
src/tensomite/cuda/         lib.cr (libcuda and libnvrtc), prelude.cu, blocks.cu, kernels.cu and matrix_units.cu (CUDA C++ source), report.cr (profiles)
src/tensomite/devices/      host.cr (shared host kernels), then one file per pure-Crystal device
src/tensomite/blas.cr       opt-in BLAS binding and device; not required by src/tensomite.cr
src/tensomite/metal.cr      opt-in Metal device (Apple Silicon); not required by src/tensomite.cr
src/tensomite/metal/        objc.cr (Objective-C runtime calls), kernels.metal and prelude.metal (MSL source)
src/tensomite/mapped_file.cr, safetensors.cr, gguf.cr   weight loading
src/tensomite/bpe.cr, sampler.cr               tokeniser and sampling
src/tensomite/serve.cr      opt-in Serve::Engine: completions and chats, streamed as text
src/tensomite/serve/        chat_template.cr (chats to token ids, a class per family of models)
src/tensomite/models/       one file per model architecture, and generative.cr: the cache, forward and generate they share
spec/                       specs, one file per type or kind of op
spec/fixtures/              reference outputs and small reference files (see below)
scripts/                    fixture generation, model download, document checks, emulate_metal/ (Metal kernels on the CPU) and cuda_stub/ (CUDA builds without a driver)
bench/                      benchmarks, run with --release
examples/                   programs using the library, such as training on Shakespeare and TUTORIAL.md's multiply.cr
apps/server/                an HTTP server and CLI on Serve::Engine, with its own specs (apps/server/README.md)
apps/finetune/              fine-tunes a pretrained GPT-2 on a text file, with checkpoints to resume (apps/finetune/README.md)
faq/                        a page per understanding check (Q-A, Q-B, ...), grouped by theme in faq/README.md
models/, data/              downloaded weights and datasets (git-ignored)
```

## Reference fixtures

Model specs compare tensomite against Hugging Face `transformers` and PyTorch on the same files. The fixtures are generated once by `scripts/make_fixtures.py` and committed, so specs and CI need no Python.

Fixture             |Contents                                                                                                                                                         |Needs                                                   
--------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------
`tiny_gpt2/`        |a small trained byte-level BPE vocabulary, a random 2-layer GPT-2 (160 KB), and `expected.json`                                                                  |PyPI packages only                                      
`gpt2/`             |`expected.json` only; the weights are downloaded, not committed                                                                                                  |GPT-2 small from Hugging Face                           
`tiktoken/`         |a small tiktoken BPE with the GPT-4-style split pattern, converted to `tokenizer.json`, and the ids tiktoken gives                                               |`tiktoken` and `tokenizers`                             
`tekken/`           |a small BPE with Mistral's Tekken pre-tokeniser, and the ids Hugging Face's `tokenizers` gives                                                                   |`tokenizers`, 0.23 or earlier                           
`characters/`       |a small BPE over characters with byte fallback, its merges ranked out of order as Gemma's are, and the ids `tokenizers` gives                                    |`tokenizers`                                            
`tiny_gemma/`       |a random 4-layer Gemma 4 with a window of 8 positions, as safetensors and GGUF, and its logits past the window                                                   |`torch`, `transformers`, `gguf` and `tokenizers`        
`gemma4/`           |the ids Gemma 4's own tokeniser gives, its chat template (Apache 2.0) and chats as it renders them, and the 12B model's greedy continuation of one               |its `tokenizer.json` and template, and its files (24 GB)
`inkling2/`         |a small BPE with Muse Glimmer's pre-tokeniser, and the ids `tokenizers` gives                                                                                    |`tokenizers`                                            
`tiny_muse_glimmer/`|a random 4-layer Muse Glimmer with a window of 8 positions, as GGUF, and its logits past the window                                                              |`torch`, `transformers`, `gguf` and `tokenizers`        
`muse_glimmer/`     |Muse Glimmer's chat template (Apache 2.0) and chats as it renders them, and the 30B model's greedy continuation of one chat, in `F32` from its `Q4_K` weights    |its GGUF file (15.7 GB) and `tokenizer.json`            
`tiny_ministral/`   |a random 2-layer Ministral 3 whose prompt passes its original context of 16 twice, its logits, and YaRN's frequencies and query scales for the 3B model          |`torch` and `transformers`                              
`ministral/`        |the ids Ministral 3's own tokeniser gives, and `chats.json`: its two published chat templates (Apache 2.0) and chats as they render them                         |its `tokenizer.json` and templates, and `transformers`  
`tiny_qwen3/`       |a random 2-layer Qwen3 in three shards and as GGUF, its logits, and a small BPE with Qwen's pre-tokeniser and NFC, with the ids Hugging Face's `tokenizers` gives|`torch`, `transformers`, `gguf` and `tokenizers`        
`qwen3/`            |the ids Qwen3's own tokeniser gives, its chat template (Apache 2.0) and chats as it renders them, and the 4B model's greedy continuation of one                  |Qwen3-4B's files (8 GB), `torch` and `transformers`     
`sampling/`         |the tokens `transformers` leaves to draw from after a temperature, top-k, top-p and min-p                                                                        |`torch` and `transformers`                              

`expected.json` holds a Unicode tokeniser corpus and its ids, a prompt and its ids, reference logits, and the greedy continuation. The tiny tokeniser's ids are checked against both Hugging Face's Rust tokeniser and transformers' Python port of GPT-2's original one before they are written.

Running the specs needs no Python: the fixtures are committed, and only GPT-2 small's weights are downloaded (below). To regenerate the fixtures:

1. **Create a Python environment** with a Python that PyTorch publishes wheels for. 3.13 was used here; a newer release such as 3.15 can have none yet, and pip then reports "no matching distribution found for torch": `python3.13 -m venv .venv && .venv/bin/pip install torch transformers tokenizers safetensors`.
2. **Tiny fixtures:** `.venv/bin/python scripts/make_fixtures.py tiny`.
3. **GPT-2 small fixtures:** `scripts/fetch_gpt2.sh models/gpt2`, then `.venv/bin/python scripts/make_fixtures.py gpt2 models/gpt2`.
4. **tiktoken fixture:** `.venv/bin/pip install tiktoken`, then `.venv/bin/python scripts/make_fixtures.py tiktoken`. It converts with `scripts/tiktoken_to_json.py`, the same script that converts a tiktoken tokeniser for use with tensomite.

The GPT-2 small specs (the M4 exit) run only when `TENSOMITE_GPT2_DIR` names a directory holding the downloaded files and `spec/fixtures/gpt2/expected.json` exists; otherwise they are pending. CI downloads GPT-2 small, cached. Run them with `--release`: a debug build takes about 6 minutes, and a release build about 1 minute plus compilation.

```sh
scripts/fetch_gpt2.sh models/gpt2
TENSOMITE_GPT2_DIR=models/gpt2 crystal spec --release
```

The Ministral 3 specs run only when `TENSOMITE_MINISTRAL_GGUF` names its GGUF file, a 3.7 GB download that CI does not make:

```sh
scripts/fetch_ministral_gguf.sh
TENSOMITE_MINISTRAL_GGUF=models/ministral-3-3b-instruct-gguf/Ministral-3-3B-Instruct-2512-Q8_0.gguf crystal spec --release spec/gguf_spec.cr spec/chat_template_spec.cr
```

The Qwen3 specs run the 4B model against `transformers`, from its GGUF file (4.3 GB) or its shards (8 GB), when either variable is set:

```sh
scripts/fetch_qwen3_gguf.sh
TENSOMITE_QWEN3_GGUF=models/qwen3-4b-gguf/Qwen3-4B-Q8_0.gguf crystal spec --release spec/gguf_spec.cr
scripts/fetch_qwen3.sh
TENSOMITE_QWEN3_DIR=models/qwen3-4b crystal spec --release spec/gguf_spec.cr
```

Gemma 4's specs run the 12B model from its GGUF file (7.2 GB) against `transformers`' greedy tokens, and check its tokeniser from `tokenizer.json` (32 MB):

```sh
scripts/fetch_gemma4_gguf.sh
TENSOMITE_GEMMA4_GGUF=models/gemma-4-12b-it-gguf/gemma-4-12B-it-Q4_0.gguf crystal spec --release spec/gemma_spec.cr spec/chat_template_spec.cr
mkdir -p models/gemma-4-12b-it && curl -fL -o models/gemma-4-12b-it/tokenizer.json https://huggingface.co/google/gemma-4-12B-it/resolve/main/tokenizer.json
TENSOMITE_GEMMA4_DIR=models/gemma-4-12b-it crystal spec --release spec/tokenizer_json_spec.cr
```

Muse Glimmer's spec runs the 30B model from its GGUF file (15.7 GB) against `transformers`' greedy tokens. It needs about 20 GB of memory:

```sh
scripts/fetch_muse_glimmer_gguf.sh
TENSOMITE_MUSE_GGUF=models/muse-glimmer-1.5-30b-gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf crystal spec --release spec/muse_glimmer_spec.cr spec/chat_template_spec.cr
```

Benchmarks of model speed depend only on shapes, so `bench/gpt2.cr` can run on any weights with GPT-2 small's shapes, such as a randomly initialised `GPT2LMHeadModel(GPT2Config())` saved with `save_pretrained`.

To check that a change leaves a model's arithmetic alone, run `bench/gpt2_digest.cr` on the same weights before and after: it prints one SHA-256 digest of the logits per device, over a prefill and 8 decoded tokens, so equal digests mean equal bits. It takes GPT-2's safetensors file or a Llama-family model's directory, with `--dtype BF16` or `F16` to load it so. To compare against main without switching branches, run it, then `git checkout origin/main -- src`, run it again, and `git checkout HEAD -- src`.

## Conventions

### Code

- **Comments document the API and its outcomes:** what a type is, and what a method returns or does. Inside a function, a comment describes the steps of the algorithm, as a numbered list when there are several. Comments never record history or how the code came to be. That belongs in commit messages, and in `PLAN.md` when it affects future contributors.
- **Check eagerly.** Any shape, dtype or device check that can run when an op is built must run there, not in a kernel. See "Error timing" in `DESIGN.md`.
- **Raise tensomite errors** (`ShapeError`, `DTypeError`, `DeviceError`, `ExecutionError`, or `Error`) with a message naming the values involved, such as `"cannot expand [3] to [4]"`.
- **Prefer composites to new primitives.** If an op can be built from existing `Op`s at acceptable cost, write it as a `Tensor` method in `tensor/composite.cr`. Every primitive costs a kernel on every device.
- **The core stands alone.** Nothing `src/tensomite/core.cr` requires may use a module, optimiser, model file or model. Crystal type-checks only the methods a program calls, so building the core proves little; `scripts/spec_core.sh` runs the specs that need no more than the core with `-Dcore`, which makes `spec_helper.cr` load it alone. A new spec of tensors or devices joins its list.
- **Native code stays behind an opt-in `require`.** A file that binds a C library (`lib ... end` with `@[Link]`) is not required by `src/tensomite.cr`, so users who don't need it never link it. `tensomite/blas` is the first.
- **Avoid `not_nil!`** (ameba flags it). Use an accessor that raises a meaningful error instead, such as `Node#buffer!`.

### Crystal gotchas met so far

- **Finalizers can run on another thread,** concurrently with the main fiber: in Crystal 1.22 the execution-context monitor thread invokes them when it allocates. Anything a finalizer touches needs an atomic guard, and must never wait for it, because a finalizer can also interrupt the holder on its own thread (see `BufferPool`).
- **`out` is a reserved word** (used for C out-parameters). Don't use it as a variable name. Kernels use `dst`.
- **Array literals mixing types become unions.** `[1f32, 2, 3]` is `Array(Float32 | Int32)`, which `Tensor.from` rejects. In specs, use the `f32(1, 2, 3)` helper. Elsewhere, use `[1, 2, 3].map(&.to_f32)`.
- **`Bytes#unsafe_slice_of(T)`** reinterprets a buffer's bytes as `Slice(T)` without copying. It works for structs too: a packed block struct of 18 bytes reads straight out of a buffer.
- **Kernels loop over `Slice`, never `Array`.** LLVM vectorises loops over a `Slice` but not over an `Array`, whose size and pointer it must re-read after every store. Float sums don't vectorise either way, because that would reorder additions. See "No portable SIMD" in `PLAN.md`.
- **Crystal has no `Float16`.** Half-precision values need tensomite's own `UInt16`-backed type (Decision N).
- **Instance variables assigned inside a block are not seen as initialised.** `File.open(path) do |file| @size = … end` leaves `@size` nilable. Open the file without a block and close it explicitly, or assign outside the block.
- **`Reference` cannot be used in a union.** `@owner : Reference?` does not compile; name a concrete class, as `HostBuffer` does with `MappedFile?`.
- **Unicode-aware regexes need `Regex::Options::UCP`.** Without it `\s`, `\w` and `\d` match ASCII only, while `\p{L}` and `\p{N}` work either way.
- **Crystal cannot `require` an absolute path.** Scripts outside the repo cannot load it by path. Put a temporary script inside the repo, relative to `src/`, and delete it afterwards.
- **Class variables are shared with subclasses.** A `class_getter default : CPU` on `CPU` stops a subclass from declaring its own `default` of another type. That is why `CPU` and `SimDiscrete` are siblings under `HostDevice` rather than parent and child.
- **Indexing a `Slice` in a loop stops it vectorising,** because each access carries a bounds check that can raise. In hot loops, check the first and last positions once, then index `slice.to_unsafe + offset` (see `HostDevice#binary`). Measure the loop afterwards: a call LLVM cannot inline, such as one into libm, also stops vectorisation, which is why host kernels use `Tensomite::Maths`.
- **Generic kernels compile every branch for every dtype.** `Math.exp(x)` on an `Int32` returns `Float64`, which does not fit a `Slice(Int32)`. Wrap results in `T.new(...)` so the code compiles, and reject float-only ops when they are called, so integer kernels never run them.
- **`Void*` is a type, not an expression.** Pass `Pointer(Void)` where a type is an argument, as in `ObjC.send(Pointer(Void), …)`.
- **The macro language is small.** `ArrayLiteral` has no `pop`, `reverse` or `index`: use `last` with a slice (`a[0...-1]`), a loop over indices, or a `HashLiteral`. An empty array literal passed to another macro needs a type (`[] of String`). There is no recursion that returns a value and no `while`, so tree walks use an explicit stack in a bounded `for` loop, as `Tensomite.kernel` does.
- **One C symbol, one signature.** A `lib` cannot declare `objc_msgSend` twice with different arguments, even under different Crystal names. Cast the function's address to a typed `Proc` instead, as `ObjC.send` does. A proc literal needs parentheses before `.pointer`: `(->LibObjC.objc_msgSend).pointer`.
- **Methods are type-checked only when called.** A new `Tensor` method with a type error compiles silently until a spec calls it, so every new method needs a spec.

### Specs

- **Expected values are worked out by hand,** never produced by tensomite itself. Write the intermediate result in a comment above the assertion, for example `# a.T + b = [[11, 24], [32, 45], [53, 66]]`, so a reviewer can check the arithmetic.
- **Transcendental values come from an independent reference,** Python's `math` module, in float64, and are compared with `expect_close` (tolerance 1e-6 by default). Say so in a comment at the top of the spec file.
- **Op specs run on every device.** Wrap them in `DEVICES.each do |device| … end` and build inputs with `tensor(device, shape, data)`. `DEVICES` holds `CPU`, `SimDiscrete` and `BLAS`. Results must be identical on all of them for the small integer inputs these specs use, so the same expectations apply. Comparisons on random data, where `BLAS` legitimately differs in the last bits, go in the device's own spec with a tolerance, as in `blas_spec.cr`. Device-specific behaviour, such as transfer counts, goes in `device_spec.cr`.
- **Tensors over 2 GiB are tested only on request.** `spec/big_tensor_spec.cr` creates, writes, sums and reads a 3 GiB tensor on every device, saves and loads it as safetensors and GGUF, and multiplies, gathers, saves and loads a 2.2 GB `Q8_0` weight, which needs about 7 GB free, more than a hosted runner can spare: run it with `TENSOMITE_BIG_SPECS=1 crystal spec --release spec/big_tensor_spec.cr` (add `-Dcuda` for CUDA); otherwise it is pending.
- **GPU devices are compared with the CPU, not hand-computed values.** `GPUS` in `spec_helper.cr` lists the GPUs present (`Metal` on an Apple Silicon Mac with a GPU, `CUDA` in a `-Dcuda` build with a GPU or the stand-in driver, otherwise none), and `gpu_spec.cr` runs every op on each of them. Exact ops (IEEE arithmetic, comparisons, data movement) must match bit for bit; division and transcendental functions within 1e-6. Without a GPU those specs are pending.
- **Each milestone's exit criterion has its own `describe "Mn exit: …"` block.**
- **Include non-contiguous inputs** (transposed and broadcast views) for any new op. Most indexing bugs hide there.
- **Test the timing of errors,** as well as the fact that they are raised, when an op adds new checks.
- **Gradients are checked against central finite differences** with `check_gradients` in `autograd_spec.cr`. The loss weights each output element by a different random number, so a rule that mixes up elements cannot pass by symmetry. In `F32`, a step of 1e-2 balances truncation error against rounding error, and the tolerance is relative, 2e-3. Random inputs keep `max` and `maximum` away from ties, where the derivative is undefined. A spec that breaks a rule on purpose should fail; two deliberate mistakes were caught when the specs were written.
- **Exact comparison** (`should eq`) is right for the CPU device on small integers. Use tolerances only where the order of arithmetic legitimately differs, such as between devices.

## Recipes

### Adding an op

```mermaid
flowchart LR
    Op["node.cr: Op member"] --> API["tensor/*.cr: Tensor method, checks, output shape"]
    API --> K["devices/*.cr: kernel on every device"]
    K --> Rule["autograd.cr: chain rule"]
    Rule --> Spec["spec: hand-computed values, views, finite differences"]
    Spec --> Doc["DESIGN.md, if a new concept"]
```

1. **Add a member to `Op`** in `node.cr`, with a one-line comment stating what it computes.
2. **Add the `Tensor` method** in the matching `tensor/*.cr` file. It validates the shapes and dtypes (`check_compatible`, `check_float`), computes the output shape, and builds the node with `Tensor.lazy(Node.new(...))`. Broadcast or permute the sources there, so the kernel stays simple.
3. **Implement the kernel on every device.** For host devices, add a branch to `HostDevice#execute(T, node, dst)`. The `case` is exhaustive, so a missing branch is a compile error.
4. **Add its chain rule** to `Tensor.backward` in `autograd.cr`: one gradient per source, in the source's shape, or `nil` for a source without one. That `case` is exhaustive too.
5. **Write specs** with hand-computed values over contiguous, transposed and broadcast inputs, and a finite-difference check of the gradient in `autograd_spec.cr`.
6. **Update `DESIGN.md`** if the op adds a concept, such as a new node field or a new kind of view.

### Adding a fused kernel

1. **Define it** with `Tensomite.kernel(:name) { |x, y| ... }` in `kernels.cr`, using only the operations listed under "Kernel macros" in `DESIGN.md`. This defines `Tensomite::Kernels::NAME`.
2. **Write the expression in the same order as the composite it replaces,** operation for operation, so the two give the same bits on the CPU.
3. **Spec it** in `kernel_spec.cr`: bit-for-bit against the composite on every device, a finite-difference check of its gradients, and a case in `gpu_spec.cr`.

### Adding an optimizer

1. Subclass `Optimizer`, and take the params as `AdamW` does, setting `@slots`.
2. Keep any state the optimizer carries from step to step in hashes from param index to tensor, return them by name from `tables`, and store each step's new values with `keep(table, index, value)`, so that they are realised with the updates and `state` and `restore` save and load them.
3. Implement `update(index, param, grad)`, returning the param's new value lazily. An optimizer that updates params together, as Muon orthogonalises stacked matrices of one shape, overrides `updates(params, grads)` instead, which sees every param and gradient of the step; still keep state through `keep`.
4. Never realise anything inside: `step` realises every update, the new state and the loss once, releasing intermediates as it goes.
5. Spec it against hand-computed values or a composite, and check that `state` and `restore` resume a run bit for bit (`spec/optim_spec.cr` has an optimizer that updates params in pairs).

### Adding a dtype

1. **Add the member to `DType`** and its `bytes_for`. A block format returns the bytes for whole blocks, and follows Decision N's rules: block tensors are leaves only, sliced by whole rows, and read only by `BlockMatMul` (as the weight) and `Gather` (as the table).
2. **Add a `DType.of` overload** for the Crystal type.
3. **Add a dispatch branch** to each device's `execute(node, output)`, and a conversion to `Convert` if it is a float type. On the host, `BF16` and `F16` move elements as `UInt16` and compute by widening their sources to `F32`, running the `F32` kernel (`execute_f32`, which `BLAS` overrides for matmul) and rounding each result once. On CUDA and Metal, a kernel that reads its sources with `element` and writes with `store` (`cuda/prelude.cu`, `metal/prelude.metal`) serves all three: define it once as a template over the element type, instantiate it with `FOR_FLOATS` (CUDA) or `FLOAT_INSTANCES` (Metal, and list its names in `Metal::TYPED`), and add its op to each device's `NATIVE_FLOAT16`; it then gives the host's bits, since it computes in `F32` and rounds once. A kernel should recompute a value rather than keep it in `dst` between passes, as a 16-bit `dst` would round it twice.
4. **Add specs** that run existing ops in the new dtype.

### Adding a device

1. **Subclass `Device` and `Buffer`** under `src/tensomite/devices/`, and require the file from `src/tensomite/core.cr`. A device whose kernels run on the host subclasses `HostDevice` instead and gets every kernel for free.
2. **Implement every abstract method.** `map` returns `nil` if the device's memory isn't host-visible. Buffers record their device, and every method rejects a buffer from another device with `DeviceError`.
3. **Run the full op suite** on the new device. Host devices join the `DEVICES` list in `spec/spec_helper.cr`. Other devices compare against the CPU, with tolerances where their order of arithmetic differs.

## Working on the Metal device

Metal code compiles only for macOS on Apple Silicon. On any other machine:

```sh
crystal build --cross-compile --target aarch64-apple-darwin spec/gpu_spec.cr spec/metal_spec.cr spec/gpt2_spec.cr -o /tmp/specs_darwin
```

type-checks and generates code for the Metal path without linking it, so mistakes in Crystal surface before a Mac is involved. The MSL in `metal/kernels.metal` is compiled by the driver only when a `Metal` device is created, so it is checked only on a Mac: `crystal spec spec/metal_spec.cr spec/gpu_spec.cr`. A compile error is raised as `DeviceError`, with the compiler's message.

**Kernels on Linux.** MSL is close enough to C++ that a kernel can be run on the CPU before it reaches a GPU: compile its source with `g++ -std=c++20` behind a few defines (`kernel`, `device` and `constant` empty, `threadgroup` as `static`), run each threadgroup's threads as `std::thread`s, and make `threadgroup_barrier` a `std::barrier`. That checks indexing and order of arithmetic, though not MSL's own rules, such as matching widths of position attributes. `scripts/emulate_metal/run.sh` does this for the matmul kernels, checking every tiled variant and the tiled two passes against split-K bit for bit, and the BF16 and F16 kernels, into F32 or their own type, against the F32 ones on the same values; and for the elementwise kernels, forward row ops, rotary embeddings and fused attention, checking each in BF16 and F16 against its F32 kernel rounded once, and the cross-entropy kernels against the log-softmax, pick, place and log-softmax gradient kernels they replace, bit for bit; and `scripts/emulate_metal/blocks.sh` for the block-format kernels, checking them against the host's bits. They are references, not part of CI, and the pattern carries over to other kernels.

**A new MSL kernel** must also be named in one of `Metal`'s kernel lists, such as `OTHER` in `metal.cr`, which build its pipelines when the device starts. A name left out raises `KeyError` at its first dispatch; the cross-compile cannot catch it, and macOS CI does.

CI runs the specs on macOS too. A hosted runner may have no usable GPU, in which case the Metal specs are pending rather than failing.

## Working on the CUDA device

CUDA is opt-in: `require "tensomite/cuda"` and build with `-Dcuda`, which links the NVIDIA driver's `libcuda` and NVRTC's `libnvrtc` (Decision AV). A build without the flag raises at compile time. NVRTC usually lives outside the linker's search path, so give its directory in `LIBRARY_PATH`; for running, it must be on the loader's path too, through `/etc/ld.so.conf.d` or `LD_LIBRARY_PATH`:

```sh
export LIBRARY_PATH=/usr/local/cuda-13.1/targets/sbsa-linux/lib   # x86-64: targets/x86_64-linux/lib
crystal run -Dcuda examples/cuda_info.cr
crystal spec -Dcuda spec/cuda_spec.cr
```

`examples/cuda_info.cr` prints the driver's and NVRTC's versions and every GPU, then squares a million floats on the first one, which checks compilation, loading, transfers and launches together.

**Without a GPU,** `scripts/cuda_stub/setup.sh DIR` prepares `DIR`:
- NVRTC from PyPI;
- a stand-in `libcuda` (`libcuda.c`): one "GPU", named `tensomite host stub`, whose memory is host memory;
- `libkernels.so`: `src/tensomite/cuda/prelude.cu`, `blocks.cu`, `kernels.cu`, `matrix_units.cu` and the CUDA C++ of every `Tensomite.kernel` (printed by `macro_kernels.cr`, which needs `crystal`), compiled as host C++ behind `emulate.h`, with a registry of the kernels that `register.py` writes.

```sh
dir=$(scripts/cuda_stub/setup.sh /tmp/tensomite-cuda | tail -1)
export LIBRARY_PATH=$dir LD_LIBRARY_PATH=$dir TENSOMITE_CUDA_KERNELS=$dir/libkernels.so
crystal spec -Dcuda
```

The `CUDA` device then compiles its kernels with NVRTC, as on a GPU, and the stub runs them on the host, so `gpu_spec` compares every kernel with the CPU. Without `TENSOMITE_CUDA_KERNELS`, the stub cannot load modules and the device runs every op on host kernels. Specs that load PTX of their own need a real GPU. CI runs `cuda_spec`, `gpu_spec`, `device_spec` and `gpt2_spec` this way on Linux. A new kernel needs nothing more: `register.py` finds it, and marks one with `__shared__` memory to run its threads as OS threads, since it may wait at `__syncthreads`.

`bench/gpt2.cr` and `bench/gpt2_digest.cr` add CUDA when built with `-Dcuda`: `crystal run --release -Dcuda bench/gpt2.cr -- models/gpt2/model.safetensors`. `bench/fused_attention.cr` times decoding's attention on either GPU, as three ops and as one, by the positions cached. `bench/decode_steps.cr` times each token decoded after a long prompt on either GPU, which tells a stall in the first from a slowdown of them all. `bench/profile_decode_cuda.cr` breaks a decoded token or a prefill down into launching, allocating, copying, waiting and host ops, then times each op on the GPU alone with CUDA events (`CUDA::Profile`); on the stub its times are the emulator's, not a GPU's. `CUDA#matmul_mode` picks the matmul kernels (`Serial`, `Split`, `Tiled`, `TwoPass` or the default `Auto`); `bench/gpt2.cr` runs each, timing prefill and decode as medians of five. `bench/matmul_cuda.cr` times the products of a decoded token on the GPU alone, split and in two passes. `bench/decode_matmul_cuda.cr` and `bench/decode_matmul_metal.cr` time SmolLM2-135M's decode products in each mode, with F32 and BF16 weights in both layouts, `[k, n]` and the `[n, k]` transposed view that loaded weights are, cycling through 256 MB of weights so that they come from memory. `bench/block_matmul.cr` times quantised products on Metal or CUDA by the number of rows, for each `block_mode`; `TENSOMITE_BLOCK_MATMUL=thread`, `lanes`, `tiled` or `units` sets that mode for any program.

**Errors from kernels arrive late.** `cuLaunchKernel` only queues a kernel, so a fault inside it is reported by the next call that waits for the GPU, such as a download. To find which kernel failed, call `context.synchronize` after each launch.

**Kernels are compiled with `--fmad=false`** (Decision AU), so `a * b + c` is a multiply and an add, each rounded, as on the host. A spec checks the PTX for it.

## Debugging

```mermaid
flowchart TD
    Wrong["Wrong result"] --> Raised{{"Error raised?"}}
    Raised -- "at op call" --> Checks["Check inputs: shapes, dtypes, devices"]
    Raised -- "at realize" --> Kernel["Kernel or device bug"]
    Raised -- no --> Contig{{"Right for contiguous inputs?"}}
    Contig -- yes --> ViewBug["View bug: check strides, offset_of"]
    Contig -- no --> KernelBug["Kernel arithmetic bug"]
    style ViewBug stroke:#d9480f,stroke-width:3px
    style KernelBug stroke:#d9480f,stroke-width:3px
```

- **Draw it.** `puts t.to_mermaid` shows every op behind `t`, and `t.to_mermaid(depth: 2, params: params)` a model's parts; paste either into any Mermaid viewer. `examples/shakespeare.cr --diagram 2` and `examples/gpt2_diagram.cr` print the two models'.
- **Inspect before realising.** An unrealised tensor's graph is all there: `t.node.op`, `t.node.srcs`, `t.node.shape`, and each source's `view`.
- **Check the view first** when a result is wrong for transposed or broadcast inputs but right for contiguous ones. `View#offset_of(i)` shows where element `i` is read from.
- **`node.realized?`** shows whether work has run. A realised node has no sources left to inspect, so inspect before realising.
- **Passes on `CPU`, fails on `SimDiscrete`?** Something read a buffer directly instead of through `map` or `download`, or mixed buffers between devices. `SimDiscrete#uploads` and `#downloads` show how much data moved.

## Documents

- **`GUIDE.md` and `TUTORIAL.md` explain plainly,** for people using the library: no analogies or figurative wording, only what the code does and why.
- **Tables** have no outer pipes, with columns padded to equal width:

  ```
  Type   |File      |Role
  -------|----------|----------------
  `View` |`view.cr` |Shape and strides
  ```

- **Diagrams** are Mermaid, embedded where they explain the design better than prose. Decision nodes use the hexagon `{{"question?"}}`, not the diamond. Emphasis uses a coloured border only (`stroke`), never a fill.
- **Check both before a PR** that touches documents:
  - `python3 scripts/format_tables.py DESIGN.md DEVELOPMENT.md PLAN.md HANDOFF.md` pads tables in place, and changes nothing when they are already right.
  - `scripts/check_diagrams.sh` renders every Mermaid block in the root's and `faq/`'s Markdown files with mermaid-cli (through `npx`) and lists any that fail to parse.

## Workflow

```mermaid
flowchart LR
    Main["main"] --> Br["new branch, named for the work"]
    Br --> Work["code, specs, docs"]
    Work --> Checks["specs, ameba, format clean"]
    Checks --> PR["PR"]
    PR --> Squash["squash-merge"]
    Squash --> Main
```

- **One branch per PR,** named for its purpose (for example `m2-cpu-ops-simdiscrete`, `docs-design-development`). Branches start from the latest `main`.
- **PRs are squash-merged.**
- **Keep the documents current in the same PR as the code:**
  - `DESIGN.md` whenever the design as built changes.
  - `DEVELOPMENT.md` whenever a convention, command or gotcha is learned.
  - `DECISIONS.md` when a decision is taken or revised, with its line in `PLAN.md`'s index; `PLAN.md` when a milestone changes.
  - `GUIDE.md` whenever the public API changes, with every example run and its output shown; `TUTORIAL.md` and `examples/multiply.cr` together.
  - The guides in `skills/` describe the public API and `apps/finetune`, each as a task-shaped page for people and as an Agent Skill for coding agents; `.claude/skills` links to them so this repository's own Claude sessions load them. `use-tensomite` covers tensors, gradients and devices, `train-a-model` training, `run-a-model` inference and `finetune-a-model` the fine-tuning app; `skills/README.md` lists them and how to install them. Keep them free of any one agent's conventions. Update them in the same PR as any change that makes them wrong. CI type-checks each guide's `example.cr` with the checkout on `CRYSTAL_PATH` (`CRYSTAL_PATH="src:lib:$(crystal env CRYSTAL_PATH)" crystal build --no-codegen skills/use-tensomite/example.cr`), which catches API changes but not stale advice, so re-run the examples too.
  - `HANDOFF.md` at the end of each PR, rewritten rather than appended to: where things stand, working agreements, follow-ups, environment and concepts covered.
- **AI use** follows `DISCLOSURE.md`: generated code is reviewed until it is understood as if written by hand.
