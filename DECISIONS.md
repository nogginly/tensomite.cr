# Tensomite: decisions

Every design decision, labelled with letters in the order they were taken, with its reasoning and the measurements behind it. `PLAN.md` indexes them in a line each. A decision that a later one revised says so, and keeps its text: the reasoning is the point.

Three labels have no entry. P (how to get GPT-2 small's fixtures) was settled by allowing downloads from Hugging Face, and Q by committing `HANDOFF.md`. BX, a choice of what to build next, was raised in a session and never recorded.

<a id="decision-a"></a>
## A: own backends or bind ggml

Own backends (decided).

<a id="decision-b"></a>
## B: Linux GPU

Vulkan (decided), then superseded by Decision AT: CUDA first, Vulkan as M12. Vulkan still covers AMD, Intel and NVIDIA through one device.

<a id="decision-c"></a>
## C: first model

GPT-2 small, then TinyLlama (decided).

<a id="decision-d"></a>
## D: CPU parallelism

`-Dpreview_mt` or execution contexts. Defer until profiling shows the CPU path matters.

<a id="decision-e"></a>
## E: execution model

Lazy graph with `realize` (decided).

<a id="decision-f"></a>
## F: tensor typing

Non-generic `Tensor` with a runtime `DType` (decided).

<a id="decision-g"></a>
## G: Metal plus Vulkan, or Vulkan everywhere via MoltenVK

Native Metal (decided). Revisit after M8, when keeping two codegen emitters has a known cost.

<a id="decision-h"></a>
## H: Vulkan shader compilation

Compile at build time (decided). A Crystal macro runs `glslc` during `crystal build` and embeds the SPIR-V, so users need no compiler and there is no shaderc seam.

<a id="decision-i"></a>
## I: fused kernels on Vulkan

Settled by Decision J. Macro kernels emit GLSL at compile time, from M8 (Decision V).

<a id="decision-j"></a>
## J: how kernels are fused

Compile-time kernel macros (decided). Fusion is explicit: only what is written inside one macro is fused. Runtime auto-fusion over the graph is added only if measurements after M8 show a need for it. That would bring back the shader-compiler question for Vulkan (shaderc or a SPIR-V emitter in Crystal).

<a id="decision-k"></a>
## K: determinism

Three levels (decided).
  1. Run to run: the same inputs, shapes and device give the same bits. Guaranteed everywhere, including parallel CPU code, which splits work independently of thread count.
  2. Shape invariance: a position's logits do not depend on batch size or prompt chunking. A goal for tensomite's own inference kernels, tested by exact comparison of prefill and decode. It makes prefix caching and chunked prefill reproducible: a cache hit gives the same bits as recomputing. The BLAS backend is exempt, because vendor libraries choose strategies by shape.
  3. Across devices: never promised. Comparisons use tolerances.

<a id="decision-l"></a>
## L: level 2 on CPU

Devices report `shape_invariant?` (decided, lands in M3). BLAS reports false, and features that need level 2 fall back to tensomite's own matmul or warn. A cache-blocked CPU matmul in Crystal, shape-invariant by construction, is an optional later milestone if CPU inference matters.

<a id="decision-m"></a>
## M: a fast CPU path

Own quantised CPU kernels after quantisation (M10) (decided), as milestone 11. Quantised small models make the CPU worth running fast, and BLAS cannot help with them: `sgemm` takes `f32` only. The oracle stays naive.

<a id="decision-n"></a>
## N: modelling dtypes for quantisation

Settled early so quantisation (M10) adds code rather than refactoring it (decided).
  1. Byte sizes come only from `DType#bytes_for(count)`, never from a per-element size.
  2. Each op declares the dtype combinations it accepts. Today every op requires one dtype for all sources. From M10, `MatMul` accepts a block-format weight with `F32` activations and output, and `Gather` a block-format table. Host kernels then dispatch on the source dtypes as well as the output dtype.
  3. Block-format tensors are leaves loaded from files, stored row by row, sliced only by whole rows, and never produced by an op. `View` stays in logical elements.
  4. `F16` and `BF16` are tensomite's own types, stored as `UInt16` and computed in `Float32`.

<a id="decision-o"></a>
## O: when Metal must beat BLAS

Measured in M6, required in M7 (decided). On Apple Silicon, Accelerate reaches about 1 TFLOP/s on a 512 matmul (M5 Pro), and GPT-2 decoding is a run of small matrix-vector products where a GPU's dispatch overhead and the shared memory bandwidth erode its advantage. Fewer dispatches per token, from kernel macros, are what is expected to give the GPU the lead.

<a id="decision-r"></a>
## R: the M5 training exit

Below 1.8 nats/char within an hour in M5, and below 1.6 within an hour in M7 (decided). Training works: the 0.8M-param model reaches 1.80 by step 2,250 (27 minutes) and 1.726 after 3,000 steps (36 minutes) in the 4-core container. Reaching 1.6 needs a larger model and a longer context, about 1.6 s a step and two to three hours here, because training is bound by elementwise passes. Fusion and buffer reuse in M7 attack exactly that, so the 1.6 target becomes a measure of what they buy. The alternatives were a multi-hour run, which an idle cloud container does not survive, and bringing Decision D (CPU threads) forward into M5, which deserves its own design for deterministic work splitting.

<a id="decision-s"></a>
## S: Metal matmul against the CPU's bits

Metal's default matmul splits `k` across threads, so it may differ from the CPU in the last bits (decided). Level 3 of Decision K never promised otherwise. Levels 1 and 2 still hold: each output's sum is cut into chunks at fixed offsets and combined in chunk order, so the bits repeat from run to run and do not depend on the number of rows or on zero-padding of `k`. A serial mode, bit-identical to the CPU, remains for checking.

<a id="decision-t"></a>
## T: how row ops are fused

`softmax`, `log_softmax` and `layernorm` are hand-written fused ops, with the existing composites as their oracles and hand-derived backward rules checked by finite differences (decided). Kernel macros stay elementwise. Revisit after M8 if more row ops appear.

<a id="decision-u"></a>
## U: how buffers are reused

A pool fed by finalizers (decided). When the collector frees a buffer, its memory joins a free list by size, and allocation takes from that list first. On Metal, a buffer re-enters the pool only after the command buffer that last used it has completed. Freeing intermediates at their last use within a realisation would be tighter, but is unsafe while a user can hold a `Tensor` over any node.

<a id="decision-v"></a>
## V: when kernel macros emit GLSL

In M8, when a Vulkan device can run it (decided). Emitting code that nothing runs invites drift. The emitter is designed with GLSL as a third backend.

<a id="decision-w"></a>
## W: if M7's training is still too slow

Decided after the fused models are measured in M7. The next lever would be Decision D, CPU threads, with work split independently of thread count.

<a id="decision-x"></a>
## X: Metal reductions against the CPU's bits

Metal's `Sum` of a long run folds it in chunks of 64 in parallel, so it may differ from the CPU in the last bits (decided). The rules of Decision S apply: chunks sit at fixed offsets and combine in chunk order, so bits repeat from run to run and do not change when a row is padded with zeros. `Max` is exact in any order, and runs of one chunk keep the host's arithmetic.

<a id="decision-y"></a>
## Y: transcendental functions on host devices

Tensomite's own `Float32` `exp`, `log` and `tanh` (`Tensomite::Maths`), not the C library's (decided). A call into libm cannot be vectorised, and `tanhf` alone cost 12 ns per element, most of `gelu`'s time in training. Each function is range reduction and a polynomial written with selects, within 2 ulp of the correctly rounded result. They pay only in loops that vectorise, so host loops read unit-stride runs through pointers after checking each run's bounds once. Together they halve a training step. Host results no longer depend on the platform's maths library, so Linux and macOS give the same bits; they differ from libm's in the last bits, within the fixtures' tolerances.

<a id="decision-z"></a>
## Z: after part 6's speed-up

Run the training exit at once, and treat the remaining fusions as optional (decided). It passed, so Decision W's CPU threads are not needed for M7.

<a id="decision-aa"></a>
## AA: planned release of intermediate buffers

After M7 part 8 (decided; done for training steps by Decision CD, still open for inference). The scheduler would return a node's buffer to its pool once its last consumer has run, rather than when the collector finalizes it, which would lower a step's peak memory and make buffer lifetimes independent of the collector and its threads. Only nodes internal to the realised graph qualify, since a tensor the caller holds must stay valid. On Metal a buffer would be released when its consumer's command buffer completes, not when it is encoded, because the CPU may write a reused buffer before the GPU has read it.

<a id="decision-ab"></a>
## AB: a Mermaid view of the graph

`Tensor#to_mermaid`, as its own PR between M7 parts 6 and 8 (decided). Node ids follow topological order, so the same graph gives the same text.

<a id="decision-ac"></a>
## AC: model summaries

Scopes (`Tensomite.scope`) and summaries by scope in the same PR as Decision AB (decided). Scopes are designed for inspection too: each call makes a new instance, so one of several repeated blocks stays addressable, and gradient nodes take the scope of the node they differentiate.

<a id="decision-ad"></a>
## AD: how Metal's matmul is tiled

Blocks of outputs per threadgroup, operands shared through threadgroup memory, adding in split-K's exact order (decided). Tiled and split products then have the same bits, so prefill and decode stay bit-identical (Decision K, level 2), and the choice between them is speed alone. Apple's 8×8 matrix instructions, whose order of addition is unspecified, are ruled out; they could return as an opt-in mode with relaxed determinism.

<a id="decision-ae"></a>
## AE: matmul epilogues

Dropped from M7 (decided). Fusing the bias adds into the matmul would save under 1% of a prefill's GPU time and about 5% of a decoded token's.

<a id="decision-af"></a>
## AF: part 8's target

Metal prefill faster than BLAS in the same run, with decode no slower (decided, met).

<a id="decision-ag"></a>
## AG: after the target was met

Stop tuning; products with 768 output columns stay slower than Accelerate (decided). Speeding them up needs split-K across threadgroups, and keeping split-K's order then means storing every chunk's sum.

<a id="decision-ah"></a>
## AH: how models are defined

Modules in plain Crystal first, then a DSL that builds on them, iterated together (decided). The DSL may need no macros, or may not be needed at all once the modules settle.

<a id="decision-ai"></a>
## AI: how parameters change

A mutable `Parameter` slot holding an immutable tensor (decided). Optimizers replace each slot's tensor, so training loops do not reassemble parameter lists. The alternative, functional modules returning updated copies as in JAX, keeps everything immutable at the cost of rebuilding the model every step.

<a id="decision-aj"></a>
## AJ: how parts are found

Instance variables listed at compile time, named after the variables (decided), rather than explicit registration calls.

<a id="decision-ak"></a>
## AK: initial weights

Each module takes an `rng:`, defaulting to `Tensomite.rng`, seeded, so runs repeat unless asked otherwise (decided). `Linear` follows PyTorch (uniform, ±1/√inputs) and `Embedding` GPT-2 (normal, 0.02).

<a id="decision-al"></a>
## AL: where modules sit in the plan

Milestone 7b, before Vulkan, so that later milestones keep their numbers (decided).

<a id="decision-am"></a>
## AM: saving

A safetensors writer, so models save and load in the format GPT-2 already loads from (decided).

<a id="decision-an"></a>
## AN: the model DSL

A `Builder` in plain Crystal now; a declarative macro reconsidered after GPT-2 is on modules (decided). The macro tried in M7b part 4 (`parts(...) do ln1 = layernorm(width) end`) gave `forward` the shorter `ln1(x)`, but ameba flags each part line as a useless assignment. A macro that returns must pass ameba without suppressing any rule.

<a id="decision-ao"></a>
## AO: names of GPT-2's parts

Hugging Face's, in the modules themselves (decided): `CausalSelfAttention` holds `c_attn` and `c_proj`, and `GPT2` holds `wte`, `wpe`, `h`, `ln_f`, with `ln_1`, `attn`, `ln_2` and `mlp` (`c_fc`, `c_proj`) in each block. The file then loads by name with no table of renamings, and diagrams use the file's names.

<a id="decision-ap"></a>
## AP: loading files with other tensors or prefixes

`Module#load(prefix:, ignore:)` (decided), so strict loading still catches real mismatches while skipping stored masks such as `attn.bias` and adding prefixes such as `transformer.`.

<a id="decision-aq"></a>
## AQ: where the KV cache lives

One `CausalSelfAttention::Cache` per block, passed to `call` (decided). `GPT2` keeps its API: `load`, `new_cache`, `forward(ids, cache)` and `generate`.

<a id="decision-ar"></a>
## AR: closing 7b

The `Builder` stands as the model DSL, and the declarative macro's second look is a follow-up rather than part of 7b (decided). The builder removed the repetition that prompted a DSL; what a macro would still add is `ln1(x)` for `@ln1.call(x)` in `forward`.

<a id="decision-as"></a>
## AS: where M8 runs

Developed on the maintainer's DGX Spark, with the exit on a cloud T4 (decided). The Spark's GPU shares its memory with the CPU, but the device copies explicitly between host and device memory anyway, so the Spark exercises the discrete path and the T4 proves it on a PCIe card.

<a id="decision-at"></a>
## AT: the first Linux GPU backend

CUDA, ahead of Vulkan (decided). Both machines are NVIDIA's and already run CUDA, while the Spark's compute-only driver lacks Vulkan's part (`libnvidia-gl`). AMD and Intel GPUs wait for Vulkan, M12.

<a id="decision-au"></a>
## AU: how CUDA kernels are compiled

By NVRTC when first used, as Metal compiles MSL (decided). Building needs no CUDA toolkit, running needs `libnvrtc` beside the driver, and CI compiles every kernel without a GPU. Kernels are compiled with `--fmad=false`, so `a * b + c` rounds as on the host. PTX is built for the newest architecture NVRTC knows at or below the GPU's, and the driver compiles it for the GPU.

<a id="decision-av"></a>
## AV: how the CUDA libraries are reached

Linked at build time behind `-Dcuda` (decided), as BLAS and Metal are, rather than loaded with `dlopen`. A program is built for the machine it runs on; one built with `-Dcuda` needs the driver and NVRTC to start.

<a id="decision-aw"></a>
## AW: CUDA's decode speed

Profile before changing anything, then fix the largest cost (decided). On the GB10, GPT-2 small decodes at 171 tokens/s, about three times the floor its memory bandwidth sets, as Metal on the M5 Pro does; the suspects are host overhead per launch, the output head reading its weights through a transpose, and small synchronous copies each token. The preallocated KV cache is a separate change, for every device.

<a id="decision-ax"></a>
## AX: the first decode fix

A two-pass matmul for products of fewer than 16 rows, bit-identical to `Split` (decided). The profile put 3.8 of a decoded token's 6.4 ms in matmuls reading weights at about 129 GB/s, the output head at 94: `Split` launches too few blocks for one row and reads the transposed head across its rows. The first pass sums each chunk of 64 along `k` in its own block, with the weights staged in shared memory along their contiguous axis; the second adds the chunk sums in chunk order. Estimated 4.8 ms a token, 210 tokens/s; measured 5.0 ms, 198 tokens/s, all of the gain from the head.

<a id="decision-ay"></a>
## AY: which products get two passes

Only those whose `b` has non-contiguous columns, as GPT-2's output head does; `Split` keeps the rest (decided). Two passes made the head 2.2 times faster but slowed qkv and attention out, whose reads already coalesced under `Split`, and added a launch per matmul. Estimated about 4.7 ms a token; the profile measured 4.71, about 212 tokens/s. Reworking the two-pass kernel for contiguous weights is left for later.

<a id="decision-az"></a>
## AZ: decode's remaining costs

Measure GPU time per op whatever the shape, then fix the largest (decided). Each small kernel costs about 4.6 µs however little it does, and the KV cache's `Cat` is split across many shapes in the profile, so its total is hidden.

<a id="decision-ba"></a>
## BA: AMD GPUs

Vulkan as M12, then HIP, ROCm's CUDA-like API, as a later and smaller milestone (decided). HIP mirrors the CUDA driver API and has a run-time compiler, `hiprtc`, so a HIP device would be largely a port of the CUDA one; Vulkan reaches GPUs ROCm does not support. Revisit when an AMD machine with ROCm is at hand.

<a id="decision-bb"></a>
## BB: the first of decode's remaining costs

A preallocated KV cache, written in place, then a few-row kernel for contiguous weights (decided). The cache's `Cat` was 0.52 ms of a decoded token's 4.75 ms of GPU time on the GB10, copying each layer's whole cache to add one position; writing in place helps every device and keeps shapes fixed, which CUDA graphs would need. It is done with `Tensor#write`, the one op that changes a buffer, rather than by making tensors mutable in general. Measured: `Auto` decodes at 246 tokens/s on the GB10, from 204, and `BLAS` at 94.6, from 71.2.

<a id="decision-bc"></a>
## BC: how the KV cache is allocated

Its whole capacity on the first append (decided), accepting about 1.6 ms more before the first token on the GB10: 1.3 ms allocating the buffers and 0.4 ms copying the prompt into them. Growing by doubling would avoid that, but a doubling briefly holds the old buffer beside one twice its size, and frees it only when the collector runs (Decision AA). That matters for larger models on smaller GPUs, where the cache, not GPT-2's 75 MB, is gigabytes; a fixed allocation also keeps memory predictable and shapes fixed.

<a id="decision-bd"></a>
## BD: after the cache

The few-row kernel for contiguous weights, as Decision BB planned, then perhaps bias adds fused into matmuls (decided). The four contiguous decode products read 339 MB a token at 136–200 GB/s; at 210 to 240 GB/s they would save 0.27 to 0.47 ms of 4.0. The kernel is split-K with narrower blocks, so that a product with few columns has enough of them, keeping its bits.

<a id="decision-be"></a>
## BE: after narrower blocks were slower

Keep 32-column split blocks, drop the narrower ones and keep their benchmark (decided). On the GB10, 16- and 8-column blocks read the decode weights at 71–202 GB/s against 160–209 for 32 columns; 32 columns already reads at about 200 GB/s alone, so the few-row kernel has about 0.15 ms a token left to win, not 0.27–0.47.

<a id="decision-bf"></a>
## BF: decode's next costs

The 48 copies of a decoded token, then bias adds fused into matmuls, then part 5 (decided). The copies were `reshape`s of views that strides could express, so `reshape` now returns a view whenever strides allow, as PyTorch's `view` does; the bits are unchanged. Bias adds became a third source of `MatMul`: a contiguous `[N]` bias, which each kernel adds after its sum as `bias[col]`, with the bits of a separate `Add`; any other bias is added after the product. A first version read the bias through a general view, with integer divisions per output, and cut prefill on the GB10 by a third. Measured with both changes: `Auto` decodes at 268 tokens/s on the GB10, from 246, and prefills 64 tokens at 5,050 tokens/s, from 4,134.

<a id="decision-bg"></a>
## BG: CUDA training speed

Profile a training step, then fix its largest cost (decided). On the GB10 the larger Shakespeare model trains at 110 ms a step, slower than Metal's 76 on the M5 Pro though the GB10's GPU is the larger; decode on the GB10 already beats the M5 Pro. The profile put a third of the GPU time in `Unview`, whose index arithmetic was rewritten, and 17 ms of host time in allocation, which was missing the buffer pool because finalizers ran inside one another and freed their memory; and kernels copied their view arguments to per-thread local memory, which unrolled loops now avoid. With the first two fixes a step took 83.4 ms on the GB10, and Metal, which shared the pool bug, 59 on the M5 Pro, from 76; with the third, about 20 ms on the GB10.

<a id="decision-bh"></a>
## BH: profiling Metal training

`--profile` for `--device metal` in the trainer, sharing the report with CUDA (decided). `ProfileReport` prints the tables for both devices from the parts each one measures; `Metal::Profile` gained the pool's counters, and `bench/profile_decode.cr` prints the shared report. With CUDA at about 20 ms a step on the GB10 and Metal at 59 on the M5 Pro, the profile is to show where Metal's time goes. It put 37% of the GPU time in `Unview` and 7% in `ScatterAdd`, and left 17 ms of a 59 ms step outside any op.

<a id="decision-bi"></a>
## BI: Metal training speed

Port CUDA's `Unview` to Metal, and zero `ScatterAdd`'s output in parallel on both GPUs, with the same bits; then, in a separate PR, find why a step commits 114 command buffers rather than about 14 (decided). `Unview [192]` took 0.83 ms a call on the M5 Pro, as it took 0.74 on the GB10 before Decision BG, and a one-column `ScatterAdd` zeroed 133,120 elements on one thread.
- **Decision BI's second part, the waits in a training step:** the 114 command buffers came from the optimizer, not from Metal: `Scheduler.realize` waits for the device, and AdamW detached `m`, `v` and each parameter's new value separately, so a step waited three times per parameter and realised the backward pass a piece at a time. The optimizer now realises the loss, its state and every update with one `Tensor.realize`, with the same bits. On the M5 Pro a step commits 15 command buffers, and takes 40.0 ms from 59.1 without the first part; CUDA should gain too, since it waited as often.

<a id="decision-bj"></a>
## BJ: after Decision BI

First a dense path in Metal's `Unview` that loads 32 elements ahead of adding them, in order; then, in a separate PR, long-`k` products with few output tiles split across blocks along `k`, with split-K's bits, on both GPUs (decided). With both parts of Decision BI, the larger Shakespeare model trains at 30.7 ms a step on the M5 Pro and 20.5 on the GB10. `Unview [192]` takes 0.40 ms a call on Metal and 0.032 on CUDA with the same algorithm, I think because Metal waits for each load in turn; weight gradients such as `[192,2048]·[2048,192]` run at 330 and 468 GFLOP/s, in nine tiles of 64 by 64, against 2,100 to 5,300 for forward products. Measured: eight loads ahead took `Unview [192]` to 0.058 ms a call, and 32 to 0.027, with a Metal step at 25.9 ms; 1, 8 and 32 were measured, with threadgroups of 256 and 32. The second part is `MatMulMode::TiledTwoPass`, which `Auto` picks for fewer than 64 blocks of outputs and at least four chunks of `k`: a training step takes 22.4 ms on the M5 Pro, from 25.9, and 17.2 on the GB10, from 20.5.

<a id="decision-bk"></a>
## BK: after Decision BJ

Share the scalar constants arithmetic with numbers makes, by device, dtype, value and scope; then speed up cross-entropy's gradient, its `ScatterAdd` into one column (decided). With `TiledTwoPass`, a training step uploaded 363 constants on the GB10, 1.26 ms of synchronous copies, and `ScatterAdd [133120,1]`, a single-thread chain of 2,048 adds, took 0.66 ms on the M5 Pro and 0.82 on the GB10.
- **Decision BK's second part, cross-entropy's gradient:** a `ScatterAdd` into one column runs a thread per id rather than one thread in all, with the same bits; no change to autograd. Its gradient was `ScatterAdd [133120,1]`, 0.66 ms on the M5 Pro and 0.82 on the GB10; it now takes about 0.1 on each. With both parts on `main`, a training step of the larger model takes 21.8 ms on the M5 Pro and 15.0 on the GB10, from 59.1 and 20.5 before Decision BI.

<a id="decision-bl"></a>
## BL: after Decision BK

An FAQ of the understanding checks, then fusing elementwise ops; M8's exit runs wait for a T4 (decided). The FAQ is `faq/`, a page per question in ten themes.

<a id="decision-bm"></a>
## BM: which elementwise ops to fuse first

AdamW's, with kernel macros, three per parameter (decided). A training step of the larger model launched 925 kernels, over half of them AdamW's primitive ops, about fifteen for each of 36 parameters. Its step becomes three macro kernels, for `m`, `v` and the new value, whose per-step numbers are scalar inputs; each does the composite's operations in its order, so the bits are unchanged. Measured: 511 launches a step, with the same bits; a step takes 20.8 ms on the M5 Pro, from 21.8, and 14.1 on the GB10, from 15.0. Runtime fusion over the graph (Decision J) stays unneeded: the remaining launches are spread over the forward and backward passes, where attention's scale and mask are the next candidates.

<a id="decision-bn"></a>
## BN: after the fused AdamW

A fast path for the inputs of kernel macros and elementwise ops, then attention's scale and softmax's backward, then layer norm's backward (decided). A fused kernel on `[192]` took 4.7 µs against 2.8 for a `Mul`, I think from finding each of its five broadcast scalars by integer divisions per element. Those kernels now receive a view without its leading dimensions of stride 0, which add nothing to a position: a broadcast scalar becomes a view of no dimensions, read with no arithmetic. The bits are unchanged. Measured: 20.5 ms a step on the M5 Pro, from 20.8, most of it from attention's scale by a scalar; no change beyond noise on the GB10, whose elementwise ops were already bound by memory.

<a id="decision-bo"></a>
## BO: attention's softmax

Fuse the scale and mask into `Softmax`, and softmax's backward into one op, `SoftmaxGrad`, with the bits of the primitives they replace (decided). Per layer of the larger model, attention's scores `[16,6,128,128]` went through a `Mul` by the scale and an `Add` of the mask before the softmax, and through five ops after it in the backward pass: 16 `Mul`s, 4 `Sub`s and 4 `Sum`s a step, and on the GB10, which is bound by memory for these, about ten passes over 6.3 MB per layer. `SoftmaxGrad` adds `g · y` in the order `Sum` does, so the losses keep their bits. On the CUDA stub a step launches 487 kernels, from 511, and uploads 25 constants, from 29. Measured: 19.6 ms a step on the M5 Pro, from 20.5, and 13.6 on the GB10, from 14.3; estimated for the GB10 from its traffic, 0.9 ms.

<a id="decision-bp"></a>
## BP: layer norm's backward

One fused op, `LayerNormGrad`, for the input's gradient, and the same op with `x` alone for `x̂`, which the weight's gradient multiplies by `g` (decided). The composite recomputed each row's statistics and took about sixteen primitives over `[2048,192]` per layer norm, nine layer norms a step; most of the step's remaining `Mul`, `Sub`, `Div` and `Sum [2048]` launches were these. Each row's sums are added in `Sum`'s order, so the losses keep their bits. On the CUDA stub a step launches 334 kernels, from 487, and uploads 7 constants, from 25. Measured: 18.7 ms a step on the M5 Pro, from 19.6, and 12.9 on the GB10, from 13.6; `LayerNormGrad` takes about 37 µs a call on both, about 0.7 ms for its eighteen calls, against about 1.4 ms for the primitives it replaced. The Metal mask fix of Decision BO follows in its own PR.

<a id="decision-bq"></a>
## BQ: Metal's slower fused softmax

Keep both GPUs' kernels as they are (decided). With the scale and mask fused in, `Softmax [16,6,128,128]` took 0.59 ms on the M5 Pro, from 0.43, and was unchanged on the GB10, because each of its passes loads `x` and the mask again. Computing the values once, in the max pass, and storing them in the output row for the exponential pass, took Metal to 0.54 ms but the GB10 to 0.94, from 0.65: an extra write and read of 6.3 MB per layer on a GPU bound by memory. A gain of 0.05 ms on one GPU did not justify kernels that differ between them. An earlier guess, that the mask was found through `offset_of` per element, was wrong: its row's start is found once.

<a id="decision-br"></a>
## BR: after the fusions

Measure larger patches per thread in Metal's tiled matmul, then keep `T64x64` (decided). With the fusions of Decisions BM to BP, `MatMul` is 71% of a training step's GPU time on the M5 Pro and 54% on the GB10, at about 2,100–2,300 GFLOP/s forward on Metal against 4,700–5,300 on CUDA with the same kernel; memory bandwidth is not the difference, as Metal's elementwise ops are as fast as the GB10's. Each thread's 4 x 4 patch reads 8 values from threadgroup memory for 16 multiply-adds, so patches of 8 x 4 and 8 x 8, in blocks of 64 x 64, 128 x 64 and 64 x 128, were tried. All were bit-identical to `Split`, but 8 x 8 ran 2–3 times slower on every product, I think because 128 accumulators per thread cost the GPU its threads in flight, and 8 x 4 gained 3–9% on forward products, within the noise of a bench that waits for the GPU after each product. The next lever would be a different kernel, with double-buffered tiles or wider loads from device memory.

<a id="decision-bs"></a>
## BS: a first release

Tag v0.1.0 (decided): GPT-2 inference and training, on the CPU, BLAS, Metal and CUDA, with bit-identical results across their modes. M8's exit runs on a T4 are still to come.

<a id="decision-bt"></a>
## BT: an inference app

A CLI app and server inside this repo, under `apps/`, using tensomite as a library (decided). It is narrow at first and moves to its own repository once the API it uses has settled. The small instruct models on Hugging Face need BF16 weights, the Llama family's RMSNorm, RoPE, SwiGLU and grouped-query attention, and their `tokenizer.json`, none of which tensomite has yet.

<a id="decision-bu"></a>
## BU: the inference app's first scope

`apps/server`, serving GPT-2 small or a GPT-2 tensomite saved, before any Llama-family model (decided). With no arguments it is an HTTP server with OpenAI's `/v1/completions`, streamed or whole, and `/health`; `server generate PROMPT` runs the same engine once in the terminal. Requests run one at a time; text is streamed only up to whole characters and held back while it could begin a stop string. GPT-2 is a base model, so it completes text rather than chatting; a chat endpoint comes with the first instruct model.

<a id="decision-bv"></a>
## BV: training something worth serving

Fine-tune pretrained GPT-2 small on a chosen corpus, rather than train from scratch (decided). It needs a trainer for `GPT2` with BPE, the corpus tokenised once and read through a memory map, checkpoints of the model and AdamW's state with resume, and periodic validation and samples; Tiny Shakespeare in GPT-2's tokens for tests, a larger corpus overnight. First `bench/train_gpt2.cr` measures a step of GPT-2 small on each GPU; `GPT2#forward` gains a batched form without a cache for it, whose rows give each sequence's own prefill bit for bit. Measured at batch 8 × 256: 402 ms a step on the GB10, 5,089 tokens/s, and 768 ms on the M5 Pro, 2,665 tokens/s, with the same losses on both; validation loss on Tiny Shakespeare fell from 4.16 to 3.60 in 20 steps. `MatMul` is 72% and 88% of the GPU time, a third of it the head's three products with the 50,257-token vocabulary. A night is about 147M tokens on the GB10, so Tiny Shakespeare (304K tokens) would be seen about 1,200 times: the trainer needs early stopping on validation loss for small corpora, and a corpus of tens of millions of tokens for overnight runs. Metal allocates 673 buffers a step outside its pool, 22 ms, where CUDA allocates none. Then `apps/finetune`: the text tokenised once into a file of 16-bit ids read through a memory map; each step's batch drawn by a generator seeded with the seed and the step, so a checkpoint needs no generator state; checkpoints of the weights, AdamW's state (`Optimizer#state` and `#restore`) and the step, written whole and then swapped in; a warm-up and cosine learning rate; validation on fixed windows of the text's last tenth, keeping the best weights and stopping after a patience; and `best/` and `model/` directories that `apps/server` serves. A run resumed from a checkpoint matches one that never stopped, bit for bit.

<a id="decision-bw"></a>
## BW: real models and quantisation

A Llama-family instruct model at F32 first (BF16 loading, RMSNorm, RoPE, SwiGLU, grouped-query attention, `tokenizer.json`, a ChatML template), then `Q8_0` and `Q4_0` (M10), measured against that F32 baseline by perplexity; FP4 formats later, if a model needs them (decided). Tensor cores, if ever, would be a precision setting on the existing GPU devices, not a device of their own, as they give up bit-identity.

<a id="decision-by"></a>
## BY: after the first fine-tune

Time only the training steps in `finetune`'s progress, then add dropout (decided). Fine-tuning GPT-2 small on Tiny Shakespeare found its best validation loss, 3.34 from about 4.16, at step 200, after about 1.3 passes over the text; by step 700 training loss was 2.3 and validation 3.76, and patience stopped the run. Dropout is a primitive, `Op::Dropout`, whose mask is a hash of the seed and each element's position in 32-bit integer arithmetic, so every device makes the same mask and no random numbers are uploaded; its gradient is the same mask on the gradient. GPT-2 takes a `Dropout` in training and applies it where Hugging Face's does, and `finetune` uses 0.1 by default, seeded by the step, so resumes keep their bits. Measured on the same run with dropout 0.1, validated every 50 steps: the best validation loss came at step 500, 3.315, against step 200 and 3.344 without; by step 700 it had risen 0.03 from its best, against 0.41, and the gap between training and validation loss was about 0.35 rather than 1.45. Overfitting nearly stops, but the best loss barely moves, so the size of the text, 300K tokens, is now the limit.

<a id="decision-bz"></a>
## BZ: a corpus of code

Fine-tune GPT-2 small on the Crystal standard library and measure it on held-out methods (decided). `scripts/make_code_corpus.sh` concatenates the library's 1,646 files, 9.1 MB or 4.1M tokens (2.2 bytes a token, since GPT-2's vocabulary has few tokens for runs of spaces), in an order shuffled by a checksum of each path, so the validation tenth is whole files from every part of the library. `bench/code_eval.cr` takes about 40 methods from those files. Each model is shown the file up to a `def` line and measured four ways: the loss of the real body; whether its greedy completion closes with an `end` at the `def`'s indent; whether the file with that completion parses; and whether the first line, or the whole completion, matches the real one. It doesn't type-check, because Crystal checks only methods a program calls, so a type check would pass any body; tests to run would need code written for them. Measured on 40 held-out methods after 6,000 steps on the GB10 (batch 4 × 512, dropout 0.1, 3.3 passes over the text; validation loss 1.22 at step 250 and 0.99 at the end, still falling, with training loss level with it): body loss fell from 2.03 to 1.09; completions that close went from 6 to 30, that parse from 6 to 29, and first lines that match from 1 to 8; none matched exactly. GPT-2 small mostly repeats comments or writes other languages; the fine-tuned model writes Crystal's grammar but often the wrong logic, and its failures are mostly loops of greedy decoding, such as `builder.builder.builder…`. A sample prompt that ends in a space, such as `"  def "`, gives samples of only spaces: GPT-2 attaches a space to the word after it, so a lone space token is almost always indentation, and after one the next token is another space 77% of the time in this corpus.

<a id="decision-ca"></a>
## CA: the CUDA context across threads

Make the context current on whichever thread calls the driver, rather than run GPU work in an `Isolated` execution context (decided). Crystal 1.22 moves a fiber to another thread after a file write, and a CUDA context is current per thread, so a fine-tune failed with `CUDA_ERROR_INVALID_CONTEXT` after exporting its best weights. Each `CUDA::Context` call now binds the context when the calling thread differs from the last one's, a thread-local read of 3.8 ns, and the host stub keeps a context per thread so the specs catch a call that skips it. Pinning the work with `Isolated` would have made correctness depend on every caller, and finalizers, which free device memory on whatever thread collects, would still need the check.

<a id="decision-cb"></a>
## CB: a bigger model to fine-tune on code

GPT-2 large rather than XL (decided). XL's first step took 5.0 s on the GB10, but its memory ran out early in the second; large measured 2.6 s a step with about 67 GB in use. Its runs were then killed for memory too, every few hundred steps, which Decisions CC and CD address.

<a id="decision-cc"></a>
## CC: memory in the progress lines

`finetune` reports the system's memory in use, on CUDA the device memory tensomite holds (`CUDA#device_bytes`) and its pool's share, and the collector's heap (decided). The large runs were killed by the kernel with nothing in the logs to say what had grown; the lines then showed memory flat for hundreds of steps and the process killed holding about 131 GB, the state plus two steps' worth.

<a id="decision-cd"></a>
## CD: deterministic release of a step's memory

Free each intermediate buffer as soon as the last node of the same realize that reads it has run, opt-in through `Tensor.realize(tensors, release: true)`, which `Optimizer#step(loss)` uses (decided). The collector cannot see device memory, and it is conservative: a stale pointer to any of the step's collections of nodes, such as the scheduler's list or autograd's table of gradients, keeps every buffer of the step, about 60 GB on GPT-2 large, and the next step's 60 GB then exceeds the GB10. Emptying those collections would patch the holders found so far; releasing at the end of the step would be deterministic but leave the peak; releasing as the step goes is both, since the forward pass's activations go back to the pool as the backward pass finishes with them. Roots keep their buffers, as do `Write` nodes and the buffers they write into, and a released node raises when read. Reuse within the step relies on each device running work in the order it is submitted: one CUDA stream, one Metal queue. Inference still realises without it.

<a id="decision-ce"></a>
## CE: the schedule for a bigger model

End the learning-rate schedule near where validation peaks, 3,500 steps for GPT-2 large on the Crystal corpus (decided). With the 9,000-step schedule large's best validation loss, 0.885, came at step 3,250, while the learning rate was still 3.2e-5, and patience stopped it at 4,750. Ending the cosine decay at 3,500 gave 0.868, and a body loss of 0.786 on 200 held-out methods against 0.807. Large still began to memorise within the last few hundred steps, after about 1.8 passes over the text, where small did not in 3.3.

<a id="decision-cf"></a>
## CF: recording the code fine-tunes

The 200-method results, the schedule finding and an analysis of first lines, with `scripts/compare_first_lines.py` to repeat it (decided). On 200 held-out methods, fine-tuned large closes 84–87% of completions and parses 82.5–85%, against small's 80.5% and 79.5%, with a lower body loss, but matches the real first line of 14–16 methods against small's 23. Of the methods only one model matched, 11 went to small and 4 to large; at least 7 of small's 11 copy the opening of a neighbouring method in the prompt, such as `check_division_by_zero other` in `BigRational#%`, where large writes plausible code of its own. Continuing the `def` line, which can never match, does not explain it: large does so less often than small. Why the larger model copies less is not known; it saw the text 1.9 times against small's 3.3.

<a id="decision-cg"></a>
## CG: after the review of 7 November

Llama-family models at F32 become M9 and quantisation M10, renumbered rather than only reordered, as Decision BW decided; the apps get a section of their own; Decision AA is recorded as done for training (decided). References to M9 and M10 in earlier decisions were renumbered with them. Before M9: a GPT-2 XL fine-tune on the GB10, then Metal's allocations that miss its pool (673 a step) and a fused `LogSoftmaxGrad` (about 13 ms a step on the GB10, the same for any GPT-2 size, so it does not hold up the XL run). M8's T4 exit stays open until a T4 is at hand.

<a id="decision-ch"></a>
## CH: after the XL fine-tune

Record it, then start M9 (decided). GPT-2 XL on the Crystal corpus, 3,000 steps at 5.1 s each with about 65 GB in use throughout, reached a best validation loss of 0.855 at step 2,750, against large's 0.868; on 200 held-out methods its body loss is 0.764 against large's 0.786, with 165 that parse against 165, 20 first lines against 16 and 5 exact against 2. Doubling the model again bought a fifth of what going from small to large did (0.148 then 0.022), so the 3.7M tokens of text, not the model, now set the limit.

<a id="decision-ci"></a>
## CI: coalesced row ops on CUDA

In the pass of a fused row op that writes each element, thread `t` takes elements `t`, `t + threads` and so on, rather than its own chunks of 16 (decided). A warp's 32 threads read addresses 64 bytes apart in the chunked order, which the GB10 served at about 91 GB/s for `LogSoftmaxGrad` where a plain `Sub` over the same rows ran at about 241; the Apple GPU's caches absorb it, at 213 GB/s. Each element's result depends only on its inputs and the row's totals, so the order changes no bits; the sums keep their chunked order. Measured on the GB10 for GPT-2 small: the six row ops went from 57.2 to 44.3 ms a step, and the step from 401.3 to 388.4 ms. `LayerNormGrad` fell from 8.0 to 4.6, `Softmax` from 8.0 to 4.8, `LogSoftmaxGrad` from 13.1 to 10.8, `LogSoftmax` from 16.7 to 14.6 and `LayerNorm` from 4.9 to 3.0; `SoftmaxGrad`, whose rows of 256 run 16 threads a block, did not move. The cross-entropy pair still moves about 140–150 GB/s against about 240 for a plain elementwise op, which is the sums' chunked reads; coalescing those, through shared memory to keep their order, is left as a follow-up.

<a id="decision-cj"></a>
## CJ: M9 in five PRs

`BF16` loading; Llama's pieces (SiLU, RMSNorm, RoPE, grouped-query attention) as composites of existing ops, fused only where a profile shows the need; `tokenizer.json`; the Llama model with fixtures from PyTorch; then ChatML and a chat endpoint (decided). `BF16` weights widen to `F32` in `SafeTensors#[]`, so every device and op sees `F32` as before; SmolLM2-135M-Instruct's 134.5M weights widen in half a second.

<a id="decision-ck"></a>
## CK: after M9

Tag v0.2.0, then M10 (decided). v0.2.0 holds everything since v0.1.0: fused training, `apps/server` and `apps/finetune`, fine-tuning on code, a training step's buffers released as it runs (Decision CD), and M9, Llama-family models at F32 with chat. A chat without a system message gets the one its chat template adds, as Hugging Face's own template does (Q-BQ, decided), so SmolLM2 answers as it was tuned to; `--system` overrides it.

<a id="decision-cl"></a>
## CL: M10 in five PRs

The GGUF reader with `F16`, the tokeniser from GGUF metadata and `Llama` from GGUF; block dtypes Q8_0, Q4_0 and Q4_1 for leaves stored `[outputs, inputs]`, from GGUF and from `Tensor#quantize`; the CPU oracle kernels, matmul with activations quantised to Q8 and integer dot products as ggml does, and a perplexity bench; Metal kernels; CUDA kernels (decided). Q4_1 joins the plan because the published Q4_0 SmolLM2 holds 3 Q4_1 tensors and a Q8_0 embedding. Quantised weights keep GGUF's `[outputs, inputs]`, with blocks along the inputs, because each output is then a dot product along whole blocks. llama.cpp's converter reorders query and key rows for its rotary layout, and loading reorders them back.

<a id="decision-cm"></a>
## CM: measuring quantisation

M10's exit is judged by the mean KL divergence from the F32 model, over 16 windows of 128 tokens of Tiny Shakespeare, not by perplexity (decided). On a text a model is too sure of, quantisation noise lowers perplexity: GPT-2 "improves" from 139.4 to 126.6 with its matrices at Q4_0, while its KL divergence is 0.080. Two rules:
  1. A format's budget, as a guard rail: at most 0.01 nats a token at Q8_0, and 0.3 at Q4_0, with embeddings at Q8_0 or better. Measured on the CPU: SmolLM2 0.005 (Q8_0), 0.154 (llama.cpp's Q4_0) and 0.252 (tensomite's plain Q4_0); GPT-2 0.001 (Q8_0) and 0.080 (Q4_0), with embeddings at F32, since its tied embeddings at Q8_0 add about 0.05. Small models suffer most from 4 bits, and better quantisers, such as llama.cpp's importance matrix, are a later project.
  2. A kernel's budget: a GPU's predictions stay within 0.001 nats a token of the CPU's on the same quantised model, so GPU kernels add next to nothing to what quantisation costs.

<a id="decision-cn"></a>
## CN: quantised kernels correct first

M10's GPU kernels take one thread per output, summing its blocks in the host's order, and a follow-up makes decode fast on both GPUs (decided). On the M5 Pro, Q4_0 decodes only 1.5 times faster than F32, though it reads 7 times fewer bytes: about 9 GB/s of weights, against 41 at F32. Too few threads share each output, and every token pays for hundreds of dispatches. The follow-up gives each output a SIMD group of 32 threads that share its blocks and add their sums at the end, which changes the order of additions, as Decision CM's kernel budget allows.

<a id="decision-co"></a>
## CO: after M10

First the decode follow-up of Decision CN, then M11 (decided). A first try gave each block's 32 elements to 32 lanes and added their integer products across the warp: exact, but five shuffles per lane per block made decode on the GB10 slower, 44 tokens a second against 93. The second gives each lane whole blocks instead, lane l taking blocks l, l + 32 and so on, and adds the lanes' contributions in block order, so it keeps the host's bits and does no more integer work than one thread per output. `BlockMatMulMode` picks lanes for products of fewer than 65,536 outputs and threads otherwise; `TENSOMITE_BLOCK_MATMUL` sets the mode, so the modes can be timed against each other. On the GB10, SmolLM2's Q4_0 decodes at 88.5 tokens a second on threads and 169.4 on lanes; with a threshold of 8,192 outputs, which gave its 49,152-word head threads, at 163.8, so the threshold rose to 65,536, and every product of one-token decode runs on lanes. On 16 windows of 128 tokens, where most products are wide, the modes are within noise of each other: 1.3 s on threads, 1.4 on lanes and 1.2 on `Auto`. On the M5 Pro, the modes make no difference: about 120 tokens a second in decode and 1.2 s for the 16 windows, in each mode, so its decode is bound by something other than the quantised matmul.

<a id="decision-cp"></a>
## CP: profiling before M11

The profilers take Llama-family models and GGUF files as well as GPT-2, as `bench/profile_decode.cr` (Metal) and `bench/profile_decode_cuda.cr` (CUDA), before any work on M11 (decided). On the M5 Pro, quantised decode runs at the same 120 tokens a second whether its matmul runs on threads or lanes, so something else bounds it there; the profile, which splits a decoded token into encoding, allocation, waiting for the GPU and host ops, and GPU time by op, says what.

<a id="decision-cq"></a>
## CQ: fusing Llama's composites

RMSNorm becomes one row op and RoPE one elementwise op, before M11 (decided). The profiles of SmolLM2's Q4_0 decode show 1,450 dispatches a token on the M5 Pro and 1,480 launches on the GB10, each costing about 3 µs however little it does: 4.3 ms of a 6.0 ms token waiting for the GPU on the M5 Pro, 2.9 ms of 5.2 launching on the GB10. RMSNorm's composite was 7 ops and RoPE's 5, run 61 and 60 times a token. Fused, the tiny Llama's decode goes from 87 ops a token to 41. The fused ops compute what the composites compute, operation for operation, on host devices, so the host's logits do not change; RoPE, which only multiplies, negates and adds, gives the same bits on GPUs, and RMSNorm sums its rows in chunks there, as LayerNorm does. Both keep gradients: RMSNorm's as a composite, and RoPE's as `g · cos` plus the transpose of `rotate_half` applied to `g · sin`. Measured after it, per decoded token of SmolLM2's Q4_0: the M5 Pro went from 6.03 ms and 1,450 dispatches to 4.72 ms and 784, and the GB10 from 5.21 ms and 1,480 launches to 3.61 ms and 814, with its uploads down from 154 to 2, since the composites had uploaded their constants each token.

<a id="decision-cr"></a>
## CR: joining projections that share an input

`Linear.merge` joins the query, key and value projections, and the MLP's gate and up, so a Llama block runs four products a token instead of seven (decided). After Decision CQ, the quantised products were the largest cost left, 58% of the M5 Pro's GPU time, at two dispatches each. Quantised weights join by rows and `F32` ones by columns; each part's weight becomes a view of its share, so nothing is held twice, and `Llama` joins them when it loads or quantises. A projection whose weight is replaced, as in training, runs on its own again. Each output is still its own product of the same quantised input, so the logits keep their bits: the tiny Llama's decode goes from 41 ops a token to 35, and SmolLM2's should lose 90 products, 180 dispatches.

<a id="decision-cs"></a>
## CS: a larger model before choosing

Profile SmolLM2-1.7B at Q4_0 before choosing decode's next work, since the 135M model mostly measures dispatch overhead (decided). After Decision CR, the 135M model decoded in 3.76 ms a token on the M5 Pro and 3.15 on the GB10, from 4.72 and 3.61. The published 1.7B Q4_0 GGUF stores its embeddings as Q6_K, which tensomite cannot read, so the profilers take `--quantize TYPE` to quantise the original weights after loading. The 1.7B model took 7.00 ms a token on the M5 Pro and 7.11 on the GB10, against 13 times the weights, with quantised products 71–73% of GPU time: its decode is bound by reading weights.

<a id="decision-ct"></a>
## CT: writing quantised models

Use llama.cpp's `llama-quantize --pure` to make GGUF files for now, rather than a writer of tensomite's own (decided). Its Q4_0 matches tensomite's quantiser byte for byte, and `--pure` keeps every matrix at the one format; without it, Q4_0 stores embeddings as Q6_K. Revisit when tensomite makes formats llama.cpp does not.

<a id="decision-cu"></a>
## CU: the GPUs before M11

Close the gap to llama.cpp's GPU decode before M11's CPU kernels (decided). On SmolLM2-1.7B at Q4_0, llama.cpp decodes in 4.73 ms a token on the M5 Pro and 4.85 on the GB10, 1.5 times faster than tensomite on both; on the GB10's CPU it takes 11.4 ms, 88 tokens a second, M11's target. About 963 MB of weights a token at the GB10's 273 GB/s puts the floor near 3.5 ms. The work, in order: RMSNorm, the quantised products, then attention.

<a id="decision-cv"></a>
## CV: RMSNorm's order

A fast GPU RMSNorm may sum its row in its own order (decided). The GPUs already summed in chunks, within 1e-5 of the host, so no bits were given up. Up to 512 threads a row, reading neighbouring elements together and adding in a tree, took a row of 2,048 from 10.3 µs to 6.2 on the M5 Pro and from 12.5 to 6.9 on the GB10, 0.2 ms a token; an `Add` of the same row takes 2.8.

<a id="decision-cw"></a>
## CW: the quantised products

Wider reads and more outputs a group, keeping the host's bits (decided). On CUDA, weights read two bytes at a time and activations four, multiplied four pairs an instruction with `__dp4a`, took SmolLM2-1.7B's products from 5.68 ms a token to 4.71, the whole token to 5.9: one output a warp was fastest, and two, four or eight were no faster, though grouped outputs share their activations. Adding in block order costs CUDA nothing: the same kernel adding in a tree, `BlockMatMulMode::Unordered`, took 4.88. On Metal, which has no `__dp4a`, the same design was slower than the byte-at-a-time kernel at every count of outputs a group: emulating `__dp4a` with shifts gave 8.78 ms at one output and 5.97 at four, against 5.14; summing Q4 products in floats, exactly, since each is an integer below 2^24, gave 5.29 at four. Grouping helped Metal, by a third from one output to four, and adding in block order cost it 0.36 ms (5.29 against 4.93 unordered). Shared memory reserved for 32 outputs a group, 17 KB, slowed both GPUs by leaving room for fewer groups.

<a id="decision-cx"></a>
## CX: Metal's lanes kernel

Metal keeps the byte-at-a-time kernel, one output a SIMD group, and `Unordered` stays on both GPUs for measurement (decided). Neither exactness nor grouping explains the gap to llama.cpp on the M5 Pro: unordered, the products still took 4.93 ms. llama.cpp's Metal kernel differs in what remains: half a block a lane, 16 blocks a pass, and `F32` activations with no quantising pass. A next attempt starts from those, measured against 5.14 ms.

<a id="decision-cy"></a>
## CY: after the quantised products

Fused attention next, before reworking Metal's lanes kernel or starting M11 (decided). Decoding SmolLM2-1.7B, attention is three dispatches a layer, a matmul for the scores, a softmax and a matmul with the values, 72 a token and 0.7–0.9 ms of GPU time at about 80 positions, writing the scores and weights out and reading them back; it grows with the context.

<a id="decision-cz"></a>
## CZ: how attention fuses

`Tensor.attention` makes one `Op::Attention` on GPUs for at most 8 query rows per head (16 since Decision FE) and 4,096 positions (256 since Decision EZ), as decoding has, and the composite otherwise; host devices always compute the composite, so their bits do not change (decided). The kernel takes one threadgroup per query row of a head: scores into shared memory, their maximum and sum, then the weighted values. It adds in the orders the composite's kernels do: dot products in chunks of 64, as the matmul kernels sum, the exponentials in chunks of 16, as softmax does, and the weighted values in chunks of 64. So on CUDA it has the composite's bits, and decoding one token at a time still gives a prefill's logits bit for bit, as shape invariance (Decision K) requires. Its gradient recomputes the softmax weights from the composite. A first kernel found every key and value with `offset_of`'s divisions and left each output column's sum to one thread: 1.73 ms a token on the GB10 and 1.33 on the M5 Pro, against 0.73 and 0.92 for the three ops. Stepping through each head's keys and values by stride, and sharing each column's sum among threads, gave 0.42 ms and 0.70: SmolLM2-1.7B at Q4_0 then decodes in 5.71 ms a token on the GB10 and 6.60 on the M5 Pro.

<a id="decision-da"></a>
## DA: after fused attention

Rework Metal's quantised products along llama.cpp's lines, then cut CUDA's launch overhead (decided, then revised by Decisions DB and DC). After Decision CZ, SmolLM2-1.7B at Q4_0 decoded in 6.60 ms a token on the M5 Pro, 1.40 times llama.cpp's 4.73, and 5.71 on the GB10, 1.18 times its 4.85; the M5 Pro's quantised products took about 5.1 ms of the 6.6.

<a id="decision-db"></a>
## DB: quantising inside the product

Activations stay quantised by their own pass (decided). Quantising a decoded row inside each product's kernel, into each threadgroup's shared memory, removed a dispatch per product, 97 a token, but every threadgroup of 4 outputs quantised the whole row again before its first product: the products took 10.13 ms a token on the GB10, from 4.7–4.9, and 8.86 on the M5 Pro, from 5.16. Folding one pass into another pays only when the work duplicated is small beside the dispatch saved.

<a id="decision-dc"></a>
## DC: CUDA graphs

Deferred, and M11 next (decided). Decoding SmolLM2-1.7B on the GB10, the CPU spends about 1.1 ms of a 5.7 ms token launching kernels and then waits about 4.3 ms for the GPU: the launches overlap the GPU's work, which bounds the token, so graphs, which cut the CPU's cost of launching, would save little more than the GPU's gaps between kernels. They would matter for small models, where launching and waiting are about equal, as for the 135M model's 1.2 ms and 1.4; a decoded token's changing arguments, such as the cache's length, would also need each replay's parameters updated. Revisit when small models matter, or when the GPU's own time falls near the launches'.

<a id="decision-dd"></a>
## DD: M11 in four parts

A CPU decode profiler; a fast single-thread quantised matmul with the oracle's bits; its outputs shared among threads; then the host kernels the profile shows next (decided). The fast kernels serve both host devices, `CPU` and `BLAS`, since they give the oracle's bits, and the naive version stays as `Quant.matmul_reference`, which the specs compare them with (Decision M's oracle). On SmolLM2-1.7B at Q4_0, decoding on the CPU went from 414 ms a token to 108 on one thread on the GB10, and from 365 to 88 on the M5 Pro; on all threads, to 19.5 and 14.0, against llama.cpp's 11.4 and 6.7. A first pool, a `Fiber::ExecutionContext::Parallel`, gave no gain on the M5 Pro and a loss on the GB10: a product's spans take 50–200 µs, and its parked threads woke after the first had done them all. Workers that spin on a counter, one fewer than the threads with the calling thread working too, take a span within a microsecond.

<a id="decision-de"></a>
## DE: building for the CPU at hand

Builds stay portable by default, and `ops.yml` offers native ones, `ops bn` and `ops run-native` with `--mcpu=native`, leaving the choice to whoever builds (decided). Native builds decode SmolLM2-1.7B 11% faster on the GB10 and 17% on the M5 Pro on all threads, and 1.6–1.85 times faster on one; enabling the 8-bit dot product alone (`--mattr=+dotprod`) changed nothing. That flag tested whether LLVM would use `sdot`, not what it is worth: the Q4 loop then multiplied unsigned nibbles by signed bytes, which only `usdot` (the i8mm extension, which `native` enables on both machines) matches, so `+dotprod` builds kept widening multiplies (amended by Decision DF). Hand-written `sdot` in inline assembly was set aside: code to maintain, on one architecture.

<a id="decision-df"></a>
## DF: after reviewing issues #113–#127

Fix the pool (#113, #125), take the serial work out of each quantised product, then rework the Q4 loop, keeping the oracle's bits, before `Tensor#to_a` (#123) and the documents (decided). On `main`, decoding SmolLM2-135M on the CPU hung in `SpinPool#run` here: a worker's stale span claim, as #113 described. Before a product's threads started, copying its activations through `offset_of` and quantising them on one thread took 2.1 ms of a 16.8 ms token (135M, 4 threads); reading dense activations in place, and quantising through pointers with rounding by truncation, took 0.23 ms. The Q4 loop then subtracts 8 from each nibble as it unpacks, so both sides are signed and LLVM emits `sdot` under `+dotprod` or `native`; the integer is the same, since Σ(q − 8)·y = Σq·y − 8·Σy. Two weight rows share each pass over the activations. `F16` scales stay a lookup in a table of every half's value: LLVM's `llvm.convert.from.fp16` failed to link with Homebrew's Crystal 1.22.2, inline assembly was set aside, and widening in registers (the bits moved to a `Float32`'s place and multiplied by 2¹¹², exact for every half) cost about 1 ns more a scale than the lookup, one scale for every 32 weights, which slowed SmolLM2-1.7B's tokens by 3–5 ms on both machines. With the three changes, SmolLM2-1.7B at Q4_0 decodes on all threads in 7.17 ms a token on the M5 Pro (6.36 native) and 12.8 on the GB10 (11.2 native), from 10.7 and 16.6, against llama.cpp's 6.7 and 11.4; the quantised products are 84–89% of a token. Each output still adds its blocks in order, so the bits are the reference's.

<a id="decision-dg"></a>
## DG: after M11

M11 closes, then the documents (#114 to #120: first the stale parts of `DESIGN.md`, `HANDOFF.md`, `README.md` and `DEVELOPMENT.md` and `Quant`'s comments, then a glossary, then the measurement history and the decisions moved into files of their own), then generation and the server (#121, #122, #127) (decided). The remaining CPU costs are small beside the products, 84–89% of a token, and the GPUs' gap to llama.cpp, 1.40 times on the M5 Pro, is now the project's largest.

<a id="decision-dh"></a>
## DH: the understanding checks since Q-BO

Written up in `faq/` now, before the glossary, which links to them (decided). Sixteen pages: Q-BP, Q-BR, Q-BT to Q-BY, Q-CA to Q-CC, Q-CE to Q-CG, and two checks from M11 that had no label, Q-CI (a table against arithmetic) and Q-CJ (the serial share). Checks never answered have their answers folded, as every page does, so each can still be tried first. Q-BQ, Q-BS and Q-CD were decisions, not checks.

<a id="decision-di"></a>
## DI: what the design keeps of its history

`DESIGN.md` describes the system as it is, with one table of current baselines, so that a regression shows against a number; a lesson learned the hard way stays as a short `> [!NOTE]` "Why this design?" callout that names its decision, so it is not relearned; the dated before-and-after figures go, since the decisions and the pull requests hold them (decided). This revises #119: the decisions move into a file of their own, and no measurement notebook is kept.

<a id="decision-dj"></a>
## DJ: the order of generation and the server's issues

One `Cache` and one `generate` for both models first (#127), then the head on the last position only (#121), then sampling without sorting the vocabulary (#122) (decided). The shared `generate` meant the other two changed one copy rather than two. With them, a 64-token GPT-2 prefill that keeps only the last row ran at 712 tokens/s against 578 on `BLAS` in the Linux container, and a top-40 pick from 50,257 logits took 197 µs rather than 6,603, choosing the same tokens for the same seed.

<a id="decision-dk"></a>
## DK: delegating to a cheaper model

Well-specified, mechanical tasks go to a subagent on Sonnet: refactors whose checks prove them, benches, specs, documentation tables (decided). Design, diagnosis and review stay with the main session, which writes each task's brief, reviews the diff and reruns the checks; work whose difficulty is judgement, such as a race, a regression or what a callout should say, is not delegated. Each pull request says what was delegated. Reviewed after the first delegated task, to see whether it saved more than the brief and the review cost.

<a id="decision-dl"></a>
## DL: the subagent's standing brief

An agent definition, `.claude/agents/implementer.md`, holds what every delegated task needs: where the conventions are, the rules that matter (bits, hot loops, comments, documents), the checks and their commands, what not to do (commit, push, open pull requests), and how to report (decided). A task's brief then carries only the task. Its last section, lessons from earlier tasks, grows as reviews find mistakes worth not repeating. Sonnet only, until the approach is shown to help.

<a id="decision-dm"></a>
## DM: skills, then Metal's quantised products

Two skills, training a model and fine-tuning one, ship in `.claude/skills/` and are kept current with the shard, so that a project depending on tensomite can link them from `lib/` (decided; #143, delegated under DK). Then Metal's quantised products, the largest gap to llama.cpp left on the GPUs (Decision CX). Four of the lanes kernel's modes, ordered or not and with 1 or 4 outputs a SIMD group, ran within 3% of one another on SmolLM2-1.7B, so the kernel's inside was not the limit.

<a id="decision-dn"></a>
## DN: the fixed cost of a quantised product on Metal

On the M5 Pro each of SmolLM2-1.7B's quantised products took about 13.8 µs plus its weight's bytes at 254 GB/s, which fits all five shapes to within 1 µs; with every op timed alone the GPU total was 101% of the batched wall time, so the cost is in the GPU's work, not the profiler's. Each product is two dispatches, and the first, quantising the activations, ran one thread per block: 64 threads for a row of 2,048, each reading its 32 values in turn. It now runs one SIMD group per block, a lane per value, with `simd_max` and `simd_sum`; the largest magnitude and an integer sum are exact in any order, so the bits are unchanged (decided). The per-kernel profile times the quantising as `Quantize`, apart from the product. A token then took 6.10 ms rather than 6.63, with the same bits; the quantising took about 3 µs, as long as an `Add`, and each product 7.4 µs plus its bytes at 250 GB/s. Quantising inside the product's kernel, which would save the dispatch, stays out: it was twice as slow (Decision DB).

<a id="decision-dp"></a>
## DP: what limits a quantised product on Metal

A measurement first (decided): `bench/dispatch_metal.cr` timed, in the normal batched mode, a dependent `Add` at 1.6 µs and each quantised product at 5.9 µs plus its bytes at 252 GB/s on the M5 Pro; the per-kernel profile about doubles both. So the fixed cost was half dispatches and small, and the rate was the lever. Two measurement modes followed: `Stream`, which only reads each weight row as 16-byte words, ran SmolLM2-1.7B's products at 263–295 GB/s and a token in 5.36–5.43 ms against `Lanes`' 6.04–6.05. A first `Loads`, the lanes kernel's loads without its arithmetic, ran 20% slower than `Lanes`: its byte loop had a bound known only at run time, so it did not compile to the same loads.

<a id="decision-dq"></a>
## DQ: where the lanes kernel's time goes

With `Loads`' byte counts fixed per format, and `StreamActivations` reading the activations beside `Stream`'s weight words, one run on the M5 Pro split the 0.62 ms a token between `Lanes` (6.05 ms) and `Stream` (5.43) (decided): the arithmetic 0.23 ms (`Lanes` against `Loads`, 5.82), the weights read a byte at a time from each lane's own block 0.30 ms (`Loads` against `StreamActivations`, 5.52), and the activations 0.09 ms. The per-kernel rates moved by up to 10% between runs, so modes are compared within one run.

<a id="decision-do"></a>
## DO: readiness for porting autoresearch

A milestone, M13, takes the library's correctness gaps for a Crystal port of `karpathy/autoresearch`: optimizer groups and a hook for grouped updates, elementwise helpers, per-token cross-entropy, RMSNorm without a weight, a configurable BPE pattern, and the compile time of an app (decided). Its exit is the port's model and optimizer matching fixtures from the PyTorch original on CPU, CUDA and Metal, and a scaled-down run inside its time budget. 64-bit sizes, fused attention for training and BF16 compute go to a later milestone on scale: at 16 sequences of 2,048 tokens a micro-batch fits under 2 GiB, and composite attention gives the same answer. The port's data tools and the app itself are apps, not the milestone.

<a id="decision-ds"></a>
## DS: release 0.4.0 for a training app's gaps

A training app built on tensomite found five gaps (decided: 0.4.0 holds two, then 0.5.0 batched decoding). 0.4.0: `bpe.cr` compiles when required alone, and `cross_entropy` gains `reduction:` (`:mean`, `:sum` or `:none`, each row's loss) and `ignore_index:`, which masks rows out of the sum and the mean's count. Weighting is the caller's, on `:none`'s `[n]` losses, since a weighted mean that divides by the weights' sum is wrong for advantages that sum to about zero; it replaces a dense `[positions, vocab]` mask, about 270 MB a step at a vocabulary of 8k and 16 × 512 tokens. Next: batched decoding with a cache (0.5.0), then saving quantised weights as GGUF. Tokeniser training stays outside the library for now. This part is also M13's per-token cross-entropy; the targets are still read on the host, which costs little, since the graph is not yet running when the loss is built.

<a id="decision-dt"></a>
## DT: batched decoding with a cache

Packed rows with attention per row (decided; a fused ragged attention can follow if a profile asks for it). A training app plays 32 to 64 reinforcement-learning episodes at once; each call appends 0 to 300 tokens to each row, its own or the harness's, rows run from 30 to several thousand tokens, a row's cache lives for a whole episode, and a row's logits must not depend on its neighbours. Lockstep decoding meets none of that, and left padding with masks moves each row's keys to other places in its chunked sums, so its bits would depend on the batch. Instead `BatchCache` keeps a `Cache` per row with its own length, `forward` and `forward_last` pack every row's new tokens into one tensor for the products, and attention runs per row through the same code as one sequence. Each row's logits then have the bits it gets alone on every shape-invariant device: a spec checks it on CPU, SimDiscrete and the CUDA stand-in, for GPT-2 and a tiny Llama, across ragged appends with idle rows. `reset(row)` reuses a finished row's slot and buffers. On a 30M-parameter Llama shape, one token a row a step, the batch ran 3.9, 5.5 and 5.5 times as fast as one row at a time at 8, 32 and 64 rows on BLAS in the 4-core container, 3.4, 5.2 and 5.4 times on Metal on the M5 Pro (536 tokens/s at one row, 2,890 at 64), and 2.9, 4.3 and 4.2 times on CUDA on the GB10 (869 at one row, 3,694 at 32). Past 32 rows each row adds about 0.33 ms a step on Metal and 0.28 on CUDA: the per-row ops of 8 layers' attention, about the same on two GPUs whose dispatches cost differently, which suggests the host's work per op, building the graph and encoding it, as much as the GPUs'. A profile of a 64-row step is to tell them apart before a fused ragged attention is built.

<a id="decision-du"></a>
## DU: where a step of many rows goes

Profile a 64-row step before building a fused ragged attention (decided). On the 30M-parameter Llama shape, a step ran 3,180 dispatches, 2,560 of them per row: 512 attentions (one a row a layer), 1,024 rotations and 1,024 cache writes. On the M5 Pro the GPU was the limit: 17.8 ms of a 22.8 ms step waiting for it, against 4.8 ms of encoding and graph work; timed alone, attention took 12.3 ms, rotations 5.4 and writes 3.1, the products 2.2. On the GB10 the host was: 8.2 ms launching kernels and 4.9 ms building and scheduling the graph, against 4.0 ms waiting. So the per-row cost was about the same on both machines for different reasons, and the guess that the host set it held only on CUDA. Each per-row op does little work and pays its whole fixed cost: an attention of one query over about a hundred positions took 24 µs on Metal. Fewer, wider ops cut both costs.

<a id="decision-dv"></a>
## DV: fewer, wider ops for a step of many rows

In stages, measured after each (decided): first the rotations, packed, then one cache buffer for every row with a write that places each row's keys and values at its own position, then a fused attention over every row. Each keeps every row's bits. The rotations come first, being elementwise and exact: a Llama now rotates every row's new queries and keys in one op each per layer, each token by the cosines and sines of its own position, gathered once per step (`RotaryEmbedding#angles`), rather than two ops per row per layer, which takes a 64-row step of 8 layers from 1,024 rotations to 16. Measured, a step's dispatches fell from 3,180 to 2,174 and its allocations from 1,686 to 681; the step from 22.8 to 18.4 ms on the M5 Pro and from 17.5 to 12.5 ms on the GB10, whose launching fell from 8.2 to 5.2 ms and graph work from 4.9 to 2.4. The rotations' GPU time went from 5.4 ms to 0.1. What remains per row is attention (12.3 ms of GPU time timed alone on the M5 Pro, 8.0 on the GB10) and the cache writes (3.3 and 4.4); a fused attention over every row needs every row's keys and values in one buffer, so the shared cache comes next.

Stage 2, the shared cache: a `BatchCache` keeps each block's keys and values for every row in one buffer, `[rows, heads, capacity, head width]`, and each step writes every row's new ones in one op per block and kind, `Op::WriteRows`, which copies each token to its slot, `row * capacity + position`, in place, as `Write` does. A 64-row step of 8 layers then makes 16 writes rather than 1,024, each row's attention reads its slice of the buffer, and every row keeps its bits. The buffers now hold every row from the first call, not each row from its own first append. Measured, a 64-row step's dispatches fell from 2,174 to 1,166 and its writes' GPU time from 3.3 ms to 0.07 on the M5 Pro; the step from 18.4 to 16.2 ms there and from 12.5 to 10.8 ms on the GB10 (6,056 tokens/s), whose launching fell from 5.2 to 2.4 ms. What remains is attention, 512 ops, 12.3 ms of GPU time timed alone on the M5 Pro and 8.4 on the GB10, three quarters of each, and joining its per-row outputs (0.7 and 1.2 ms): stage 3.

Stage 3, the fused ragged attention: `Op::RaggedAttention` takes every row's new queries, `[tokens, heads, width]`, against the shared cache, with three entries per token (its row, the last position it may see, and the positions its row holds), and runs one threadgroup per query and head. The Metal and CUDA kernels call the same per-query function as `Op::Attention`, the mask's 0 and -infinity added as the composite adds them, so each row keeps its bits, which the specs check on the CUDA stand-in and in CI's Metal job. It serves rows of any number of new tokens, not only decoding's few, as long as each row holds at most `RAGGED_POSITIONS` positions; otherwise, and on host devices, attention runs per row. A 64-row step of 8 layers then runs 8 attentions rather than 512, and no joins. Measured on the 30M-parameter Llama shape, a 64-row step fell from 16.2 to 3.8 ms on the M5 Pro (15,934 tokens/s) and from 10.8 to 2.7 ms on the GB10 (22,382), with 150 dispatches rather than 1,166: the per-row masks, slices and copies went with the per-row attentions. Over the three stages a step is 6 times as fast as at 0.5.0 on both machines, and the products, which batching shares, are now the largest part of it (62% of the GPU time on the M5 Pro, 50% on the GB10), as they should be.

<a id="decision-dw"></a>
## DW: saving quantised weights

GGUF, written by tensomite (decided): `GGUF.write` writes `F32` and block-format tensors byte for byte, with typed metadata, and `Module#save` writes one for a path ending in `.gguf`; `Module#load` reads it back into a model built at `F32`, each quantised `Linear` weight or `Embedding` table taking the layout the module's own `quantize` gives. A training app's package held `F32` weights and quantised them on loading, so it was no smaller on disk than the unquantised model; at `Q8_0` the file is now about a quarter of the `F32` one. Safetensors has no block dtypes, and a format of tensomite's own would be one more to maintain, while GGUF is the format tensomite already reads. The names are tensomite's, not llama.cpp's, so these files are not for llama.cpp; writing a Llama under llama.cpp's names and metadata, so llama.cpp can run it, is a later step if wanted.

<a id="decision-dx"></a>
## DX: what comes after 0.7.1

Bookkeeping, then M13 (decided). The bookkeeping: `HANDOFF.md` rewritten, M13 and a later milestone on scale in `PLAN.md`, the FAQ pages for Q-CL to Q-DE, and M13's issues raised. Then M13 smallest first: RMSNorm without a weight, the elementwise helpers, optimizer groups and the hook, the BPE pattern, and the compile time. Metal's lanes kernel (DR) can come between them; the server's engine in the library, llama.cpp-format GGUF and CUDA graphs wait (Decision DC; a compiled step would be the better form of the last).

<a id="decision-dy"></a>
## DY: optimizer groups and grouped updates

Typed groups on `AdamW`, and a protected `updates` hook on `Optimizer` (decided). An `AdamW::Group` holds parameters and any of `lr`, `beta1`, `beta2`, `eps` and `weight_decay`; what it leaves out comes from the optimizer, and `initial_lr` lets a schedule scale each group's rate by one multiplier, as autoresearch's five groups need (G-02). `AdamW.new(params)` is one group, `lr=` sets every group's rate, and state is numbered across the groups, so one group saves what it did before and checkpoints resume bit for bit; two groups give each parameter the bits of a separate `AdamW` with its settings. `Optimizer#apply` now calls `updates(params, grads)`, by default each param's `update` in turn; an optimizer that updates params together, as Muon stacks matrices of one shape, overrides it and keeps its state through `keep`, so a step still realises once and `state` and `restore` work (G-03). Groups on the base `Optimizer` would have lost the settings' types, and `SGD` needs none; a separate base class for grouped optimizers would have made two ways to write one.

<a id="decision-dz"></a>
## DZ: cross-entropy's targets on the device

G-05's remaining part before G-09's compile time, as a pair of ops (decided). `Pick` reads each row's element at the column its `I32` id selects, and `Place`, its adjoint, writes each row's value there in a tensor of zeros; both give 0 for an `ignore` id, and both run on the host, Metal and CUDA. `cross_entropy` picks from the log-softmax, so the targets are never read on the host, and with `ignore_index` the mean's count is a `Pick` of ones, on the device too. The loss and its gradient keep the bits of the flat `gather` they replace, which a spec checks on every device. Building the index `row × classes + target` with tensor arithmetic would have run on the host on the GPUs, which have no `I32` kernels, and a one-hot product would have needed a `[classes, classes]` identity, 10 GB at GPT-2's vocabulary. A target out of range now raises `ExecutionError` when the loss is realised, as a `gather` id does, rather than `ShapeError` when it is built.

<a id="decision-ea"></a>
## EA: a fused cross-entropy, in M14

A fused cross-entropy for large vocabularies goes into M14, scale (decided; #183). With G-05's `Pick` and `Place`, cross-entropy in a GPT-2 small training step on the GB10 is three passes over the `[2048, 50257]` scores: `LogSoftmax` 13.9 ms, `LogSoftmaxGrad` 10.3 and `Place` 2.1, about 26 ms of 384, each limited by memory. One kernel per row that gives the loss and the gradient `softmax − one_hot` directly, as llm.c's does, would store neither the log-softmax nor `Place`'s zeros, saving an estimated 10 to 15 ms a step. It is a new kernel on three devices whose bits cannot match the composite's, so it waits for M14 rather than taking M13's last effort from readiness.

Built in M14 as two ops, `CrossEntropy` and `CrossEntropyGrad`, for `F32` logits; 16-bit logits keep the composite. The bits do match the composite's, on every device: a row's gradient has one nonzero before the softmax, so each of the composite's terms can be computed in its order without storing the row. A GPT-2 small step takes 379.6 ms instead of 384.0 on the GB10, and 720.8 instead of 741.3 on the M5 Pro.

<a id="decision-eb"></a>
## EB: the compile time of an app

Acceptable, with `-O3` for an edit-and-run loop on a GPU (decided; G-09, #165). A `--release` build of a GPT-2 training program takes 17.6 s after a one-line change on the GB10 and 8.9 s on the M5 Pro, since the whole program is one LLVM module; `-O3` without `--release`, a module per type, takes 2.2 s and 1.7 s. Its host code cannot inline across types and runs about three times slower on `BLAS`, but on the GPUs the host only builds and launches the graph: a training step took 385.4 ms against 383.5 on the GB10, and 737.8 against 749.0 on the M5 Pro, within noise. For autoresearch's five-minute experiments, a release rebuild would cost about 6% of each on the GB10 and 3% on the M5 Pro; `-O3` costs under 1%. No change to tensomite is needed: a precompiled library is not something Crystal offers, and a smaller `require` would save little, since only the code a program calls is compiled. `scripts/time_builds.sh` measures it again, and GUIDE says which build to use.

<a id="decision-ec"></a>
## EC: M13 met with its library part

M13 is met when its library gaps are closed, and the port of autoresearch is built in its own repository with tensomite as a dependency (decided). M13's exit was the port's: its GPT model and MuonAdamW matching the PyTorch original, and a scaled-down run inside its time budget. With the port elsewhere, that exit belongs to it, and tensomite's plan no longer waits on another repository's progress. Every library item is on `main` and released as 0.8.0, with specs on every device; the port's issues (A-01 to A-06, D-02 to D-05) are closed here, and the epic #156 stays open to gather the library gaps the port finds, as G-issues. Keeping M13 open until the port met its exit was the other option.

<a id="decision-ed"></a>
## ED: parts held in a `Hash`, and no part left out silently

`Module` collects the members of a `Hash` as it does an `Array`'s, and refuses to compile a module holding parts in any shape it cannot collect (decided; #188). The port of autoresearch keys value embeddings by layer, as `nn.ModuleDict` does, and `Module#each_child` skipped every instance variable but a `Parameter`, a `Module` or an `Array` of one, without a word, so an optimizer would never have trained them. A `Hash`'s members are named `name.key`, in insertion order, so `value_embeds.1.weight` matches PyTorch's name; a key holding a `.` raises, since it would make names ambiguous. Unions of modules, such as `Linear | Embedding`, and `nil` members of an `Array` are collected too. Any other instance variable whose type mentions a `Parameter` or `Module`, up to two levels of type arguments, fails to compile with a message naming it: a loud failure where there was a silent one. Raising for every unknown shape without supporting `Hash` would have left the port with its renaming map.

<a id="decision-ee"></a>
## EE: tensors over 2 GiB

Sizes widen to 64 bits on the host, and GPU kernels keep 32-bit index arithmetic, splitting a launch whose view reaches past 2³¹ elements, as PyTorch does (decided; option (d), G-01, #157). A tensor holds at most 2³¹ − 1 bytes: element counts, offsets, strides and byte sizes are `Int32`, and host buffers are `Bytes`, whose size is `Int32` too. Widening every GPU index to 64 bits would make each strided read divide in 64 bits, which NVIDIA's GPUs do several times slower and Apple's emulate. PyTorch keeps 32-bit index arithmetic and splits iterations whose reach passes 2³¹ (`can_use_32bit_indexing`), with each divisor turned into a multiply and a shift by a number fixed on the host; ggml avoids the division by mapping tensor dimensions onto the launch grid. So every workload that fits today keeps 32-bit arithmetic, and only a tensor over 2 GiB pays for splitting. A split reduction must break on a chunk boundary and carry the running total into the next launch, so its sum keeps the unsplit bits. The other options were 64-bit indices everywhere with a 32-bit variant where measurement demanded it, both variants of every kernel from the start, and chunking tensors below 2 GiB in every op. Stages, one PR each: the baselines in `DESIGN.md` (`bench/indexing.cr`); the host; CUDA; Metal; the readers' checks and specs of a 3 GiB tensor. The host's stage splits in two, since the 2 GiB limit is one of bytes, not elements: a `Slice(Float32)` holds 2³¹ − 1 elements, 8 GiB, and only `Bytes` and byte sizes overflow at 2 GiB. So stage 2a widens byte sizes to `Index` and puts host buffers on `Memory`, a pointer and a size, and every device then holds tensors of up to 2³¹ − 1 elements with its kernels unchanged; stage 2b widens element counts, which autoresearch's 128 × 2,048 × 8,192 logits, exactly 2³¹ elements, need.

<a id="decision-ef"></a>
## EF: element counts past 2³¹, deferred

Stage 2b of Decision EE waits for a real tensor of more than 2³¹ elements (decided). After stage 2a a tensor holds up to 2³¹ − 1 elements, 8 GiB in `F32`, on every device. The one known case past it, autoresearch's 128 × 2,048 × 8,192 logits, is exactly 2³¹ elements, and halving the micro-batch with gradient accumulation, which its training script already does, avoids it with the same maths; the summed gradients may differ in their last bits. Stage 2b rewrites every host kernel's indexing and every GPU launch path for that one tensor. Stage 5, the file readers' 2 GiB checks, comes next among the 64-bit work, then M14's other items. Stage 5 also covers quantised weights: `Q8_0` stores about 1.06 bytes an element, so a tensor of more than 2.02 billion elements, under the element limit, passes 2 GiB, as Llama 3's 405B embedding does at 128,256 × 16,384. The host's `Quant` kernels, `Tensor.from_blocks` and the GGUF writer therefore take `Memory`, and `Quant.quantize` keeps its `Bytes` result beside a new `quantize_memory`.

<a id="decision-eg"></a>
## EG: a broadcast's gradient in chunks on the GPUs

Where each output position of an `Unview` gathers more than 16 elements, Metal and CUDA fold them as `Sum` folds a run: each chunk of 16 summed alone in logical order, and the chunk results folded in chunk order (decided; #192). A threadgroup holds up to 32 adjacent positions across, so that their reads coalesce, by threads down that each fold whole chunks of a position; the bits depend only on the chunks and their order, never on which thread sums which. A first version gave each position a threadgroup of its own, whose threads read one column 4,096 floats apart: a row's gradient over 4,096 rows took 1.51 ms on the GB10 and 2.54 on the M5 Pro, against 1.25 and 1.93 one thread per position. `unview_f32` ran one thread per position, which added its elements one after another, so the gradient of a small parameter broadcast over activations ran on a handful of threads: in the autoresearch port's training step, two `[8]` per-layer scalars broadcast over `[16384, 512]` took 23.9 s of a 25.5 s step on the GB10 and 17.7 of 21.1 s on the M5 Pro. The result now has the bits of a GPU `Sum` of the same elements, deterministic and within 1e-5 of the host, as `Sum` already is; positions of 16 elements or fewer keep the host's bits, and the host's kernels are unchanged, so training on `CPU` and `BLAS` keeps its losses. A separate tree reduction would have added a second order to reason about, and an explicit `Sum` in autograd would have changed the host's gradients too, since the host's `Sum` uses several accumulators. A gradient with few outputs, such as a scalar's, still runs on one threadgroup, whose first thread folds every chunk result in turn: 21.7 ms on the GB10 and 49.9 on the M5 Pro for a scalar broadcast over 4096 × 4096, against seconds before. Going further means a different fold order, a tree of chunk results, which would change `Sum`'s bits too: a decision for when a profile asks for it.

<a id="decision-eh"></a>
## EH: long sums in spans on the GPUs

A GPU `Sum` of more than 4,096 elements folds in spans of 256 chunks at fixed offsets, a threadgroup each, and a second pass folds the span results in order; `Unview` and the fused row ops' sums fold in the same order (decided; #196). After Decision EG the gradient of a sliced `[8]` scalar broadcast over `[16384, 512]` was still the largest op in the autoresearch port's training step: 68 ms a call on the GB10 and 84 on the M5 Pro, 42% and 35% of a step, about 0.5 GB/s against `Sum`'s 120 along rows. Two causes: a block spanned all eight outputs, leaving 32 threads to the one the slice reads, and, the deeper one, a single thread folded all 524,288 chunk results in turn, as Decision X's order requires. Only a new order could remove the second. Spans keep that order's virtues, fixed boundaries and determinism, so padding still keeps the bits and runs of 4,096 or fewer keep theirs; `Sum`, `Unview` and the row ops still agree bit for bit. GPU sums over more than 4,096 elements change in their last bits, such as a loss averaged over 16,384 rows, and so do softmax rows that long; the host's sums are unchanged. Changing `Unview` alone would have broken its equality with `Sum` and left a whole-tensor `Sum` as slow; mending only the block's layout would have cut a call about threefold, to some 20 ms.

<a id="decision-ei"></a>
## EI: a device memory high-water mark

Every device counts its live buffers' bytes and keeps their peak: `Device#live_bytes`, `#peak_live_bytes` and `#reset_peak`, as PyTorch's `memory_allocated`, `max_memory_allocated` and `reset_peak_memory_stats` (decided; #195). autoresearch's summary reports `peak_vram_mb` after every run, and its agent weighs it in keeping a change; tensomite had only CUDA's `device_bytes`, a current value that counts the pool. The count lives in `Buffer`, which every device's buffers share, so CPU, BLAS, Metal and CUDA count alike, peaks inside one `realize` included. Memory held in a pool is left out, as PyTorch leaves its caching allocator's out, and so is a buffer over a file mapping: a model loaded on a host device maps its weights rather than allocating them, and counting the page cache would make the same model's peak depend on whether it was loaded or built.

<a id="decision-ej"></a>
## EJ: fused attention for training, with the composite's bits first

Causal attention for training gets band ops that keep the composite's bits, an opt-in through `AttentionForm::Band` with the composite the default; a faster FlashAttention-2 path, which cannot keep them, comes later as an opt-in checked against them (decided; #163). The composite keeps the softmax's output, `[batch, heads, T, T]`, for the backward pass in every layer: at 2,048 positions it accounts for 1.07 GB of a 2.7 GB peak in `bench/attention.cr`'s small model, on the GB10 and the M5 Pro alike, and the score gradients for most of the rest. The composite's kernels add in fixed chunks, and FlashAttention's online softmax rescales its running sum as the maximum rises, which no fixed order reproduces; keeping the bits means finding each row's maximum first, so the forward pass sweeps the keys three times and the backward pass recomputes the weights in each of four ops, about 1.5 times FlashAttention-2's arithmetic. In return fixtures, digests and specs stay exact, any difference from the composite is a bug, and the faster path will have an exact reference to be measured against, which matters on smaller GPUs where every millisecond of a step counts. Attention as one op with saved statistics would have needed nodes with two outputs, which tensomite has not had. A window counts as FlashAttention's `window_size=(W, 0)` does: a query at position `p` sees keys `p - W` through `p`, `W + 1` of them, so that a port passes the number its source passes (Q-DZ). Measured on the GPUs, the band was slower than the composite, a step taking 33% longer on the GB10 and 3.2 times as long on the M5 Pro, so it is an opt-in for when memory binds (Q-ER). Two turns of tuning, spreading the row gradients' products over every thread and computing the keys' and values' gradients in one sweep, brought its attention to 1.5 and 3.5 times the composite's; the rest is the number of sweeps, not their speed, so tuning stopped there, and the speed is left to FlashAttention-2 (Decision EK).

<a id="decision-ek"></a>
## EK: FlashAttention-2 chosen per call, set per model

FlashAttention-2 is a third `AttentionForm`, `Flash`, that `Tensor.attention(causal: true, form: :flash)` takes per call and a model takes from its `Builder` or its `attention_form`; exact attention stays the default and no device has a mode for it (decided; #163, Q-EK). A device-wide setting could not mix forms in one process, as tensors on different device instances do not combine: training fast and evaluating exactly on the same weights, or a spec comparing the two forms, would each need a second device and a second copy of the model. Hugging Face chooses per model and llama.cpp per context, and PyTorch per call with a scoped override; none ties the choice to the device. `Atomic` matmul is a device mode because it changes how a product adds; flash changes what attention returns, so it belongs with the model. The choice costs nothing at run time: it is a branch while the graph is built. Flash is one sweep forward, with an online softmax that writes each row's maximum and sum beside the output, and the band's two gradient ops backward, fed those stats and `Σ g · o`: three sweeps of the keys against the band's six. It matches the composite within rounding, about 3e-7 of each tensor's largest value on the CPU, and gives the same bits run after run. CUDA and Metal run it for heads up to 128 wide in every matmul mode; the other host devices run its host kernel, but `BLAS` falls back to the composite, as that kernel takes some 40 times BLAS's matmuls (Q-FD to Q-FH).

<a id="decision-el"></a>
## EL: task guides at the root, for people and any agent

The skills move from `.claude/skills/` to `skills/`, as documentation as much as configuration, and grow to four: `use-tensomite`, `train-a-model`, `run-a-model` and `finetune-a-model` (decided; Q-FL, Q-FM). Each is a task-shaped guide a person can read and, in the Agent Skills format, a skill any agent that reads that format can load; nothing in them is specific to one agent. `.claude/skills` is a link to `skills/`, so this repository's own Claude sessions still load them, and `skills/README.md` says how a dependent project installs them from `lib/tensomite/skills/`. CI type-checks each guide's `example.cr`, which catches an API change but not stale advice, as `train-a-model` showed by missing `:flash` until this change. This supersedes where Decision DM put them.

<a id="decision-em"></a>
## EM: 16-bit compute, models and training

`BF16` and `F16` are dtypes that tensors compute in, set per model, with all arithmetic in `F32` and one rounding per result (decided; G-08, #164).

- **Set on the model.** `Module#to(dtype)` or `load(dtype:)` converts a whole model, rather than an autocast scope that picks a dtype per op. `F32` stays the default, a file's 16-bit tensors are read in their own dtype, and a model with quantised weights stays in `F32`.
- **Logits in `F32`.** The head keeps its product's `F32` sums, so sampling and the loss lose nothing to rounding.
- **Native kernels on the GPUs.** Matrix products, data movement, elementwise ops, softmax, the norms, rotary embeddings and fused attention read and write 16 bits, with the host's rounding; other ops widen to `F32` on the GPU. Widening around every op took 1,478 launches a decoded token on the GB10 against 424 in `F32`, and was slower than `F32`.
- **Weights as transposed views on the GPUs.** A loaded `Linear` weight keeps the file's layout there, which split products read faster; host devices copy it contiguous, since `BLAS` decodes about 7% slower from views. SmolLM2-135M in `BF16` went from 7.04 to 4.41 ms a token on the M5 Pro and from 4.00 to 3.77 on the GB10.
- **`F32` master copies in the optimizer.** An update smaller than a 16-bit weight's spacing would otherwise round away. Weights and optimizer state therefore take as much memory as in `F32`; the activations are what shrink.
- **Dynamic loss scaling for `F16`.** Without it GPT-2's small gradients round to 0 and training diverges. The scale starts at 32768, halves on a step whose gradients are not finite, which is undone, and doubles after 2,000 finite steps in a row.

After 20 steps of GPT-2 small the validation loss is 3.604 in `BF16` and `F16` against 3.596 in `F32`. A tiny GPT-2's training loss stays within 0.01 of `F32`'s at each of 40 steps, which `spec/half_models_spec.cr` checks on the CPU, `BLAS` and any GPU; the largest gap over six seeds was 0.004. That holds for a stable run: at three times the learning rate the runs drift apart, by up to 1.1. `F32` training keeps the bits it had in 0.10.0 on the host devices and the CUDA stub.

`bench/train_gpt2.cr`'s peak at batch 8, context 256 is 4.17 GB in `BF16` and `F16` on the GB10, against 4.65 in `F32`. On the M5 Pro it was 4.17 GB in `BF16` against 4.75, before the fused cross-entropy. The peak counts dead tensors not yet collected, and on the GB10 the figure for one dtype has moved by up to 0.4 GB from one version to the next, so the saving is known only roughly.

Training is no faster in 16 bits, because the kernels multiply in `F32`. Tensor cores and the M5's matrix units might be, but would not keep the host's bits for floats; whether to use them so is open. Quantised products use the M5's, on whole numbers (Decision EY).

<a id="decision-en"></a>
## EN: the next models, dense ones first

M15 adds four dense models, from the closest to `Llama` to the furthest: Ministral 3 3B, Qwen3-4B, Gemma 4 12B and Muse Glimmer 1.5 30B (decided). Mixture-of-experts models are a separate decision (open, Q-HA). The facts below come from the models' published configs, GGUF headers and `transformers` code in December 2026; none has been run here.

Model                  |Closest file we could read                        |What `Llama` lacks for it                                                                     
-----------------------|--------------------------------------------------|----------------------------------------------------------------------------------------------
Ministral 3 3B Instruct|`Q8_0` GGUF, 3.7 GB, all in formats we read       |YaRN, a query scale past 16,384 positions                                                     
Qwen3-4B               |`Q8_0` GGUF, 4.3 GB, all in formats we read       |Query and key norms                                                                           
Gemma 4 12B            |`Q4_0` GGUF, 7.0 GB, with its embeddings in `Q6_K`|Two kinds of attention layer, more norms, GELU gating, soft-capped logits                     
Muse Glimmer 1.5 30B   |`Q4_K` GGUF, 15.7 GB                              |Gated attention, scaled query and key norms, windowed layers, layers without rotary embeddings

- **Why this order.** Each model adds a few parts and reuses the ones before it, so a wrong answer has few suspects. Ministral needs no new kind of layer; Gemma's windows serve Muse Glimmer.
- **Tokenisers.** `BPE.from_gguf` accepts the pre-tokenisers `gpt2`, `default` and `smollm`. These files name `tekken`, `qwen2` and `inkling2`, and Gemma's is a tokeniser model of its own. `BPE.from_json` reads the patterns of Ministral's and Muse Glimmer's `tokenizer.json` as they are.
- **Not Gemma 4 E2B.** Its per-layer embedding table holds 2,348,810,240 elements, past the limit of 2³¹ − 1 (Decision EF). It is the first published model known to need #157, which stays deferred while no target does.

**Mixture-of-experts models (open).** All three known candidates need a top-k choice per token, products with only the chosen experts' weights, and a loader for experts stored as one tensor.

Model             |Weights                                     |Beyond experts                                                                                       |Licence                                                
------------------|--------------------------------------------|-----------------------------------------------------------------------------------------------------|-------------------------------------------------------
Inkling 2 Mini    |`Q8_0` GGUF, 27.8 GB, all in formats we read|Looped layers, learned relative positions, short convolutions, attention over earlier blocks' outputs|Apache 2.0                                             
Qwen4 35B-A3B     |Safetensors, 114 GB                         |Linear attention in 30 of 40 layers, n-gram embeddings                                               |Apache 2.0                                             
Mistral 5 Nano 95B|Safetensors in 4-bit and 8-bit floats, 63 GB|Linear recurrent layers in 32 of 72, sparse attention                                                |Modified MIT; selling access needs a commercial licence

Inkling 2 Mini would come first: it is the smallest file, in a format we read, and its layers all use attention. Its loop costs little to support: layers 6 to 17 run three times with the same weights, so 24 layers of weights make 48 applications. Each pass restarts from the state before the loop, and takes gated messages from the pass before. Each pass also keeps its own keys and values, so the cache has 48 layers.

The questions it raised:

- **Q-GY: where does the serving engine live?** In this shard, which stays whole (decided). It has three entry points: `tensomite/core` for tensors, gradients and devices, `tensomite` for the modules, optimisers and models on top, and `tensomite/serve`, which adds `Serve::Engine`; HTTP stays in `apps/server`. The fused AI ops are part of the op set that every device implements, so a second shard would need pluggable ops. `tensomite/blas`, `metal` and `cuda` require only the core, so a program that uses models must require `tensomite` itself. `scripts/spec_core.sh` runs the core's specs with nothing else loaded, in CI too.
- **Q-GZ: how do chat templates run?** As one small Crystal template per model family, checked against fixtures that Python's Jinja2 renders from the published template (decided). A model whose published template is not one of those is refused for chat, rather than sent a wrong prompt. Ministral 3 publishes two templates, and the engine follows the newer: it renders every chat the older allows alike, joins consecutive messages from the user or the assistant, and fills in the default system message's dates, as the model card's own code does. Crinja, a Crystal implementation of Jinja2, was tried at commit `652849e7`: it rendered SmolLM2's ChatML template as Jinja2 does, and none of Ministral 3's, Qwen3's, Gemma 4's, Muse Glimmer's or Inkling 2 Mini's. It lacks inline `if`, `not in`, slices, `namespace` and methods such as `startswith` and `get`, and it links libxml2, a third native seam.
- **Q-HA: do mixture-of-experts models follow part 4?** Decided when part 4 is done, not before.

## EO: tiles for quantised prefill

Quantised products of many rows get a tiled kernel on both GPUs (decided). They ran one thread per output, each reading a whole row of weights from memory a byte at a time, so a prompt gained little from running its tokens together. Prefill of 4,096 tokens, 512 at a time, in tokens/s:

Model                   |GB10, before|GB10, tiled|M5 Pro, before|M5 Pro, tiled
------------------------|------------|-----------|--------------|-------------
SmolLM2-135M, `F16` file|6,340       |as before  |3,274         |as before    
SmolLM2-135M, `Q8_0`    |1,703       |7,692      |2,130         |not timed    
Ministral 3 3B, `Q8_0`  |41          |1,281      |85            |320          

The `F16` file runs in `F32` through the tiled matmul of Decision AD. The quantised kernel shares operands the same way. Its integer products are exact in any order, and it adds the blocks' contributions in block order, so it gives the host's bits, and prefill still equals decode.

- **When tiles are used.** A tile takes about as long for one row as for its 64, so short products can lose. On the GB10 small products leave the GPU idle either way, and tiles won or came within about 10% from 4 rows and 24,576 outputs. On the M5 Pro they lost at 16 rows and won or tied at 32, for all five shapes of Ministral's layers; `Auto` uses them there from 24 rows, between the two, and 32,768 outputs.
- **CUDA no longer gives a thread to each output.** Lanes were faster in every product measured, by 1.4 to 16 times. Ministral's head, one row of 131,072 outputs, takes 1.7 ms on lanes against 4.1.
- **Metal gives fewer than 16 rows lanes, whatever the outputs.** The head takes 1.6 ms so, against 2.5 with a thread per output. From 16 rows, threads are as fast or faster.

<a id="decision-ep"></a>
## EP: which of Ministral 3's two chat templates to follow

The newer, in its repository, rather than the one in its GGUF file (decided). It allows every chat the older does and renders it alike, fills in the dates of the default system message, and joins consecutive messages from one side. See Q-GZ.

<a id="decision-eq"></a>
## EQ: a model's thoughts stay in its text

Qwen3 writes its thoughts between `<think>` and `</think>` before it answers. `Serve::Engine` leaves them in the completion's text, and leaves them out of earlier turns when it renders a chat, as the model's template does (decided). An app that wants to hide or fold them splits the text at `</think>`; one that sends replies back whole needs to do nothing. Some servers move them to a field of their own, `reasoning_content`, which OpenAI's API does not have; that can be added without changing the engine's text.

ChatML with `<think>` in any other template is refused, since each model that thinks opens its thoughts differently: Qwen3.5's template opens them for the model, and SmolLM3's switches them in the system message.

<a id="decision-er"></a>
## ER: which Gemma 4 file to read

ggml-org's `Q4_0` GGUF of Gemma 4 12B, 7.2 GB, rather than Google's of 7.0 GB (decided). Both appear to hold the weights Google trained for 4 bits: six tensors sampled from each, on 26 December 2026, had the same bytes. ggml-org's stores the embeddings in `Q8_0`, which tensomite reads, where Google's stores them in `Q6_K`, which it would need for that one tensor. So M15 does not add `Q6_K`, and Google's file is refused.

The two files list 239 merges that the published `tokenizer.json` lacks, such as `waved` with `eltatdouble`. Tensomite follows whichever file it loads.

<a id="decision-es"></a>
## ES: a class of its own for Gemma

`Gemma`, beside `Llama`, rather than more options in `Llama` (decided). Its layers come in two kinds, with their own head widths, key and value heads and rotary settings; each has four norms and a learned scale; and its logits are capped. What the two models share, attention, norms and generation, stays shared, and so will windows, which Muse Glimmer has too.

<a id="decision-et"></a>
## ET: a window's cache forgets by default

40 of Gemma's 48 layers see only the last 1,024 positions. Their caches keep little more than that, unless the caller asks for every position (decided). By the shapes, an `F32` cache of 32,768 positions takes 22.5 GB whole and 2.1 GB with buffers of 1,600 positions for the windowed layers.

What is lost is rewinding: a full cache can drop its last positions and go on, and a window's cannot go back past what it has overwritten. A server that keeps a chat's cache between turns rewinds at each one, since a new turn leaves out the last one's thoughts (Decision EQ). `Serve::Engine` starts an empty cache for each request, so it loses nothing.

<a id="decision-eu"></a>
## EU: thinking follows each model's own default

A request that does not say whether to think gets what the model's own template does when it is not told: Qwen3 thinks, Gemma 4 does not (decided). `--think`, `--no-think` and `enable_thinking` override it. Thinking by default everywhere would be one rule, but would have Gemma behave unlike its documentation.

<a id="decision-ev"></a>
## EV: read a mapped file's pages before copying them to a GPU

Weights files are mapped into memory, and the system gives the process each page when it is first read. `cuMemcpyHtoD` was the first to read them. On the GB10, copying Gemma 4 12B's 7.2 GB took 26.6 s from a new mapping, and 0.14 s to read a byte of each page and 0.13 s to copy them after that, with the file already in the system's cache both times. So `MappedFile#touch` reads the pages just before each copy to a CUDA device (decided). Metal copies them on the CPU, and took 0.7 s at most.

Reading the whole file into a buffer of our own would do as well, and hold the weights twice.

<a id="decision-ew"></a>
## EW: a window's cache slides, at multiples of 64 positions

When a windowed layer's buffers are full, the positions still seen move to the front (decided). A ring, which writes the newest position over the oldest, would never move any, but attention would then add positions in the order they lie in the buffer, not the sequence's, and the sums would round differently from a cache that holds everything. With a slack of 512, a slide comes once in some 500 decoded tokens, or once a piece of a long prompt.

Sliding alone kept the bits on the CPU but not on the CUDA stand-in, whose kernels add a row in chunks of 64 at fixed offsets: moving a position to another chunk regroups the sum. So the positions attended to start at a multiple of 64 in the sequence, for up to 63 masked ones more. The same prompt cut in other ways then gives the same bits, as it does without a window.

After a prompt of 4,096 tokens, Gemma 4 12B decodes 24.5 tokens/s with windows and 19.6 with whole caches on the M5 Pro, and 24.8 against 20.2 on the GB10, since the windowed layers attend to fewer positions.

Caches of many rows hold every position for now. Each row would slide at its own time, and no application here batches a model with windows.

<a id="decision-ex"></a>
## EX: a full buffer pool drops the sizes no longer asked for

The pool declined memory once full, and never dropped any. Reading a prompt of 4,096 tokens with Gemma 4 12B on the M5 Pro filled it with buffers of a prompt's sizes. Decoding asks for none of those, so 851 of the 1,020 buffers of each token were allocated anew and then freed, at 3.3 ms of a token's 42. The GB10's pool, a quarter of a larger memory, did not fill.

A full pool now drops every size not requested in the last 16,384 requests (decided), some 16 decoded tokens. Dropping whatever was requested longest ago would fail a training step that needs more than the pool holds: it would always drop what the step needs next. A step makes fewer requests than that, 1,066 on GPT-2 small, so its sizes never count as stale.

Over 128 tokens after the same prompt, the M5 Pro then allocated 61 buffers a token anew, in 0.8 ms, and a token took 40.4 ms.

<a id="decision-ey"></a>
## EY: quantised prompts on the M5's matrix units, in whole numbers

Quantised products took 94% of Gemma 4 12B's prompt time on the M5 Pro. The M5's GPU has matrix units, which Metal 4 reaches through `matmul2d`, but Metal does not say in what order they add, so float products could round differently from the host's.

Whole numbers do not round. Each block of a quantised product is a sum of 32 products of bytes, exact in 32 bits in any order. So the units multiply one block at a time, and the kernel scales each block's sum and adds it to the output in block order, as every other kernel does (decided).

A probe on the M5 Pro multiplied 512 rows by two of Gemma's weights, checking one column in 61 against the host:

Variant                                     |[15360, 3840]|[3840, 15360]|Wrong      
--------------------------------------------|-------------|-------------|-----------
The tiled kernel                            |21.86 ms     |22.31 ms     |not checked
Bytes, whole product                        |2.55 ms      |2.81 ms      |0          
Bytes, sums without scales                  |1.84 ms      |2.31 ms      |0          
Halves holding whole numbers, without scales|4.20 ms      |4.16 ms      |0          
Bytes, whole product, layout assumed        |18.88 ms     |19.39 ms     |0          

- **Bytes beat halves** by about two to one.
- **Ask for the places, and unroll.** Each thread holds 32 of the sums, and asks `matmul2d` which outputs they are. The loops over them must be unrolled in full. The first version of the library's kernel left that to the compiler and took 11.42 ms for the first weight, against the probe's 2.78 in the same run. With the loops unrolled by a pragma it took 2.70, and no other difference between the two mattered except one that also made the loop's body smaller. The same may explain the slow variant that assumed MLX's layout, whose loops were nested.

Gemma 4 12B then read a prompt of 1,024 tokens at 626 tokens/s on the M5 Pro, against 114 on the tiled kernel and 640 on the GB10. Quantised products are 66% of the time that is left, and attention's products 18%.

On GPUs of the M5's family on, the units take over from 4 rows and 12,288 outputs, where tiles need 24 and 32,768. `bench/block_matmul.cr` found them faster than threads and lanes for every product it timed above both limits, and slower for those below: at 1 row, and at 4 and 8 rows of 1,024 outputs. Older GPUs run `matmul2d` too, but without the units, and [llama.cpp](https://github.com/ggml-org/llama.cpp) finds it no faster there.

<a id="decision-ez"></a>
## EZ: attention fuses only over short caches

`Tensor.attention` fuses decoding's attention up to 256 cached positions, not 4,096, and its kernel runs 512 threads a block, not 128 (decided). Decision CZ measured the kernel only after short prompts. Timed on the GPU alone at longer ones, it lost to the three ops it replaces, µs per layer:

Layer                          |Positions|GB10: three ops|128 threads|512 threads|M5 Pro: three ops|128 threads|512 threads
-------------------------------|---------|---------------|-----------|-----------|-----------------|-----------|-----------
SmolLM2 1.7B, 32 heads of 64   |256      |41             |32         |29         |45               |50         |33         
SmolLM2 1.7B, 32 heads of 64   |1,024    |90             |160        |117        |96               |183        |93         
SmolLM2 1.7B, 32 heads of 64   |4,096    |328            |485        |450        |336              |714        |339        
Qwen3 4B, 8 key heads of 128   |256      |23             |29         |24         |42               |83         |32         
Qwen3 4B, 8 key heads of 128   |1,024    |71             |210        |157        |90               |327        |102        
Qwen3 4B, 8 key heads of 128   |4,096    |189            |779        |602        |303              |1,289      |409        
Gemma 4 12B, 8 key heads of 256|1,040    |96             |386        |349        |106              |673        |205        

One block answers each query, so a layer has as many blocks as query heads, 32 at most here, and that many blocks do not keep a GPU busy: on the M5 Pro doubling the threads nearly halved the time. The three ops spread the same reading over far more threads. What fusing saves, two launches and the scores' trip through memory, is worth it only while the cache is short. `bench/fused_attention.cr` then timed the lengths between, µs per layer for three ops and fused on 512 threads:

Layer       |Positions|GB10  |M5 Pro
------------|---------|------|------
Qwen3 4B    |256      |23, 23|41, 31
Qwen3 4B    |384      |34, 53|48, 50
Qwen3 4B    |512      |39, 81|54, 55
SmolLM2 1.7B|256      |44, 31|45, 33
SmolLM2 1.7B|384      |46, 49|52, 45
SmolLM2 1.7B|512      |57, 71|57, 55
SmolLM2 135M|256      |29, 15|32, 23
SmolLM2 135M|384      |22, 25|34, 25
SmolLM2 135M|512      |25, 38|34, 24

At 256 fusing is no slower for any layer on either GPU; by 384 the GB10 loses on all three. The M5 Pro could go on to 512, for at most 10 µs a layer, too little for a limit of its own.

Heads wider than 128 stay unfused. A kernel for them, which also answered 2 or 4 queries a block so as to read shared keys once, had the composite's bits and lost at every length on both GPUs ([#244](https://github.com/nogginly/tensomite.cr/pull/244)).

Ragged attention keeps its 128 threads and 4,096 positions: a batch's rows give it many more blocks, and it has not been timed at long contexts.

With it, Qwen3 4B at `Q8_0` decodes after a prompt of 1,024 tokens in 21.1 ms a token on the M5 Pro, from 29.7, and in 22.9 on the GB10, from 27.0. Its attention takes 3.6 ms, from 12.5, and 2.4, from 6.7.

<a id="decision-fa"></a>
## FA: `Q4_K` is read as `Q4_1`

[Decision FD](#decision-fd) replaces this.

A GGUF's `Q4_K` tensors become `Q4_1` as they load, rather than a block format with kernels of its own (decided). Muse Glimmer 1.5 30B's published file, 15.7 GB, holds every matrix in `Q4_K`. That format groups 256 values, with a 6-bit scale and minimum for each 32 of them. `Q4_1` keeps the same 4-bit values with an `F16` scale and minimum for each 32, and runs on every device already, on the M5's matrix units too.

- **What it loses.** Only the scales and minimums are rounded, to `F16`; no value gets new bits, as requantising would give it. In 2.8 million of the file's super-blocks, sampled across it, each has one scale, which `F16` holds exactly, and one minimum. In five of its tensors, 256 rows of each compared with the `gguf` package's values, no weight moved by more than 0.006 of a step between two 4-bit values.
- **What it costs.** 5 bits a value instead of 4.5, so 11% more memory to hold and to read for each token. Kernels for `Q4_K` could win that back; whether they are worth it waits for the model's profile on both GPUs.
- **Who else does it.** [llama.cpp](https://github.com/ggml-org/llama.cpp)'s OpenVINO backend loads `Q4_K` as 4-bit values with an `F16` scale and minimum for each 32. Its CPU, CUDA and Metal backends run it as it is.
- **What it opens.** Any tensor in `Q4_K` loads. The common `Q4_K_M` files also hold `Q6_K`, which tensomite does not read.

<a id="decision-fb"></a>
## FB: Muse Glimmer beside Gemma, from GGUF only

`MuseGlimmer` is a class of its own (decided). What it shares with `Gemma`, layers that see a window beside layers that see everything, moved to a module of both, `Windowed`: the masks, the caches, and the passes over one sequence and over many. What is its own is small: attention's gate, norms of queries and keys without weights, no rotary embeddings in the global layers, normalised embeddings, and scaled logits.

- **GGUF only.** Hugging Face's directory holds the same model in `BF16`, 61 GB, and chatting needs only the 15.7 GB file.
- **The queries' scale joins the scores'.** The model multiplies normalised queries by 3.87 and the scores by 1/√128. Rotation does not care about the first, so one factor does both, with no op of its own.
- **Its file reorders query and key rows,** as Llama's do, for llama.cpp's rotary embeddings. The first version of the loader missed that, and the tiny reference model did not show it, because its file had been written without the reordering. Running the published file's first four layers here and in `transformers` did: logits that should differ by about 1% differed by 34%.

With that fixed, all 52 layers of the published weights, run one at a time on the CPU, choose the same 24 tokens as `transformers`, by margins within about 0.1 of its own.

<a id="decision-fc"></a>
## FC: Muse Glimmer's thoughts are shown as Qwen3's

Muse Glimmer writes several messages in one answer, each addressed: thoughts `to=self`, then the answer `to=user`. Qwen3 and Gemma mark their thoughts with tokens inside one message, which the engine passes on as text. Passed on so, Muse Glimmer's answer to "What is the capital of France?" would read ` to=user<|message|>Paris.`

- **The template reads as well as writes** (decided). `ChatTemplate#reader` turns the tokens of an answer into the text to show, and is nil for families whose tokens' text is that already. Muse Glimmer's leaves out the headers and puts thoughts between `<think>` and `</think>`, which many clients know from other models. Stop strings match the text shown.
- **Replies go back whole,** as for the other families, and are taken apart into the messages the model wrote.
- **Earlier thoughts stay.** Qwen3's and Gemma's templates drop them; Muse Glimmer's keeps any it is given.
- **Off means least.** The model has levels of thinking, not a switch. `thinking: false` asks for the lowest, at which the real model still opened with thoughts when asked for the capital of France, and nil or true for its default, the highest. The levels between, `medium` and `high`, are reached by a system message that says `Reasoning strength: 32.` or `256.`, which the published template lets decide.

<a id="decision-fd"></a>
## FD: `Q4_K` gets kernels of its own

Muse Glimmer's speed decides what Decision FA left open: `Q4_K` becomes a block format, read as it is stored (decided). Milliseconds a decoded token, by `bench/decode_steps.cr` and `llama-bench`:

After       |M5 Pro|M5 Pro, llama.cpp|GB10
------------|------|-----------------|----
64 tokens   |67.3  |54.6             |73.7
4,096 tokens|72.3  |56.3             |75.6

llama.cpp runs `Q4_K` natively. On the M5 Pro, tensomite's matrix products take 60.6 of the 67 ms and read weights at 273 GB/s, 89% of what the memory gives, so the kernels leave little to gain: the format does. As `Q4_1` a token reads 16.6 GB, as `Q4_K` 14.9, which at the same rate saves 6 ms, and 1.7 GB of memory. The rest of llama.cpp's lead lies elsewhere.

Each device reads it natively:

1. **The host** is the oracle. A `Q4_K` block is computed as eight of `Q4_1`'s, over the same quantised activations, one scale to 32 values, so that GPUs keep the pass that makes them (Decision FG has since made it 128). ggml's CPU code shares one scale among 256 there, which is coarser. A product of 6,656 rows of 19,968 values takes 23.1 ms on one thread of a Xeon against `Q4_1`'s 29.3, and about 8 against 9 on four.
2. **Metal,** on every path: threads, lanes, tiles and the matrix units. The format stores two groups to 32 bytes, one in the low half of each byte and one in the high, so tiles and matrix units stage such pairs, and llama.cpp's kernels read them together too. The lanes kernel is `Q4_K`'s own, so that the other formats' keeps its code, and how it splits a pair decides its speed. These are milliseconds a token for all of Muse Glimmer's products on the M5 Pro, timed kernel by kernel:

   Kernel                                                  |ms
   --------------------------------------------------------|----
   A pair a lane, byte by byte                             |62.0
   Half a pair a lane, byte by byte                        |59.6
   Half a pair, by 32-bit words                            |56.0
   Half a pair, by 16-bit words masked in place (kept)     |53.0
   The same, its groups added in no fixed order            |50.8
   `Q4_1`                                                  |60.2–62.4
   Only reading the weights                                |50.4

   With whole pairs, a row of 6,656 values fills 81% of the lanes; with halves, 93%. Masking is llama.cpp's way. Adding in order costs 2.2 ms and gives the host's bits, so it stays. A whole token takes 60.7 ms after 64 tokens, against 66.2 as `Q4_1`, and 66.4 after 4,096, against 71.6.
3. **CUDA,** on threads, lanes and tiles. As on Metal, the lanes kernel is `Q4_K`'s own, and a lane takes half a pair and swaps sums with its neighbour; it multiplies four byte pairs an instruction. Milliseconds a token for all of Muse Glimmer's products on the GB10:

   Kernel                                                     |ms
   -----------------------------------------------------------|----
   Half a pair a lane (kept)                                  |65.6
   The same, its groups added in no fixed order               |65.6
   A group a lane, neighbours reading the same 32 bytes       |70.4
   A pair a lane                                              |75.7
   `Q4_1`                                                     |67.2

   Order costs nothing here. A whole token takes 69.3 ms after 64 tokens, against 73.2 as `Q4_1`, and 72.3 after 4,096, against 76.1.

   Loading more at a time does not help. In a second run, where the kernel kept took 60.9 ms and `Q4_1` 65.6, loading each lane's 16 bytes at once took 60.8, and two warps a block 60.7. Loading a block's scales whole too took 74.7, and with two half-pairs loaded ahead 68.6. Runs differ by up to 7%, so only figures of one run compare.

Reading 512 tokens takes 1.81 s against llama.cpp's 1.29. There arithmetic is the limit, not memory, so the format will not close that gap.

On the M5 Pro the first token after a prompt of 4,096 takes 0.7 to 0.9 s, and took 4.4 the first time, where the GB10's takes under 0.1. Emptying the buffer pool first does not help. The cause is not known yet.

<a id="decision-fe"></a>
## FE: attention fuses 16 queries a head

`Tensor.attention` fuses up to 16 query rows a head, not 8 (decided). Muse Glimmer has 32 query heads on 2 key heads, so decoding one token has 16 rows for each and never fused. `bench/fused_attention.cr`, µs per layer for three ops and fused:

Positions|GB10   |M5 Pro  
---------|-------|--------
64       |35, 13 |48, 26  
256      |34, 23 |50, 27  
384      |34, 46 |54, 39  
4,096    |85, 528|165, 340

The limit of 256 positions stands (Decision EZ): at 384 the GB10 loses. Below it, fusing saves 1.1 ms a token over the 52 layers: on the M5 Pro, after a prompt of 64, a token takes 66.2 ms, from 67.3.

<a id="decision-ff"></a>
## FF: quantised prompts on CUDA's tensor cores

Products of many rows by block-format weights run on the GPU's tensor cores from compute capability 8.0 (decided), as they do on the M5's matrix units (Decision EY). On the GB10, Muse Glimmer reads a prompt of 512 at 295.8 tokens/s and llama.cpp at 1,254, though a decoded token takes 69.3 and 65.7 ms. Of the prompt's 1,731 ms, the products take 1,583:

Product                    |ms   |Runs
---------------------------|-----|----
`[512,6656]·[39936,6656]ᵀ` |822.7|52  
`[512,19968]·[6656,19968]ᵀ`|470.1|52  
`[512,6656]·[8704,6656]ᵀ`  |195.0|52  
`[512,4096]·[6656,4096]ᵀ`  |91.7 |52  

The `mma` instruction for signed bytes multiplies 16 rows by 8 columns of 32 values: one group, which has one scale on each side. Its sums are whole numbers, so the kernel can scale and add them in order and keep the host's bits.

A probe timed ways to feed it, on the first two products in `Q4_K`. All gave the bits of the library's kernel. Milliseconds, the median of 7 on the GB10:

Outputs a block of threads                        |First|Second
--------------------------------------------------|-----|------
`__dp4a`, 64 x 64                                 |15.17|8.07  
64 x 64                                           |6.39 |3.85  
128 x 64                                          |6.20 |3.91  
64 x 64, weights packed                           |5.54 |2.83  
The same, 8 groups at a time, not 4               |5.95 |3.28  
128 x 64, packed                                  |5.55 |2.85  
128 x 64, packed, 32 rows a warp (kept)           |4.74 |2.58  
The same, reading the next groups ahead           |4.89 |2.64  
128 x 128, packed, 32 rows a warp, reading ahead  |5.61 |3.88  
128 x 64 reading ahead, one tile's weights for all|4.77 |2.46  
128 x 64 reading ahead, sums not scaled           |2.25 |1.15  

- **Packed** weights stay two values to a byte in shared memory, and are taken apart as they are multiplied. That halves their room there and the reads of them.
- **32 rows a warp** use each weight and scale a warp reads twice.
- **Neighbouring blocks share columns,** and so weights. In an earlier run, sharing rows took 8.76 ms for the first product, not 6.12.
- **Memory is not the limit:** the last row but one reads the same few weights throughout, from the cache, and gains little. **Scaling is:** six operations an output for each group, against the two that convert and add, take over half the time. Fewer would change the bits, on every device.

In the library, a prompt of 512 takes 823 ms, not 1,731: 621.8 tokens/s, half of llama.cpp's. The products take 573 ms of it, with the pass that quantises their activations.

That pass had one thread for each 32 values, reading and writing them one by one. Eight threads that share them, each taking 16 bytes, give the same bits (kept). GPU ms on the GB10, for 512 rows:

Values a row                     |6,656|19,968|4,096
---------------------------------|-----|------|-----
A thread to 32 values            |0.245|0.655 |0.156
The same, 16 bytes a read        |0.161|0.505 |0.103
The same, 16 bytes a write too   |0.023|0.329 |0.015
Eight threads to 32 values (kept)|0.015|0.217 |0.011

Over Muse Glimmer's 52 layers, two of whose four products have rows of 6,656, that is 13 ms a prompt, not 68.

Few rows are another matter. `bench/block_matmul.cr`, µs a product with `__dp4a`'s 64 x 64 tiles and on the tensor cores, by rows:

Product                         |32          |64          |128         |512          
--------------------------------|------------|------------|------------|-------------
`Q4_K` `[·,6656]·[39936,6656]ᵀ` |1,880, 2,297|1,962, 1,852|3,973, 1,761|15,693, 5,277
`Q4_K` `[·,19968]·[6656,19968]ᵀ`|1,532, 1,235|1,514, 1,071|2,507, 1,132|9,057, 3,568 
`Q4_0` `[·,3072]·[4096,3072]ᵀ`  |148, 253    |154, 173    |238, 154    |810, 545     
`Q4_0` `[·,3072]·[1024,3072]ᵀ`  |106, 246    |111, 166    |117, 137    |330, 250     
`Q4_0` `[·,4096]·[3072,4096]ᵀ`  |137, 321    |144, 217    |220, 185    |897, 618     
`Q4_0` `[·,3072]·[9216,3072]ᵀ`  |203, 264    |217, 194    |402, 224    |1,611, 895   
`Q4_0` `[·,9216]·[3072,9216]ᵀ`  |322, 718    |341, 500    |484, 570    |1,801, 1,379 

The old tiles take much the same time for any rows up to 64, and need a second row of tiles after that. So `Auto` uses the tensor cores from 65 rows: at 64 the smaller products lose on them, and at 128 a Ministral 3 layer's take 1.63 ms against 1.98. Rows between are not measured. Small products gain less at 512 as well, 1.3 to 1.8 times.

The kernels are a file of their own, `cuda/matrix_units.cu`, compiled for one format on its first such product: with the others, all four would add 1.9 s to the start of every program on a Xeon, where one takes 0.3.

<a id="decision-fg"></a>
## FG: `Q4_K` sums whole numbers over half a block

Activations that `Q4_K` weights multiply share a scale among 128 values, not 32, and a product scales half a block at a time, not each group of 32 (decided). Scaling is what limits prompts on the tensor cores (Decision FF). With one activation scale to the four groups of a half, their dot products times their 6-bit codes add up as whole numbers, and floats come in once for the four:

`sx · (d · Σ s·Σq·y - dm · Σ t·Σy)`

This changes the last bits of `Q4_K` products on every device, and no other format's.

A probe timed it on the GB10 for 512 rows, in milliseconds, the median of 15:

Sums kept whole over                              |`[39936,6656]`|`[6656,19968]`
--------------------------------------------------|--------------|--------------
32 values, each scaled as in Decision FF          |5.59          |2.94          
The same, in fused multiply-adds                  |5.21          |2.91          
256 values                                        |4.52          |3.14          
256 values, in fused multiply-adds                |4.49          |3.09          
128 values (kept)                                 |4.25          |2.30          
128 values, in fused multiply-adds                |5.37          |3.63          
128 values, never scaled, so the sums mean nothing|3.36          |2.35          

- **128 values, not 256,** is faster, and both sums stay below 2²⁴, which `F32` holds exactly: 4 groups of 32 products of at most 15 · 127, times codes of at most 63, are 15.4 million.
- **Fused multiply-adds** also change the bits, for every format, and gain 7% at most.

Coarser activations cost some accuracy. `Q4_K` cannot be made here, so the cost against an unquantised model was measured on Qwen3-0.6B in two other formats, over 16 windows of 128 tokens of Tiny Shakespeare. KL divergence from the `F32` model, nats a token:

One scale to   |`Q8_0`|`Q4_1`
---------------|------|------
32 activations |0.0059|0.2825
128 activations|0.0105|0.2836
256 activations|0.0146|0.2902

On Muse Glimmer itself, over 32 windows of 512 tokens, one scale to 128 raises the cross-entropy from 2.7344 to 2.7366 nats a token, with a standard error of 0.0009. One to 256, as ggml's CPU code has, raises it to 2.7398.

On the GB10 the model then read a prompt of 512 tokens at 892 tokens/s, against 749. Decoding takes as long as before: 70.7 ms a token on both, run one after the other.

On the M5 Pro the matrix units were the limit. 512 rows, in milliseconds, the median of 9, with the kernel's threadgroup memory:

Kernel                                                    |`[39936,6656]`|`[6656,19968]`|Bytes 
----------------------------------------------------------|--------------|--------------|------
One scale to 32 values, 64 staged                         |15.35         |8.61          |11,264
One to 128, 128 staged, codes looked up as vectors        |30.16         |17.54         |23,552
The same, codes in a flat array                           |20.69         |12.70         |22,016
One to 128, 64 staged, codes in a flat array              |15.89         |8.97          |13,312
The library's, much the same (kept)                       |16.48         |9.50          |13,312
64 staged, codes multiplied into the weights, in two parts|19.20         |11.84         |17,920
128 staged, codes multiplied into the weights             |34.65         |18.96         |30,208

- **Staging 128 values** nearly doubles the time, and the threadgroup memory. So the units stage two groups at a time and carry a half's whole numbers from one stage to the next.
- **Less memory still is slower.** Codes and sums kept as bytes and shorts took 17.22 ms for the first weight in 11,776 bytes, and 32 values a stage 18.82 in 8,960. Shorter stages read each word of weights twice, and wait twice as often.
- **What is left:** the library's kernel takes 4% longer than the bench's first version of it, and 7% longer than with one scale to 32. Neither is explained.
- **For one row,** Muse Glimmer's products of a token took 53.3 ms by the lanes' old kernel. The lanes of a half block adding with `quad_sum` take 51.9 to 52.4, and with shuffles 53.5. That a quad group is four neighbouring lanes is not in Metal's specification, but the specs' products would differ if it were not so.

Muse Glimmer on the M5 Pro then read the prompt at 263 tokens/s, against 280, and decoded a token in 59.8 ms, against 60.7.

On the host the product takes as long as before. Its loop over a half's groups is unrolled by a macro: as a loop, LLVM no longer turned the dot products into multiply-adds of pairs, and it took two to three times as long.

<a id="decision-fh"></a>
## FH: the M5's matrix units read activations in place

The M5's matrix units read a prompt's quantised activations from their buffer, not from a copy in threadgroup memory (decided). Products are 87% of Muse Glimmer's prompt time on the M5 Pro.

A probe timed the kernel with its parts taken out, and other ways to do the work, for 512 rows of `Q4_K` products, in milliseconds, the median of 9:

Kernel                                                    |`[39936,6656]`|`[6656,19968]`
----------------------------------------------------------|--------------|--------------
The library's, as of Decision FG                          |16.47         |9.50          
The same, with its loops nested otherwise                 |15.87         |8.93          
No scaling                                                |9.27          |5.40          
Only the units' products                                  |5.44          |2.75          
Only the copies to threadgroup memory                     |6.27          |4.06          
Activations in place (kept)                               |12.00         |6.40          
Tiles of 128 rows                                         |34.24         |20.46         
Activations in place, tiles of 128 rows                   |23.05         |12.23         
The units multiply by the codes too, in halves            |16.01         |10.22         
The same, with activations in place                       |12.69         |6.61          
The same, with activations in place and 128 values a stage|12.08         |6.78          

- **In place** saves 24% and 28% of the time of the same loops. It would suit every format, and all four have it, but only `Q4_K` was timed.
- **Tiles of 128 rows** give each thread 64 outputs to hold, not 32, and take about twice as long, though they unpack each weight half as often.
- **Codes in halves:** a weight times its code is at most 945, which `F16` holds exactly, and the units can multiply it by bytes into `F32`. It spares the threads' scaling of each group, but is no faster.
- **Whole SIMD groups of rows.** The units read 16 rows at a time, so the activations' buffer has room for a multiple of 16; the outputs past the last row are dropped.

Muse Glimmer then read a prompt of 512 tokens at 351 tokens/s on the M5 Pro, against 263, and its products took 1,163 ms, against 1,635.

<a id="decision-fi"></a>
## FI: taller Q4_K tiles on the M5, and its minimums by the matrix units

On the M5's matrix units, products of more than 64 rows by `Q4_K` weights run in tiles of 128 rows, by 8 SIMD groups, and the units also add up the minimums' part of each half block (decided). Both are for prompts.

With activations read in place, scaling the units' sums took over 40% of the kernel. Probes timed ways to shrink it, for 512 rows, in milliseconds, the median of 9. The rows are from three runs, in each of which the library's kernel took 11.96 or 11.97 and 6.35 to 6.39:

Kernel                                                        |`[39936,6656]`|`[6656,19968]`
--------------------------------------------------------------|--------------|--------------
The library's, as of Decision FH                              |11.97         |6.35          
The same, no scaling                                          |6.87          |3.68          
Tiles of 32 rows, by 2 SIMD groups                            |15.27         |8.82          
128 rows, by 8                                                |11.76         |6.06          
256 rows, by 16                                               |13.83         |7.05          
128 rows, sums read from their buffer                         |11.41         |5.89          
The same, codes as whole numbers, added with `mad24`          |13.01         |6.65          
The same, both of a stage's codes held in registers           |13.06         |6.70          
The same, minimums left out, in pairs                         |9.50          |4.88          
The same, in pairs                                            |11.17         |5.74          
The same, minimums by the units (kept)                        |11.18         |5.75          
The same, minimums by the units, in pairs                     |10.85         |5.58          
The same, and a half block's scales in arrays of single floats|10.83         |5.56          

- **Codes** as whole numbers or in registers: in their run the codes lay in threadgroup memory as pairs of floats, and the same kernel without either change took 12.21 and 6.30. Both are slower than that too.
- **Taller tiles** share each unpacked weight among more rows. Each thread still holds 32 sums, unlike in the tiles of 128 rows that Decision FH timed.
- **Minimums by the units.** An output needs `Σ t·Σy` of each half block, of four minimums' codes and four groups' sums. Each sum is split into two signed bytes, `128 · high + low`, and the units multiply them by `t` and `128 · t` in `F16`, adding in `F32`. These are whole numbers below 2²⁴, so the order cannot matter. `matmul2d` takes depths only in multiples of 16, which Metal's specification does not say, so half the depth is zeros.
- **In pairs,** not kept: each thread's 32 sums are of 2 rows and 16 columns on the M5 Pro, so what belongs to a row or a column can be read once. It would save another 3%, but Metal does not promise those places, and the kernel would need a check and another way to run.
