---
name: use-tensomite
description: Use when writing Crystal code that computes with tensomite's tensors directly (arrays on CPU, BLAS, Metal or CUDA, broadcasting, reductions, matrix products, automatic gradients), such as fitting parameters by gradient descent, numerical work, or a custom op inside a model, and when a tensomite program is slow, runs out of memory, or raises a shape, dtype or device error. For training a neural network use train-a-model; for loading and running a pretrained GPT-2 or Llama use run-a-model.
---

# Compute with tensomite's tensors

Tensomite is a Crystal tensor library. Its tensors are lazy: arithmetic records a graph, and the work runs when the numbers are read. That graph also gives automatic gradients, so any differentiable computation can be optimised, not only neural networks. In a dependent project the shard is in `lib/tensomite/`; paths below are relative to the tensomite checkout, so prefix them with `lib/tensomite/` there.

## Steps

1. **Add the shard** to `shard.yml` and run `shards install`; it needs Crystal 1.22 or later. Then `require "tensomite"` and `include Tensomite`. `require "tensomite/core"` brings tensors, gradients and devices without the neural-network layers, optimisers and models.

   ```yaml
   dependencies:
     tensomite:
       github: nogginly/tensomite.cr
   ```

2. **Make tensors from flat, row-major data.** The dtype follows the array: `Float32` gives `F32`, `Int32` gives `I32`. Read results with `to_a(Float32)` or `to_a(Int32)`.

   ```crystal
   a = Tensor.from([1, 2, 3, 4, 5, 6].map(&.to_f32), [2, 3])
   Tensor.zeros([3]); Tensor.full([2, 2], 7)
   (a * 2 + 1).to_a(Float32)   # => [3.0, 5.0, 7.0, 9.0, 11.0, 13.0]
   ```

3. **Compute.** Elementwise `+ - * /`, `exp`, `log`, `sqrt`, `tanh`, `maximum`; reductions `sum`, `max`, `mean` over an axis or everything (`keepdims: true` to broadcast back); views `reshape`, `transpose`, `permute`, `slice`, `expand`; `Tensor.cat`, `Tensor.stack`, `gather`; `matmul` with batch axes. Smaller operands broadcast from the right, as in NumPy: a `[1, 2]` centre minus `[n, 2]` points gives `[n, 2]`.

4. **Pick a device** and pass it to every tensor made from data. All operands of an op must be on one device; `t.to(device)` copies.

   Device |Require                                        |Use
   -------|-----------------------------------------------|----------------------------------------------
   `CPU`  |none                                           |the default and the reference; slow for large matrix products
   `BLAS` |`require "tensomite/blas"`                     |the CPU with Accelerate or OpenBLAS matrix products
   `Metal`|`require "tensomite/metal"`, on Apple Silicon  |the GPU; check `Metal.available?`
   `CUDA` |`require "tensomite/cuda"`, built with `-Dcuda`|an NVIDIA GPU; check `CUDA.available?`

   Use the shared instances (`BLAS.default`), never new ones.

5. **Get gradients** with `Tensomite.grad(loss, [x, y])` for a one-element `loss`. Gradients are lazy tensors built from the loss's graph, so call `grad` before reading the loss: reading it realises it and frees the graph. `t.detach` makes a constant that no gradient flows through.

6. **Optimise.** An optimizer returns new tensors, since tensors never change in place. For plain tensors, `optimizer.step(params, grads)`; for a `Module`'s parameters, `AdamW.new(model.params, ...)` and `step(loss)` (see train-a-model).

   ```crystal
   optimizer = AdamW.new(lr: 0.05, weight_decay: 0.0)
   loss = ((points - centre) * (points - centre)).sum(1).sqrt.mean
   centre = optimizer.step([centre], Tensomite.grad(loss, [centre])).first
   ```

7. **In loops, call `GC.collect` once per iteration.** Freed device buffers return to the pool only when the collector runs.

8. **Build with `--release`**: `crystal run --release main.cr`. Debug builds of tensor code are far slower. For CUDA add `-Dcuda`.

## A complete program

`skills/use-tensomite/example.cr` fits a circle's centre and radius to 200 noisy points by gradient descent on the CPU, with plain tensors and AdamW. Copy it into the project and run `crystal run --release example.cr`.

## When something goes wrong

- **Shape and dtype errors** (`ShapeError`, `DTypeError`) are raised when the op is written, not when it runs, so the stack trace points at the line. `ExecutionError` comes when the graph runs, such as a `gather` index out of range; `DeviceError` when a device is unavailable. Numbers go on the right of an operator (`x * 2`, not `2 * x`); `F32` and `I32` never mix without converting.
- **"grad met a realised ... node":** something read a tensor on the path to the loss before `grad` was called. Compute gradients first, then read.
- **Slow:** a debug build, the plain `CPU` device on large matrix products (use `BLAS`), or many small `realize` calls on a GPU. `Tensor.realize([a, b, c])` runs several tensors and waits once.
- **Memory grows:** no `GC.collect` in the loop, or a graph kept alive across iterations (a tensor from step *n* used in step *n + 1* without being realised). `device.live_bytes` and `device.peak_live_bytes` measure it; `device.reset_peak` starts a new peak.
- **Results differ between devices** in the last bits: devices add in different orders. On one device, results repeat exactly run to run.
- **Seeing the graph:** `puts tensor.to_mermaid` draws it as a Mermaid flowchart.

## Limits

- Computation is in `F32` with `I32` for indices; there is no `F64`. Long iterative computations accumulate `F32` rounding.
- No convolution, FFT, cumulative sum, sorting or sparse tensors, and no random numbers generated on the device; make random data on the host with `Random` and upload it.
- Each iteration builds and runs a graph, so a loop of many tiny steps pays that overhead each time; batch work into larger tensors where possible. Differentiating through many steps keeps every step's graph until `grad` runs.
- A tensor holds at most 2³¹ − 1 elements, 8 GiB in `F32`.
- `Tensomite.kernel(:name) { |x, a| ... }` compiles an elementwise expression into one fused kernel with its gradient (`GUIDE.md`, "Fused kernels").

## Where to read more

- `GUIDE.md`: the whole API with examples, from "The idea: describe now, compute later" to "Devices", "Fused kernels" and "Errors".
- `TUTORIAL.md`: a walk through `examples/multiply.cr`.
- `skills/train-a-model/SKILL.md` and `skills/run-a-model/SKILL.md`.
