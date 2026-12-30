# Tensomite: user's guide

Tensomite is a tensor library for Crystal: arrays of numbers with the operations that machine learning needs, automatic gradients for training, and devices that run the work on the CPU, through BLAS, or on an Apple GPU. This guide explains the API with small examples. [The tutorial](TUTORIAL.md) then trains a tiny model from start to finish.

Every example here was run, and its output is shown in a `# =>` comment.

## Installing

Add tensomite to your project's `shard.yml`, then run `shards install`:

```yaml
dependencies:
  tensomite:
    github: nogginly/tensomite.cr
```

Tensomite needs Crystal 1.22 or later. In your code:

```crystal
require "tensomite"
include Tensomite
```

`include Tensomite` lets you write `Tensor` rather than `Tensomite::Tensor`. The faster devices are opt-in (see "Devices" below).

**What to require.** One shard, with a door for each use:

Require          |What it brings                                                                                         
-----------------|-------------------------------------------------------------------------------------------------------
`tensomite/core` |tensors, gradients, custom kernels and the built-in devices, for numerical work without neural networks
`tensomite`      |the core, plus modules, optimisers, model files, tokenisers, GPT-2 and Llama                           
`tensomite/serve`|all of `tensomite`, plus `Serve::Engine`, which answers completions and chats with a model             

`tensomite/blas`, `tensomite/metal` and `tensomite/cuda` each add a device to the core, and nothing else: a program that uses models requires `tensomite` too.

**Which build.** `--release` optimises the whole program as one module, so every change rebuilds all of it: about 9 s on an M5 Pro and 18 s on a GB10 for a GPT-2 training program. `-O3` without `--release` optimises each type on its own and rebuilds only what changed, in about 2 s, but cannot inline across types, so host code runs slower: about three times on `BLAS`, 1.7 times on `CPU`. On `Metal` and `CUDA` the host only builds and launches the graph, and a GPT-2 training step is within 1 ms either way. So for a loop that edits and reruns a program on a GPU, build with `-O3`; for anything that computes on the host, and for runs you measure, with `--release`.

```sh
crystal build -O3 -Dcuda train.cr      # edit, rebuild in seconds, train on the GPU
crystal build --release train.cr       # host devices, benchmarks, releases
```

## The idea: describe now, compute later

A tensor in tensomite is **lazy**. Writing `a * 2 + 1` does no arithmetic. It records what you asked for, as a node in a graph. The work happens when you ask for the numbers, with `to_a` or `realize`.

Because the whole graph exists before anything runs, tensomite can work out gradients from it, combine operations into fewer passes over memory, and reuse memory between them.

```mermaid
flowchart LR
    Write["a * 2 + 1"] --> Graph["graph of nodes (no work yet)"]
    Graph --> Ask{{"to_a or realize?"}}
    Ask -- yes --> Run["device runs the nodes"]
    Run --> Numbers["numbers"]
```

```crystal
a = Tensor.from([1, 2, 3, 4, 5, 6].map(&.to_f32), [2, 3])
b = a * 2 + 1
b.node.realized?  # => false
b.to_a(Float32)   # => [3.0, 5.0, 7.0, 9.0, 11.0, 13.0]
```

Mistakes in shape or type are still reported at once, when you write the operation, not later when it runs (see "Errors").

## Creating tensors

A tensor has a **shape** (its size along each axis), a **dtype** (`F32` or `I32`) and a **device**. Data is given flat, in row-major order: the last axis varies fastest.

```crystal
a = Tensor.from([1, 2, 3, 4, 5, 6].map(&.to_f32), [2, 3])
a.shape   # => [2, 3]
a.dtype   # => Tensomite::DType::F32
a.size    # => 6
a.to_a(Float32)  # => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

Tensor.full([2, 2], 7).to_a(Float32)    # => [7.0, 7.0, 7.0, 7.0]
Tensor.zeros([3]).to_a(Float32)         # => [0.0, 0.0, 0.0]
Tensor.from([1, 2, 3], [3]).dtype       # => Tensomite::DType::I32
```

The dtype comes from the array's element type: `Float32` gives `F32`, and `Int32` gives `I32`. `to_a` takes the type you expect back, and raises `DTypeError` if it is the wrong one. Shape `[]` is a scalar, a tensor of one element.

**16-bit floats.** `BF16` keeps `F32`'s range with 8 bits of precision; `F16` has 11 bits of precision and a range of ±65504. Each takes half the memory of `F32`. `to(dtype)` converts among the three, rounding to nearest with ties to even, as PyTorch does, and its gradient converts back. Ops on 16-bit tensors compute in `F32` and round each result once: a matrix product or a sum adds in `F32`, so long sums do not stall as they would in 8 bits of precision. A number in arithmetic, as in `x * 0.1`, is rounded to the tensor's dtype first; optimizers update 16-bit params in `F32`, so theirs are not (below). Both operands of an op share a dtype; convert one with `to` to mix them. On CUDA and Metal, 16-bit kernels read and write 16-bit values for matrix products, data movement, elementwise ops and `Tensomite.kernel`s, softmax, the norms, rotary embeddings and fused attention; other ops, such as gradients' row ops, widen to `F32` on the GPU first.

Models run in 16 bits too: `GPT2.load(path, dtype: DType::BF16)`, `Llama.load(dir, dtype: DType::BF16)` or `model.to(DType::BF16)` hold the weights, the activations and the KV cache in half the memory. Norms and softmax compute in `F32` inside their ops and round once, and the logits are `F32`, the head's `F32` sums kept rather than rounded (`matmul(other, dtype: DType::F32)`). On GPT-2 small, `F16` logits stay within a KL divergence of 0.00002 of `F32`'s and `BF16` ones within 0.007. A model with quantised weights computes in `F32`.

```crystal
x = Tensor.from([1.0_f32, 1.00390625_f32], [2])
h = x.to(DType::BF16)
h.to_a(BF16).map(&.to_f32)          # => [1.0, 1.0]
h.to(DType::F32).to_a(Float32)      # => [1.0, 1.0]
```

## Arithmetic and broadcasting

`+`, `-`, `*` and `/` work element by element, between two tensors or a tensor and a number (with the number on the right: `a * 2`, not `2 * a`). There is unary minus, `exp`, `log`, `tanh` and `sqrt`, and `maximum` and `greater_equal` between tensors.

When shapes differ, the smaller one is **broadcast**: repeated along the axes where it has size 1, or which it lacks, counting from the right.

```crystal
row = Tensor.from([10, 20, 30].map(&.to_f32), [3])
(a + row).to_a(Float32)   # => [11.0, 22.0, 33.0, 14.0, 25.0, 36.0]   (row added to each row)

col = Tensor.from([100, 200].map(&.to_f32), [2, 1])
(a + col).to_a(Float32)   # => [101.0, 102.0, 103.0, 204.0, 205.0, 206.0]   (one number per row)

(-a).to_a(Float32)                                           # => [-1.0, -2.0, ...]
a.maximum(Tensor.from([3, 3, 3].map(&.to_f32), [3])).to_a(Float32)  # => [3.0, 3.0, 3.0, 4.0, 5.0, 6.0]
Tensor.from([1, 4, 9].map(&.to_f32), [3]).sqrt.to_a(Float32)         # => [1.0, 2.0, 3.0]
```

Both operands must have the same dtype; there is no automatic conversion between `F32` and `I32`. `exp`, `log`, `tanh`, `sqrt` and `/` need `F32`.

## Reductions

`sum`, `max` and `mean` reduce over one axis, or over everything when no axis is given. Negative axes count from the end. `keepdims: true` keeps the reduced axis with size 1, which is handy for broadcasting the result back.

```crystal
a.sum.to_a(Float32)      # => [21.0]
a.sum(0).to_a(Float32)   # => [5.0, 7.0, 9.0]    (down the columns)
a.sum(1).to_a(Float32)   # => [6.0, 15.0]        (along the rows)
a.max(-1).to_a(Float32)  # => [3.0, 6.0]
a.mean(1, keepdims: true).shape  # => [2, 1]
```

## Reshaping and other views

These change how a tensor's data is read, without copying it:

Method                     |What it does                                                        |Example on `a` (`[2, 3]`)                 
---------------------------|--------------------------------------------------------------------|------------------------------------------
`reshape(shape)`           |same elements, new shape                                            |`a.reshape([3, 2])`                       
`transpose(i = -2, j = -1)`|swaps two axes                                                      |`a.transpose.shape # => [3, 2]`           
`permute(axes)`            |reorders all axes                                                   |`a.permute([1, 0])`                       
`slice(axis, start, stop)` |a range along one axis, `stop` excluded                             |`a.slice(1, 1, 3) # => [[2, 3], [5, 6]]`  
`expand(shape)`            |repeats size-1 axes                                                 |`row.reshape([1, 3]).expand([2, 3])`      
`contiguous`               |copies into row-major order, if needed                              |`a.transpose.contiguous`                  
`unbind(axis = 0)`         |its slices along one axis, each without it: `Tensor.stack`'s inverse|`a.unbind(0).map(&.shape) # => [[3], [3]]`

And three that build new tensors:

```crystal
Tensor.cat([a, a], 0).shape   # => [4, 3]   (joined along axis 0)
Tensor.stack([a, a], 0).shape # => [2, 2, 3] (stacked along a new axis 0)

table = Tensor.from([0, 1, 10, 11, 20, 21].map(&.to_f32), [3, 2])
table.gather(Tensor.from([2, 0], [2])).to_a(Float32)   # => [20.0, 21.0, 0.0, 1.0]   (rows 2 and 0)
```

`gather` picks rows of a 2-D table by `I32` indices. It is how embeddings work: a token's id selects its row.

One op changes a buffer instead of making a new one. `write(value, axis, start)` copies `value` into positions `start` onwards along `axis`, in place, and returns a tensor sharing the buffer:

```crystal
cache = Tensor.zeros([4, 2])
cache = cache.write(Tensor.from([1f32, 2f32], [1, 2]), 0, 1)   # row 1 is now [1, 2]
```

The target must cover its whole buffer, and anything read from it before the write must be realised first, or it may see the new values. It exists for caches that grow without copying; `CausalSelfAttention::Cache.new(capacity: n)` uses it.

## Matrix products

`matmul` multiplies `[..., m, k]` by `[..., k, n]`. Leading axes are batch axes, broadcast like elementwise operands.

```crystal
w = Tensor.from([1, 0, 0, 1, 1, 1].map(&.to_f32), [3, 2])
a.matmul(w).to_a(Float32)   # => [4.0, 5.0, 10.0, 11.0]

Tensor.zeros([4, 2, 3]).matmul(Tensor.zeros([3, 5])).shape   # => [4, 2, 5]
```

A second argument adds a bias, with the same bits as a separate `+`. A `[n]` vector, as `Linear` has, is added inside the product, saving an op; any other bias that broadcasts is added after it:

```crystal
a.matmul(w, Tensor.from([0.5f32, -1f32], [2])).to_a(Float32)   # => [4.5, 4.0, 10.5, 10.0]
```

## Neural-network building blocks

Method                                                           |Use                                                                                                                                                                                                                                                                                                                                                 
-----------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
`gelu`                                                           |the GELU activation (tanh approximation), as in GPT-2                                                                                                                                                                                                                                                                                               
`softmax(axis = -1)`                                             |turns scores into probabilities that sum to 1                                                                                                                                                                                                                                                                                                       
`softmax(scale: s, mask: m)`                                     |the softmax of `x · s + m`, as attention takes it, in one fused op                                                                                                                                                                                                                                                                                  
`log_softmax(axis = -1)`                                         |the log of `softmax`, computed stably                                                                                                                                                                                                                                                                                                               
`layernorm(weight, bias, eps = 1e-5)`                            |normalises each row to mean 0 and variance 1, then scales and shifts                                                                                                                                                                                                                                                                                
`rmsnorm(weight, eps = 1e-5)`                                    |divides each row by its root mean square, then scales, as in Llama, in one fused op                                                                                                                                                                                                                                                                 
`rmsnorm(eps = 1e-5)`                                            |the same without a weight, as by a weight of ones, bit for bit; PyTorch's `F.rms_norm` with no `eps` uses `Float32::EPSILON`                                                                                                                                                                                                                        
`silu`, `swiglu(up)`                                             |SiLU, `x · sigmoid(x)`, and Llama's gate `silu(x) · up`, each one fused kernel                                                                                                                                                                                                                                                                      
`relu`, `square`, `sigmoid`, `rsqrt`                             |`max(0, x)` (its gradient at 0 is 0, as PyTorch's), `x · x`, `1 / (e^-x + 1)` and `1 / √x`; each one op, the last three fused kernels with their composites' bits                                                                                                                                                                                   
`rotate_half`, `rope(cos, sin)`                                  |swaps the last axis's halves and negates the first, `[x₁, x₂] → [-x₂, x₁]`; and `x · cos + rotate_half(x) · sin`, rotary embeddings in one fused op                                                                                                                                                                                                 
`cross_entropy(targets, reduction:, ignore_index:)`              |the loss of `[n, classes]` scores against `[n]` `I32` class indices: their mean, by default, `:sum`, or `:none` for each row's; rows whose target is `ignore_index` add nothing; the targets stay on the device; with `F32` scores, one fused op each way, which stores no `[n, classes]` log-softmax                                               
`pick(ids, ignore:)`                                             |each row's element at the column its `I32` id selects, `[rows]`, or 0 where the id is `ignore`; `place(ids, columns, ignore:)` is its gradient                                                                                                                                                                                                      
`Tensor.causal_mask(rows, cols, window: w)`                      |0 where a position may look, -∞ where it may not, for attention; with a window, each position sees itself and the `w` before it                                                                                                                                                                                                                     
`Tensor.attention(q, k, v, scale: s, mask: m)`                   |`softmax(q · kᵀ · s + m) · v`; on a GPU, for decoding's few rows, one fused op whose scores stay on the GPU                                                                                                                                                                                                                                         
`Tensor.attention(q, k, v, scale: s, causal: true, window: w)`   |the same under `causal_mask(rows, positions, window: w)`, with the same bits, but without building the `[rows, positions]` scores where the device fuses it (host devices but `BLAS`, and CUDA and Metal for heads up to 128 wide), so training keeps a few numbers per row, not a row of weights per query                                         
`Tensor.attention(q, k, v, scale: s, causal: true, form: :flash)`|the same as FlashAttention-2: one sweep of each band forward, keeping as little, on host devices other than `BLAS`, which falls back to the composite, and on CUDA and Metal for heads up to 128 wide; its results match the composite's within rounding, about 1e-7 of each tensor's largest value, not bit for bit, and are the same run after run

```crystal
logits = Tensor.from([1, 2, 3].map(&.to_f32), [1, 3])
logits.softmax.to_a(Float32)                           # => [0.09003057, 0.24472848, 0.66524094]
logits.cross_entropy(Tensor.from([2], [1])).to_a(Float32)  # => [0.40760595]
Tensor.from([-1, 0, 1].map(&.to_f32), [3]).gelu.to_a(Float32)  # => [-0.158808, 0.0, 0.841192]
```

## Gradients

`Tensomite.grad(loss, params)` returns the gradient of a one-element `loss` with respect to each tensor in `params`: how much the loss changes as each element of each param changes.

```crystal
x = Tensor.from([1, 2, 3].map(&.to_f32), [3])
loss = (x * x).sum
Tensomite.grad(loss, [x]).first.to_a(Float32)   # => [2.0, 4.0, 6.0]   (the derivative of x², 2x)
```

Gradients are lazy tensors too, built from the loss's graph. Two rules follow:

1. **Call `grad` before reading the loss.** Once a tensor is realised, the graph that made it is gone, and `grad` raises `Error` if it meets a realised intermediate. Reading the loss *after* `grad`, or together with the gradients, is fine.
2. **Use `detach` for constants.** `t.detach` returns `t`'s value with no history, so no gradient flows through it.

## Training

An optimizer turns gradients into new parameters. Tensors never change in place, so `step` returns new tensors; keep them for the next step.

Optimizer|Constructor                                                                   
---------|------------------------------------------------------------------------------
`SGD`    |`SGD.new(lr: 0.01, momentum: 0.0)`                                            
`AdamW`  |`AdamW.new(lr: 1e-3, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.01)`

An optimizer's state, such as AdamW's running averages `m` and `v`, lasts the whole run. To save a run and resume it, write `optimizer.state` with `SafeTensors.write` beside the model's weights, and keep `optimizer.steps`; later, `optimizer.restore(SafeTensors.open(path), steps: steps)` on an optimizer made with the same settings and parameters takes the step an uninterrupted run would have taken. `apps/finetune` does this in its checkpoints.

Here is a whole training loop, fitting `y = w · x` to points on `y = 3x`:

```crystal
w = Tensor.from([0f32], [1])
xs = Tensor.from([1, 2, 3, 4].map(&.to_f32), [4, 1])
ys = Tensor.from([3, 6, 9, 12].map(&.to_f32), [4, 1])
optimizer = SGD.new(lr: 0.02)

100.times do
  error = xs.matmul(w.reshape([1, 1])) - ys
  loss = (error * error).mean
  w = optimizer.step([w], Tensomite.grad(loss, [w])).first
end
w.to_a(Float32)   # => [2.9999998]
```

Every step has the same shape:

```mermaid
flowchart LR
    Forward["forward: predictions from params"] --> Loss["loss: one number"]
    Loss --> Grad["Tensomite.grad(loss, params)"]
    Grad --> Step["optimizer.step(params, grads)"]
    Step -- "new params" --> Forward
```

Nothing in the loop needs a neural network: any computation built from tensors can be fitted this way. `examples/fit_trajectory.cr` simulates six throws of a ball, 120 time steps each, and recovers its drag coefficient and launch speed from noisy sightings by differentiating through every step. AdamW moves each parameter by about `lr` a step, whatever its scale, so it fits `log(drag)` and the speed in tens of metres a second, unknowns that change by similar amounts.

A long training run should call `GC.collect` once per step. Freed device memory goes back to a pool when the collector runs, so collecting once per step lets the next step reuse the last one's buffers.

## Models from modules

Writing a model as tensors means keeping a list of parameters and remembering their order. `Tensomite::Module` does that bookkeeping. A model is a class whose instance variables hold its parts, and whose `forward` combines them:

```crystal
class Multiplier < Tensomite::Module
  def initialize
    @hidden = Linear.new(2, 64)
    @output = Linear.new(64, 1)
  end

  def forward(x : Tensor) : Tensor
    @output.call(@hidden.call(x).gelu)
  end
end

model = Multiplier.new
model.call(Tensor.zeros([3, 2])).shape   # => [3, 1]
model.named_params.keys                  # => ["hidden.weight", "hidden.bias", "output.weight", "output.bias"]
```

- **Parts are found at compile time.** Any instance variable holding a `Parameter` or a `Module` (or a union of them, or a nilable one), or an `Array` or `Hash` of them, is part of the model, named after the variable. Members of an array are named by position, `blocks.0.norm.weight`, and members of a hash by key, in insertion order, `value_embeds.1.weight`, as PyTorch's `ModuleDict` names them. An instance variable that holds parts any other way, such as an `Array` of `Array`s, fails to compile with a message naming it, so no part is ever left out of `params` unnoticed.
- **`forward` defines; `call` runs.** `call` runs `forward` with the same arguments, inside a scope named after the module's place in its parent, so diagrams show one box per part. `forward` can take any arguments.
- **A `Parameter` is a slot** holding a tensor (`param.value`), with a name and a flag for weight decay. Tensors never change; training replaces the tensor in each slot.
- **Weights are drawn from `Tensomite.rng`,** a generator seeded with 0, so the same program builds the same model on every run. Each built-in module also takes `rng:` and `device:` arguments, which a `Builder` (below) fills in.

Built-in module                                    |Parameters                                                       |`forward`                                                                                                                                                                                                                                                                                                                                                                                                                                                                 
---------------------------------------------------|-----------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
`Linear.new(inputs, outputs, bias: true)`          |`weight [inputs, outputs]` (decayed), `bias [outputs]`           |`x.matmul(weight) + bias`                                                                                                                                                                                                                                                                                                                                                                                                                                                 
`Embedding.new(count, width)`                      |`weight [count, width]` (decayed)                                |rows of the weight selected by `I32` ids of any shape                                                                                                                                                                                                                                                                                                                                                                                                                     
`LayerNorm.new(width, eps: 1e-5)`                  |`weight`, `bias`                                                 |`x.layernorm(weight, bias, eps)`                                                                                                                                                                                                                                                                                                                                                                                                                                          
`Activation.gelu`, `Activation.tanh`               |none                                                             |the function                                                                                                                                                                                                                                                                                                                                                                                                                                                              
`Sequential.new(layer, layer, ...)`                |its steps'                                                       |each step in turn                                                                                                                                                                                                                                                                                                                                                                                                                                                         
`CausalSelfAttention.new(width, heads, bias: true)`|`c_attn`, `c_proj` (both `Linear`)                               |`call(x, mask)`: GPT-2's multi-head attention over `[batch × length, width]` rows, under a `Tensor.causal_mask(length, length)`, or an `AttentionBand.new(length, window)`, which attends with `causal: true`, the mask's bits without its weights (under `dropout:` a band becomes its mask); `call(x, mask, cache)` also attends to the positions in a `CausalSelfAttention::Cache`, which with a `capacity` writes new positions in place rather than copying the cache
`RMSNorm.new(width, eps: 1e-5)`                    |`weight`                                                         |`x.rmsnorm(weight, eps)`                                                                                                                                                                                                                                                                                                                                                                                                                                                  
`SwiGLU.new(width, hidden)`                        |`gate_proj`, `up_proj`, `down_proj` (`Linear`s without biases)   |Llama's MLP, `down_proj(gate_proj(x).swiglu(up_proj(x)))`                                                                                                                                                                                                                                                                                                                                                                                                                 
`GroupedQueryAttention.new(width, heads, kv_heads)`|`q_proj`, `k_proj`, `v_proj`, `o_proj` (`Linear`s without biases)|`call(x, mask, rope)`, or `call(x, mask, rope, cache)`, with a mask or a band: Llama's attention, in which each key and value head serves `heads / kv_heads` query heads, with queries and keys rotated by a `RotaryEmbedding`; its cache holds `kv_heads` heads                                                                                                                                                                                                          

A `RotaryEmbedding.new(head_width, context, theta)` has no parameters: it holds the cosines and sines of the positions used so far, up to `context`, and `rope.call(x, start)` rotates `[..., length, head_width]` rows as positions `start` onwards. A `RotaryEmbedding::Yarn` given as `scaling:` stretches a model past the context it was trained on.

`Linear` draws its weight uniformly from ±1/√inputs, and `Embedding` from a normal distribution with standard deviation 0.02. Either takes `init:` to change that: `Init.uniform(bound)`, `Init.normal(std)` or `Init.constant(value)`.

```crystal
mlp = Sequential.new(Linear.new(2, 64), Activation.gelu, Linear.new(64, 1))
mlp.named_params.keys   # => ["steps.0.weight", "steps.0.bias", "steps.2.weight", "steps.2.bias"]
```

`Sequential` holds `Layer`s, modules whose `forward` takes one tensor and returns one. Every built-in module is a `Layer`. A model whose `forward` takes more, such as a transformer block that also takes a mask, inherits from `Module` instead.

**Builders.** A `Builder` holds the settings a model's parts share: the random generator, the device, whether `Linear`s have biases, and how weights are drawn. Its methods `linear`, `embedding`, `layernorm`, `attention` (a `CausalSelfAttention`), `rmsnorm`, `swiglu`, `grouped_attention` (a `GroupedQueryAttention`) and `parameter` take the same arguments as the modules, without those settings. `Sequential.build` makes a `Sequential` from a block in which `linear`, `layernorm`, `gelu` and `tanh` each add a step, and `add` adds any layer:

```crystal
class Block < Tensomite::Module
  def initialize(width : Int32, heads : Int32, build : Builder)
    @ln1 = build.layernorm(width)
    @attention = build.attention(width, heads)
    @ln2 = build.layernorm(width)
    @mlp = Sequential.build(build) do
      linear width, 4 * width
      gelu
      linear 4 * width, width
    end
  end

  def forward(x : Tensor, mask : Tensor) : Tensor
    x = x + @attention.call(@ln1.call(x), mask)
    x + @mlp.call(@ln2.call(x))
  end
end

build = Builder.new(rng: Random.new(1), device: BLAS.default, bias: false, init: Init.normal(0.02))
block = Block.new(128, 4, build)
```

- **Settings apply unless overridden.** With `bias: false` above, `build.linear(2, 3, bias: true)` still has a bias. `build.with(bias: true)` returns a builder with one setting changed.
- **`init: nil`,** the default, leaves each module's own: uniform ±1/√inputs for `Linear`, normal with standard deviation 0.02 for `Embedding`, `CausalSelfAttention` and `parameter`.
- **Pass the builder as a typed argument,** `build : Builder`, and give the constructor's other arguments types too. Crystal works out an instance variable's type from `build.linear(...)` only when it knows `build`'s type from the method's signature; a builder made in a local variable inside `initialize` does not work. For the same reason, `Sequential.build(build) do ... end` is a class method: Crystal does not work out a type from an instance method called with a block.

**Repeated parts** go in an array, which needs its type declared, because Crystal cannot infer it from `Array.new`:

```crystal
class Stack < Tensomite::Module
  @blocks : Array(Block)

  def initialize(layers : Int32, width : Int32)
    @embed = Embedding.new(100, width)
    @blocks = Array.new(layers) { Block.new(width) }
  end

  def forward(ids : Tensor) : Tensor
    @blocks.reduce(@embed.call(ids)) { |x, block| block.call(x) }
  end
end
```

Parameters are listed in the order the class declares its variables, so `@blocks`, declared above `initialize`, comes before `@embed`. Code that needs a particular parameter should look it up by name.

**Training a module.** Give the optimizer the model's parameters once; then `step(loss)` computes the gradients, reads the loss, replaces each parameter's value, and returns the loss's value:

```crystal
line = Linear.new(1, 1, bias: false, init: Init.constant(0))
optimizer = SGD.new(line.params, lr: 0.02)
100.times do
  error = line.call(xs) - ys
  optimizer.step((error * error).mean)
end
line.weight.value.to_a(Float32)   # => [2.9999998]
```

This is the same fit as in "Training", with the same result. `AdamW` applies weight decay only to parameters flagged for it: weight matrices and embeddings, not biases or normalisation parameters.

**Parameter groups.** To give some parameters their own settings, such as a faster learning rate for the weights than for the bias, split them into `AdamW::Group`s. A setting a group leaves out comes from the optimizer, and `initial_lr` keeps each group's starting rate, so a schedule can scale every group by one multiplier:

```crystal
weight = Parameter.new(Tensor.from([0f32], [1]))
bias = Parameter.new(Tensor.from([0f32], [1]), decay: false)
optimizer = AdamW.new([AdamW::Group.new([weight], lr: 0.1), AdamW::Group.new([bias], lr: 0.01)], weight_decay: 0.0)
x, y = Tensor.from([1, 2, 3].map(&.to_f32), [3, 1]), Tensor.from([3, 6, 9].map(&.to_f32), [3, 1])
100.times do |step|
  optimizer.groups.each { |group| group.lr = group.initial_lr * (1 - step / 100) }
  optimizer.step((x * weight.value + bias.value - y).square.mean)
end
weight.value.to_a(Float32)   # => [2.8941896]
bias.value.to_a(Float32)     # => [0.2861032]
```

Each group's parameters move exactly as under an `AdamW` of their own with its settings. `optimizer.lr = rate` still sets every group's rate, and state is numbered across the groups in order, so an optimizer of one group saves and restores exactly what `AdamW.new(params)` does.

**Other things modules do:**

- `model.save(path)` writes every parameter to a safetensors file under its name, or, for a path ending in `.gguf`, a GGUF file, which also holds quantised weights (see "Quantised models"); `model.load(path)` replaces each parameter with the tensor of the same name. A missing or extra name raises `Error`, unless `strict: false`; a different shape raises `ShapeError`. The file can be read by other tools, such as Hugging Face's `safetensors` package.
- `load(path, prefix: "transformer.")` reads names with a prefix in front, and `load(path, ignore: /\.attn\.bias$/)` skips tensors in the file that are not parameters. A model built only to be loaded can use `Init.placeholder`, zeros that take no memory, so building it allocates almost nothing.
- `model.to(device)` moves every parameter to another device.
- `tensor.to_mermaid(model: model, depth: 1)` draws a summary of the model's parts, with their parameter counts. [The tutorial](TUTORIAL.md) shows one.

## Devices

Each tensor lives on a device, given by the `device:` argument when it is created. All of an operation's operands must be on the same device; `t.to(device)` copies a tensor to another.

Device       |How to get it                                  |Use                                                                                                                                                                  
-------------|-----------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------
`CPU`        |built in; the default                          |correct and simple, the reference the others are tested against; slow for large `F32` matrices, fast for quantised ones (below)                                      
`BLAS`       |`require "tensomite/blas"`                     |the CPU with matrix products from Accelerate (macOS) or OpenBLAS (Linux): far faster for real models                                                                 
`Metal`      |`require "tensomite/metal"`, on Apple Silicon  |the GPU; `Metal.available?` says whether there is one                                                                                                                
`CUDA`       |`require "tensomite/cuda"`, built with `-Dcuda`|an NVIDIA GPU; `CUDA.available?` says whether there is one. Every `F32` op GPT-2 uses runs on the GPU; integer ops run on the CPU, with data kept in the GPU's memory
`SimDiscrete`|built in                                       |behaves like a GPU with separate memory, for testing code that moves data between devices                                                                            

```crystal
sim = SimDiscrete.default
(Tensor.from([1f32, 2f32], [2], sim) * 3).to_a(Float32)   # => [3.0, 6.0]
Tensor.from([1f32], [1]).to(sim).device.class             # => Tensomite::SimDiscrete
```

Use each device's shared instance, such as `BLAS.default`, `Metal.default` or `CUDA.default`, rather than creating new ones. `realize` waits for the device to finish, which on a GPU leaves it idle while the host prepares the next piece of work; `Tensor.realize([a, b, c])` computes several tensors and waits once, as an optimizer's `step` does for the loss, its state and every update. Building with CUDA needs the NVIDIA driver and NVRTC, NVIDIA's runtime compiler; see "Working on the CUDA device" in `DEVELOPMENT.md`. Results repeat exactly from run to run on every device. Different devices may differ in the last bits of a result, because they add numbers in different orders.

**Memory in use.** Every device counts the bytes its live buffers hold, and the most they have held, as PyTorch's `memory_allocated` and `max_memory_allocated` do. Memory a device keeps in its pool for reuse is not counted, nor are tensors mapped from a file. The peak includes intermediates that live only inside one `realize`.

```crystal
device.reset_peak
optimizer.step(loss)
device.peak_live_bytes / 2**20   # the step's high-water mark, in MiB
device.live_bytes                # what is held now
```

## Fused kernels

Each operation is a separate pass over memory. `Tensomite.kernel` compiles a whole elementwise expression into one kernel, for the CPU and the GPU, with its gradients worked out at compile time:

```crystal
Tensomite.kernel(:axpb) { |x, a, b| x * a + b }

x = Tensor.from([1, 2, 3].map(&.to_f32), [3])
Tensomite::Kernels::AXPB.call(x, Tensor.from([2f32], [1]), Tensor.from([1f32], [1])).to_a(Float32)
# => [3.0, 5.0, 7.0]
```

The block may use `+`, `-`, `*`, `/`, number literals, constants such as `Math::PI`, and `tanh`, `exp`, `log` and `sqrt`. Its inputs must be `F32` tensors on one device, and are broadcast like operands. `gelu` is defined this way.

## Seeing the graph

`to_mermaid` draws the graph behind a tensor as a [Mermaid](https://mermaid.js.org) flowchart, which any Mermaid viewer renders:

```crystal
x = Tensor.from([1, 2, 3].map(&.to_f32), [3])
puts (x * x).sum.to_mermaid
```

```mermaid
flowchart TB
    n0["leaf [3]"]
    n1["Mul [3]"]
    n2["Sum []"]
    n0 --> n1
    n0 --> n1
    n1 --> n2
    classDef leaf stroke:#2b8a3e,stroke-width:2px
    class n0 leaf
    classDef root stroke:#c92a2a,stroke-width:2px
    class n2 root
```

For a model, name its parts with `Tensomite.scope("name") { ... }` and its weights with `tensor.named("name")`. Then `to_mermaid(depth: 1, params: model_params)` draws one box per part, with its operation and parameter counts, and folds repeated parts (such as a transformer's blocks) into one. [The tutorial](TUTORIAL.md) shows one.

## Pretrained models: GPT-2

Tensomite loads GPT-2 from Hugging Face's safetensors files. `scripts/fetch_gpt2.sh` downloads GPT-2 small (124M parameters) with its tokeniser files into `models/gpt2`; `scripts/fetch_gpt2.sh medium` (or `large`, `xl`) downloads a larger one into `models/gpt2-medium`. Load those with their heads, `n_head` in their `config.json`: 16, 20 and 25.

```crystal
model = GPT2.load("models/gpt2/model.safetensors")   # device: BLAS.default or Metal.default for speed
bpe = BPE.from_files("models/gpt2/vocab.json", "models/gpt2/merges.txt")

ids = model.generate(bpe.encode("The meaning of life is"), 12)
puts bpe.decode(ids)   # => " not the same as the meaning of death.\n\nThe"

sampler = Sampler.new(temperature: 0.8, top_k: 40, seed: 1)
puts bpe.decode(model.generate(bpe.encode("Once upon a time"), 10, sampler))
```

`top_p: 0.9` keeps the fewest tokens that hold 90% of the probability, and `min_p: 0.05` those at least a twentieth as likely as the likeliest. The temperature applies first, then `top_k`, `top_p` and `min_p`, as in `transformers`.

To stream text a token at a time, decode each token's bytes with `bpe.decode_bytes(ids)`, which may end partway through a character, and print only whole characters; `bpe.id?("<|endoftext|>")` gives GPT-2's end-of-text token, 50256, after which the model has finished. `apps/server` does both, serving a model over HTTP.

**Tokenisers in one file.** Newer models publish their tokeniser as a single `tokenizer.json`, which `BPE.from_json` reads. It holds special tokens as well, such as ChatML's `<|im_start|>`, and `encode` gives each one its own id wherever it appears in the text. For text from users, call `encode(text, special: false)`, so that typing `<|im_end|>` cannot end a message early. It reads byte-level BPE tokenisers, GPT-2's kind, with or without SmolLM2's rule that every digit is a token of its own, and Gemma's, which merges characters, not bytes, over a whole message. Anything else, such as a unigram tokeniser or another normaliser, raises rather than encoding wrongly.

```crystal
bpe = BPE.from_json("models/smollm2-135m-instruct/tokenizer.json")
bpe.encode("<|im_start|>user\nWhat is 12 + 345?")
# => [1, 4093, 198, 1780, 314, 216, 33, 34, 1232, 216, 35, 36, 37, 47]: 1 is <|im_start|>; 33 to 37 are the digits 1 to 5
```

A `tokenizer.json` whose pre-tokeniser is a `Split` regex followed by a `ByteLevel` with its own regex off, as GPT-4-style tokenisers have, encodes with that regex instead of GPT-2's. A `tiktoken` tokeniser, such as one pickled by a Python training script, converts to such a file with `scripts/tiktoken_to_json.py`, and then encodes as `tiktoken` does, bit for bit: `encode(text, special: false)` is `encode_ordinary`, and `encode(text)` is `encode` with every special token allowed.

```sh
python scripts/tiktoken_to_json.py tokenizer.pkl tokenizer.json   # needs pip install tiktoken
```

To set the regex directly, pass it as `BPE.new(..., pattern: Regex.new(source, Regex::Options::UCP))`.

`model.forward_last(ids, cache)` is `forward` for the last position alone, `[1, vocab]`: the final norm and the head, the largest product, run on one row, as `generate` and `apps/server` use it. `generate` returns only the new tokens, and with `stop:` it ends after any of the given tokens, such as `<|endoftext|>`, which it returns last. Without a sampler it picks the likeliest token each time (greedy), so the output is always the same. With a `Sampler` it picks at random, in proportion to each token's probability, among the `top_k` likeliest tokens (all of them when `top_k` is 0, the default). A `temperature` above 1 makes unlikely tokens more likely to be picked, and below 1 less likely. The same seed gives the same text.

**Long prompts** run in pieces. Attention scores every new position against every one held, so a prompt run whole takes memory that grows with the square of its length. `forward_last`, and so `generate` and the server, runs at most `model.prefill_rows` positions at a time, 512 by default, and fewer once one layer's scores would pass 512 MiB. The answer is the same, to the bit on a shape-invariant device. `forward`, which returns every position's logits, runs its ids whole. `bench/prefill.cr` times several piece sizes on a model.

**Many sequences at once.** A batch cache holds a row per sequence, each of its own length. Each call appends any number of tokens to each row, none for an idle row, and returns the logits of each active row's last position, in row order. The products run once for every row's tokens, so decoding 32 sequences together reads each weight once a step, not 32 times; attention runs per row on that row's own cache, so each row's logits are those it gets decoded alone, whatever else is in the batch, bit for bit on every device but `BLAS`. `reset(row)` empties a row for a new sequence. The cache's buffers hold every row at its full capacity from the first call: 64 rows of 2,048 positions for a model of 8 layers of width 512 take about 4.3 GB, so give `capacity:` no more than a sequence needs.

```crystal
cache = model.new_batch_cache(rows: 64, capacity: 2048)
logits = model.forward_last(appends, cache)   # appends[row] : Array(Int32), maybe empty → [active rows, vocab]
cache.length(3)                               # positions row 3 holds
cache.reset(3)                                # row 3 starts a new sequence
```

`model.forward(appends, cache)` gives every new position's logits instead, `[total, vocab]`, the rows' one after another. Masking and sampling stay with the caller, a row at a time.

`GPT2` is a `Module`, and its parts have the names used in Hugging Face's file: `wte` and `wpe` (the token and position embeddings), `h.0` to `h.11` (the blocks, each with `ln_1`, `attn`, `ln_2` and `mlp`), and `ln_f`. So `model.named_params["h.0.attn.c_attn.weight"]` is that weight, and diagrams of the model use the same names.

**Fine-tuning.** Called with a tensor of token ids `[batch, length]`, a GPT-2 runs each row as its own sequence from position 0, without a cache, and returns lazy logits `[batch * length, vocab]` to train with:

```crystal
optimizer = AdamW.new(model.params, lr: 1e-4, weight_decay: 0.01)
loss = optimizer.step(model.call(inputs).cross_entropy(targets))   # inputs [8, 256], targets [2048]
model.save("models/gpt2-tuned/model.safetensors")
```

Fine-tuning on a small text overfits quickly: the model starts to memorise the text, and its loss on text it has not seen rises. Dropout, which zeroes a random tenth of the activations at each step, keeps the model from relying on any one of them. Pass a `Dropout` to apply it, a new one each step with its own seed; without one, nothing is dropped, as in inference:

```crystal
loss = model.call(inputs, dropout: Dropout.new(0.1, seed: step.to_u64)).cross_entropy(targets)
```

`x.dropout(0.1, seed: 42_u64)` applies it to any `F32` tensor. The same seed gives the same mask on every device, and gradients flow through the same mask.

Each block keeps its attention weights, `[batch, heads, length, length]`, for the backward pass, so a step's memory grows with the square of the context. When memory binds, set `model.attention_form = :band` (or pass `attention_form: :band` to the `Builder`): each block then attends with `causal: true` (see "Neural-network building blocks"), keeping a few numbers per row instead, with the same logits and gradients, bit for bit. At 2,048 positions it took a small GPT-2's step from 2.68 to 1.53 GB on a GB10, but made it a fifth slower; on an M5 Pro, twice as slow. Under a narrow window the band is also the faster form, as it skips the keys a mask would hide: an `AttentionBand.new(length, 4)` at 2,048 positions attends forward and back 7 times as fast as its mask on the GB10 and 5 times on the M5 Pro. `model.attention_form = :flash` keeps as little, in three sweeps of the keys rather than six, with logits and gradients within rounding of the composite's, about one part in ten million, rather than bit for bit (see `Tensor.attention`). Dropout falls on the weights, so with it each block builds them either way. `Llama` has the same setting.

To train on some tokens only, such as a reply and not the prompt before it, give the others a target of `-1` and pass `ignore_index: -1`: they add nothing to the loss, and the mean is over the tokens kept. To weight each token, as a policy gradient weights by advantage, take each row's loss and reduce it yourself; it costs one value a token, not a row of the vocabulary:

```crystal
losses = logits.cross_entropy(targets, reduction: :none)  # [n]
loss = (losses * advantages).sum / losses.size            # advantages [n], F32
```

`bench/train_gpt2.cr` fine-tunes GPT-2 small on a text file for a few steps and reports the cost of a step; `apps/finetune` runs a whole fine-tune, with checkpoints, validation and early stopping, and exports a model `apps/server` serves. Fine-tuning keeps a gradient and AdamW's `m` and `v` beside every weight, so GPT-2 small needs about 2 GB for them in F32, before activations.

**Training in 16 bits.** A model converted with `to(DType::BF16)`, or loaded with `dtype: DType::BF16`, trains as it is: activations and gradients are 16-bit, and the optimizer keeps an `F32` master copy of each 16-bit weight. Each step widens the gradient, updates the copy in `F32` and rounds it back into the weight. Without the copy, an update smaller than the weight's spacing would round away (a BF16 weight of 1.0 moves only in steps of 1/128), and `F16` would round AdamW's `eps` of 1e-8 to 0. The copies are part of `optimizer.state`, as `master.0` and so on, so a resumed run continues with the same bits. Weights, gradients, `m`, `v` and the copies take as much memory as `F32` training; what 16 bits save are the activations and the bytes each product reads. On the host, ops widen 16-bit values to `F32` copies, so 16-bit training there is slower and larger than in `F32`. `F16` reaches only about 6e-8, below which GPT-2's gradients round to 0 and training diverges, so with an `F16` param, `optimizer.step(loss)` scales the loss before differentiating, 32768 at first, and divides the gradients by the scale in `F32`. A step whose gradients are then infinite or `NaN` changes nothing and halves the scale; 2,000 finite steps in a row double it. `optimizer.loss_scale` and `optimizer.skipped_steps` report it, and `optimizer.state` saves it. `step(params, grads)` takes gradients as given, unscaled. Expect the loss to follow `F32`'s closely, not exactly: a tiny GPT-2 stays within 0.01 of it over 40 steps, and GPT-2 small ends 20 steps at 3.604 against 3.596. A learning rate high enough to make `F32` training unstable makes the curves part.

For other weights in safetensors files, `SafeTensors.open(path)` lists them (`names`) and loads each as a tensor (`file["name", device]`). `SafeTensors.write(path, {"name" => tensor, ...})` writes tensors to a new file.

## Pretrained models: Llama family

`Llama` loads Llama-family models, such as SmolLM2, from a Hugging Face model directory: its `config.json` gives the sizes and its `model.safetensors` the weights, or the shards `model.safetensors.index.json` lists. `scripts/fetch_smollm2.sh` downloads SmolLM2-135M-Instruct into `models/smollm2-135m-instruct`. Its weights ship as `BF16`; they load as `F32`, or as they are with `dtype: DType::BF16`. Compared with GPT-2, the parts are different but play the same roles:

GPT-2                                |Llama                                    |What it changes                                                                         
-------------------------------------|-----------------------------------------|----------------------------------------------------------------------------------------
learned position embeddings          |rotary embeddings (`RotaryEmbedding`)    |positions rotate queries and keys, so attention depends on how far apart two tokens are 
`LayerNorm`                          |`RMSNorm`                                |no mean subtracted and no bias                                                          
GELU MLP                             |SwiGLU MLP (`SwiGLU`)                    |a gate, `silu(gate) · up`, chooses what passes                                          
one key and value head per query head|grouped queries (`GroupedQueryAttention`)|SmolLM2's 9 query heads share 3 key and value heads, so the cache is a third of the size

```crystal
model = Llama.load("models/smollm2-135m-instruct", BLAS.default)
bpe = BPE.from_json("models/smollm2-135m-instruct/tokenizer.json")
prompt = bpe.encode("<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n")
puts bpe.decode(model.generate(prompt, 64, stop: [bpe.specials["<|im_end|>"]]))
# => The capital of France is Paris. ... <|im_end|>
```

A loaded `Llama` joins the projections that read the same input, queries, keys and values, and the MLP's gate and up, into one product each (`Linear.merge`), which halves the dispatches of a decoded token's products without changing its logits.

An instruct model expects its chat template, ChatML for SmolLM2, as above, and `stop:` ends a turn at `<|im_end|>`. `GPT2` and `Llama` share their cache, `forward(ids, cache)` and `generate` (`Generative`). `Llama` is a `Module` named as Hugging Face's file is (`model.embed_tokens`, `model.layers.0.self_attn.q_proj`, `model.norm`, and `lm_head` when the head does not share the embeddings). PyTorch stores each `Linear`'s weight as `[outputs, inputs]`, so `Module#load(path, transposed: regex)` loads the matching weights as `[inputs, outputs]`, in the layout the device reads fastest when decoding one token at a time: on `Metal` and `CUDA` a transposed view of the stored layout, on `CPU` and `BLAS` a contiguous copy (`Device#prefers_transposed_weights?`). The bits are the same either way. `to(device)` copies each weight contiguous, so load a model onto the device it will run on rather than moving it there.

**Serving a model.** `Serve::Engine` loads a model with its tokeniser and end tokens, and answers completions and chats one at a time, in the model's own chat template, yielding whole characters as they are written. An app puts its own interface in front of it, as `apps/server` does with HTTP:

```crystal
require "tensomite/serve"

engine = Serve::Engine.load("models/smollm2-135m-instruct")
question = [Serve::Message.new("user", "What is a tensor?")]
completion = engine.complete(Serve::Request.new("", max_tokens: 64, messages: question)) { |text| print text }
completion.finish_reason # => "stop" or "length"
```

**GGUF files.** llama.cpp's format holds a model's weights, configuration, tokeniser and chat template in one file. `Llama.load` reads one when the path ends in `.gguf`, and `BPE.from_gguf` reads its tokeniser. `scripts/fetch_smollm2_gguf.sh` downloads SmolLM2-135M-Instruct at F16, Q8_0 and Q4_0. F32, F16 and BF16 tensors load in the dtype asked for, `F32` by default, and quantised tensors in their block formats (below), which `Llama` runs as they are.

```crystal
file = GGUF.open("models/smollm2-135m-instruct-gguf/SmolLM2-135M-Instruct-f16.gguf")
model = Llama.load(file, BLAS.default)
bpe = BPE.from_gguf(file)
file.metadata["llama.attention.head_count_kv"].as_i   # => 3
```

The file's metadata names its architecture and how its tokeniser splits text, and both must be ones tensomite implements; anything else raises, rather than load and answer wrongly:

Metadata              |Accepted                                                  
----------------------|----------------------------------------------------------
`general.architecture`|`llama`, `mistral3`, `qwen3`                              
`tokenizer.ggml.pre`  |`gpt2`, `default`, `smollm`, `tekken`, `qwen2`, `inkling2`

**Ministral 3** is a `mistral3` model with the `tekken` pre-tokeniser. `scripts/fetch_ministral_gguf.sh` downloads the 3B Instruct model at Q8_0 (3.7 GB). Its prompts begin with `<s>` and put the user's words between `[INST]` and `[/INST]`, which `Serve::Engine` does for a chat:

```crystal
file = GGUF.open("models/ministral-3-3b-instruct-gguf/Ministral-3-3B-Instruct-2512-Q8_0.gguf")
model, bpe = Llama.load(file, BLAS.default), BPE.from_gguf(file)
prompt = bpe.encode("<s>[INST]What is the capital of France? Answer in one sentence.[/INST]")
bpe.decode(model.generate(prompt, 20, stop: [bpe.specials["</s>"]]))   # => "The capital of France is **Paris**.</s>"

require "tensomite/serve"
engine = Serve::Engine.load("models/ministral-3-3b-instruct-gguf/Ministral-3-3B-Instruct-2512-Q8_0.gguf", device: BLAS.default)
question = [Serve::Message.new("user", "What is the capital of France?")]
engine.complete(Serve::Request.new("", max_tokens: 64, temperature: 0.1, messages: question)) { |text| print text }
```

A chat without a system message gets the one the model publishes, about 550 tokens long, with today's and yesterday's dates filled in; `engine.system = nil` leaves it out. Mistral recommends a temperature of 0.1 or less for everyday use.

**Qwen3** normalises each attention head's queries and keys (`Llama::Config#qk_norm`), and composes accented characters before splitting text. `scripts/fetch_qwen3_gguf.sh` downloads the 4B model at Q8_0 (4.3 GB), and `scripts/fetch_qwen3.sh` its `BF16` weights in three shards (8 GB); both take the name of another size, such as `Qwen3-0.6B`. `Serve::Engine` loads shards in `F32`, 16 GB for the 4B, so the GGUF file suits it better:

```crystal
engine = Serve::Engine.load("models/qwen3-4b-gguf/Qwen3-4B-Q8_0.gguf", device: BLAS.default)
question = [Serve::Message.new("user", "What is 12 + 345?")]
engine.complete(Serve::Request.new("", max_tokens: 2048, temperature: 0.6, top_k: 20, top_p: 0.95, messages: question))
engine.complete(Serve::Request.new("", max_tokens: 64, temperature: 0.7, top_k: 20, top_p: 0.8, messages: question, thinking: false))
```

It thinks before it answers: the text starts with `<think>`, and the answer follows `</think>`, often hundreds of tokens later, so allow for them in `max_tokens`. With `thinking: false` it answers at once. Pass its replies back whole in the next request; the template leaves out the thoughts of earlier turns. The sampling settings above are those Qwen recommends for each mode; it advises against greedy decoding while thinking, which can repeat itself without end.

**Gemma 4** is a model of its own, `Gemma`, used as `Llama` is. `scripts/fetch_gemma4_gguf.sh` downloads the 12B Instruct model at Q4_0 (7.2 GB); `Gemma.load` also reads a Hugging Face directory, leaving out its vision and audio parts. `Serve::Engine` loads either:

```crystal
engine = Serve::Engine.load("models/gemma-4-12b-it-gguf/gemma-4-12B-it-Q4_0.gguf", device: BLAS.default)
question = [Serve::Message.new("user", "What is 12 + 345?")]
engine.complete(Serve::Request.new("", max_tokens: 64, top_k: 64, top_p: 0.95, messages: question))
engine.complete(Serve::Request.new("", max_tokens: 2048, top_k: 64, top_p: 0.95, messages: question, thinking: true))
```

It answers at once unless told to think, the reverse of Qwen3: leave out `thinking:` and each model does as its own template has it (Decision EU). With `thinking: true` the text starts with `<|channel>thought`, and the answer follows `<channel|>`. Pass replies back whole; the template leaves out all earlier thoughts. The sampling settings are those Google publishes with the model, and the engine never writes the tokens the model's files say to suppress.

In 40 of its 48 layers each position sees only the latest 1,024, itself among them. So `new_cache` has those layers hold little more than their window: a cache of 8,192 positions takes 1.3 GB rather than 5.6, and one of 32,768 takes 2.1 rather than 22.5. The engine makes a cache of the prompt's length and `max_tokens`. A batch cache still holds every position in every layer, 0.7 MB each.

**Muse Glimmer 1.5 30B** is another, `MuseGlimmer`, read from its GGUF file only. `scripts/fetch_muse_glimmer_gguf.sh` downloads it at Q4_K (15.7 GB), which takes 17.4 GB in memory on a GPU, as Q4_1, and about the size of the file on the CPU. `Serve::Engine` loads it:

```crystal
engine = Serve::Engine.load("models/muse-glimmer-1.5-30b-gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", device: Metal.default)
question = [Serve::Message.new("user", "What is 12 + 345?")]
engine.complete(Serve::Request.new("", max_tokens: 4096, top_k: 64, top_p: 0.95, messages: question)) { |text| print text }
engine.complete(Serve::Request.new("", max_tokens: 512, top_k: 64, top_p: 0.95, messages: question, thinking: false))
```

It thinks before it answers, at its highest strength unless told otherwise, so leave it room in `max_tokens`. `thinking: false` asks for its lowest strength, since it has no way to be told not to think: expect a short stretch of thoughts all the same. A system message that says `Reasoning strength: 32.` or `256.` picks a level between. The text holds the thoughts between `<think>` and `</think>`, then the answer. Pass replies back whole: unlike the other models, it is given its earlier thoughts again (Decision FC). The sampling settings are those Meta recommends.

Three layers in four see only the latest 2,048 positions, and a cache of 8,192 takes 0.4 GB. Always give `new_cache` a capacity: the context is 1,048,576 positions, and by default the cache holds them all.

**Going back in a cache.** `cache.rewind(length)` drops the positions from *length* on, so that a prompt which changes only near its end need not run again from the start. A layer with a window has lost its older positions, so for Gemma and Muse Glimmer ask for `whole: true`, which holds them all, at the larger sizes above:

```crystal
cache = model.new_cache(8192, whole: true)
model.forward_last(first, cache)
same = first.zip?(second).index { |a, b| a != b } || Math.min(first.size, second.size)
same = Math.min(same, second.size - 1) # leave one token to run, for its logits
cache.rewind(same)
model.forward_last(second[same..], cache)
```

Without `whole:`, `cache.rewinds?(length)` says whether the cache can still go back that far. Models without windows, such as Llama and GPT-2, always can.

**Chat templates.** `engine.template` is a `Serve::ChatTemplate`: `ChatML` for models such as SmolLM2, `Qwen3`, `Gemma`, `MuseGlimmer` or `Mistral`. Each turns messages into token ids in Crystal, checked against the published Jinja template. A model whose template is of no kind here is refused for chats rather than sent a wrong prompt. To run the model yourself, `engine.chat_ids(messages)` gives the prompt, and `engine.template.not_nil!.end_tokens` where to stop. A template with a `reader`, as Muse Glimmer's has, turns the tokens of an answer into the text to show; the engine does so itself.

It reaches 262,144 positions from an original 16,384 through YaRN, which slows the rotary pairs that turn slowest, and by scaling queries past the original context (`RotaryEmbedding::Yarn`). Give `new_cache` the capacity a chat needs, since by default it holds the whole context.

**Quantised tensors.** `DType::Q8_0`, `Q4_0`, `Q4_1` and `Q4_K` are ggml's block formats. Each run of 32 values along a row is stored as small integers sharing one `F16` scale; `Q4_1` also has an `F16` minimum. That costs 8.5, 4.5 and 5 bits a value, against 32 for `F32`. `Q4_K` packs eight such runs in a block of 256 values, their scales and minimums as 6-bit multiples of the block's own, for 4.5 bits a value. It is only read, from GGUF files: `quantize` does not make it. On a GPU a file's `Q4_K` tensors load as `Q4_1`: they keep their 4-bit values, and their scales and minimums are rounded to `F16`.

```crystal
w = Tensor.from(values, [576, 1536])   # rows of whole blocks of 32
q = w.quantize(DType::Q4_0)            # a new leaf, quantised as ggml's reference does
q.dequantize                           # F32 again, within half a step of each value
file["blk.0.attn_q.weight"].dtype      # => Q4_0, from a GGUF
```

Block tensors are leaves, and they cannot be read with `to_a`. Their only views are runs of whole rows, such as `q.slice(0, 2, 10)`. A transpose, a reshape, or a slice across a row would cut through blocks, so each raises `DTypeError`. Two ops read them:

- `x.linear(w)` is `x · wᵀ` for a weight stored `[outputs, inputs]`, as GGUF and PyTorch store it. With a quantised `w`, each row of `x` is first quantised to 8 bits a block, as ggml's CPU code does, so each output is a sum of integer dot products, one per block, times both scales. With an `F32` `w` it is `x.matmul(w.transpose)`.
- `table.gather(ids)` on a quantised table gives `F32` rows, each dequantised.

`model.quantize(DType::Q8_0)` quantises every `Linear` in a model. Add `embeddings: true` to quantise its `Embedding` tables too. A quantised `Linear` holds its weight `[outputs, inputs]`, so each output's inputs are whole blocks. Gradients do not pass through quantised weights: train at `F32`, then quantise.

```crystal
model = GPT2.load("models/gpt2/model.safetensors").quantize(DType::Q8_0)
model = Llama.load("models/smollm2-135m-instruct-gguf/SmolLM2-135M-Instruct-Q4_0.gguf")
```

To keep a quantised model, save it to a path ending in `.gguf`: the weights stay in their block formats, so at `Q8_0` the file is about a quarter the size of the `F32` one, and at `Q4_0` about a seventh. Load it into a model built at `F32`, and each quantised weight takes its place as it was saved, with the same logits, bit for bit. The names are tensomite's own, as in a safetensors file; llama.cpp's loader expects its own names and metadata, so it cannot read these files. `GGUF.write(path, {"name" => tensor, ...}, metadata)` writes tensors directly.

```crystal
model.quantize(DType::Q8_0, embeddings: true).save("package/model.gguf", {"source" => "run 42"})
model = Llama.new(config, Builder.new).load("package/model.gguf")
```

A GPT-2 has its own pair, which keeps its attention heads in the file's metadata, so nothing else is needed to read it back: `model.save_gguf(path)` and `GPT2.load(path)`. `apps/finetune --quantize Q8_0` exports one beside the safetensors weights, and `apps/server` serves it; with `Q4_0` or `Q4_1` its embeddings stay at `Q8_0`, since GPT-2's token table is also its output head.

`bench/perplexity.cr` measures what quantisation costs. With `--reference`, it also reports the KL divergence of the quantised model's predictions from the unquantised model's. That is the better measure: on a text a model is too sure of, noise that softens its predictions lowers perplexity. Quantised GPT-2 scores *better* than F32 on Shakespeare for that reason. Some results, from 16 windows of 128 tokens of Shakespeare:

Model                                      |Perplexity|KL from F32, nats/token
-------------------------------------------|----------|-----------------------
SmolLM2 at F32                             |60.7      |0                      
SmolLM2 at Q8_0                            |61.0      |0.005                  
SmolLM2 at Q4_0, llama.cpp's file          |68.0      |0.154                  
GPT-2 at F32                               |139.4     |0                      
GPT-2, matrices at Q4_0                    |126.6     |0.080                  
GPT-2, matrices at Q4_0, embeddings at Q8_0|124.3     |0.132                  

Embeddings are the most sensitive part. GPT-2's token table doubles as its output head: at Q8_0 it adds about 0.05 to the KL divergence, and at Q4_0 it sends perplexity into the thousands. So `quantize` leaves embeddings alone unless asked, as llama.cpp keeps them at 8 bits or more.

**Speed on the CPU.** On `CPU` and `BLAS`, a quantised product shares its outputs among all the machine's cores, with the same bits however many there are. `TENSOMITE_THREADS` sets the number of threads, and 1 runs on the calling thread alone. Building with `--mcpu=native` lets the compiler use the CPU's 8-bit dot-product instructions, for about 11–13% more on Apple Silicon and the GB10, but the program may then not run on an older CPU of the same architecture; `ops bn` and `ops run-native` build that way (see `DEVELOPMENT.md`). SmolLM2-1.7B at Q4_0 decodes in about 7 ms a token on an M5 Pro, portably, and 6.4 natively.

llama.cpp's converter reorders each head's query and key rows, so that its rotary embeddings rotate adjacent features, `(2i, 2i + 1)`. `Llama.load` reorders them back to Hugging Face's halves, `(i, i + width/2)`, so a GGUF at F32 gives exactly the logits of the safetensors model it came from.

## Errors

Error           |When                        |For example                                                             
----------------|----------------------------|------------------------------------------------------------------------
`ShapeError`    |when you write the operation|`a + Tensor.zeros([4])`: "shapes [2, 3] and [4] cannot be broadcast"    
`DTypeError`    |when you write the operation|`a.to_a(Int32)` on an `F32` tensor: "cannot read F32 tensor as Int32"   
`ExecutionError`|when the graph runs         |a `gather` index past the table's end: "index 3 out of range for 1 rows"
`DeviceError`   |when a device is used       |`Metal.default` on a machine without a GPU                              

All of them are subclasses of `Tensomite::Error`.

## Current limits

- **16-bit models are slow on the CPU:** there, each `BF16` or `F16` product widens its weights to `F32` first, so a 16-bit model decodes several times slower than in `F32`; on CUDA and Metal it reads half the bytes. Quantised weights stay in their block formats, but only `linear` and `gather` read them, gradients do not pass through them, and a model holding them computes in `F32`.
- **Numbers go on the right** of an operator: `x * 2` works, `2 * x` does not.
- **One device per operation.** Move tensors with `to` first.
- **A tensor holds at most 2³¹ − 1 elements,** 8 GiB in `F32`, because element counts are `Int32`. Safetensors and GGUF files load and save tensors of any byte size within that, quantised ones included. `Tensor#bytes` returns `Bytes`, which stop at 2 GiB; `Tensor#memory` copies a tensor of any size into `Memory`, a pointer and a 64-bit size.
