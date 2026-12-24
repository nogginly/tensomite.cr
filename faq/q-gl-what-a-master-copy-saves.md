# Q-GL: What does 16-bit training save, if every weight keeps a 32-bit master copy?

*[Training in 16 bits](README.md#training-in-16-bits) · first in the theme · next: [Q-GM](q-gm-an-error-above-100-percent.md)*

## The question

A `BF16` weight trains with an `F32` master copy, 4 bytes on top of its own 2. Why is that cheaper than training the `F32` weight directly?

> **Hint:** count every byte kept per parameter, then look for what is not kept per parameter.

<details>
<summary><strong>Answer</strong></summary>

### In short

On the weights it isn't cheaper. Per parameter, `BF16` keeps a weight (2 bytes), a gradient (2), a master copy (4) and AdamW's `m` and `v` (8): 16 bytes, exactly what `F32` keeps. The saving is elsewhere. Activations, which grow with the batch and the context rather than the parameter count, take half the room, and so do the bytes each matrix product reads. The question's premise holds only for them.

### An analogy

A film shot on small sensors but archived at full resolution. The archive costs what it always did; what shrinks is everything carried around the set.

### Worked example

Bytes per parameter|`F32`|`BF16`
-------------------|-----|------
Weight             |4    |2     
Gradient           |4    |2     
Master copy        |none |4     
AdamW `m` and `v`  |8    |8     
Total              |16   |16    

For GPT-2 small's 124.4M parameters that is 1.99 GB either way. The peak over a training step at batch 8, context 256, is still lower: 4.17 GB against 4.65 on the GB10, and 4.17 against 4.75 on the M5 Pro, measured before the fused cross-entropy. These peaks include dead tensors and have moved by up to 0.4 GB from one version to the next, so take the saving as rough ([Q-GT](q-gt-one-peak-two-live-sizes.md) says why).

```mermaid
flowchart LR
    step["a training step's memory"] --> per["per parameter: 16 B in either dtype"]
    step --> act["activations: grow with batch × context"]
    act --> half["half the bytes in 16 bits"]
    style half stroke:#1971c2,stroke-width:3px
```

### Where it shows up in tensomite

`Optimizer#master` in `src/tensomite/optim.cr` takes the copy, and `#state` saves it as `"master.0"` and so on. Decision EM records why the copy is needed: an update smaller than a 16-bit weight's spacing would round away.

</details>

## See also

- [Q-BB](q-bb-memory-of-a-training-step.md): the same count for `F32` alone.
- [Q-GR](q-gr-gradients-counted-once.md): why the gradients are left out when measuring a step's growth.
