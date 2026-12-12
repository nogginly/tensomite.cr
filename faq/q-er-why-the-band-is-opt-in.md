# Q-ER: Why is band attention an opt-in?

*[Band attention for training](README.md#band-attention-for-training) · previous: [Q-EM](q-em-why-decoding-keeps-its-mask.md) · next: [Q-ET](q-et-stats-against-row-gradient.md)*

## The question

The band ops give the same logits and gradients as the composite, bit for bit, in a fraction of the memory. Why does the composite stay the default?

> **Hint:** what did the first measured training step cost in time?

<details>
<summary><strong>Answer</strong></summary>

### In short

Because the band was measured slower, and memory binds for only some users. At 2,048 positions it cut a step's peak from 2.68 to 1.53 GB, but at first made the step 33% slower on the GB10 and 3.2 times as slow on the M5 Pro. After two turns of tuning it is 19% slower and 2.1 times as slow. Someone whose model fits gains nothing for that price; someone whose model does not fit gains everything. So it is a setting, `attention_form: :band`, with the composite the default until the band matches its speed. As the bits are the same, switching never changes a result, only its cost.

### An analogy

A laptop's battery-saver mode: the same work gets done, more slowly, and you turn it on when the battery, not the clock, is what runs out.

### Worked example

GPT-2 of 4 layers, width 256, batch 4, 2,048 positions:

Device|Composite|Band, first|Band, after tuning|Peak GB, composite → band
------|---------|-----------|------------------|-------------------------
GB10  |193.0 ms |254.8 ms   |230.4 ms          |2.68 → 1.53              
M5 Pro|284.2 ms |909.4 ms   |591.6 ms          |2.70 → 1.55              

The options were to hold the modules back, to make the band an opt-in, or to make it the default and accept slower steps. The opt-in also spares BLAS, which has no band kernels, from building a mask in every layer.

```mermaid
flowchart TD
    q{"does the model fit in memory?"} -->|yes| c["Composite, the default: faster"]
    q -->|no| b["Band: same bits, about 43% less peak"]
    style c stroke:#2b8a3e,stroke-width:3px
    style b stroke:#1971c2,stroke-width:3px
```

### Where it shows up in tensomite

`AttentionForm` (`Composite`, `Band`) in `Builder.new(attention_form:)`, and `GPT2#attention_form` and `Llama#attention_form`; Decision EJ.

</details>

## See also

- [Q-EK](q-ek-per-call-or-per-device.md): where the choice sits.
- [Q-FB](q-fb-a-step-dilutes-the-gap.md): why the step's slowdown is smaller than attention's.
