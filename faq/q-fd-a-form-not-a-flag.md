# Q-FD: Why `form: :flash` rather than `exact: false`?

*[Flash attention for training](README.md#flash-attention-for-training) · first in the theme · next: [Q-FE](q-fe-within-rounding-and-the-same-every-run.md)*

## The question

FlashAttention-2 needed a switch on `Tensor.attention`. The shortest is a boolean, `exact: false`. Why reuse `AttentionForm` and write `form: :flash` instead?

> **Hint:** how many words would the API then have for "which way attention is computed"?

<details>
<summary><strong>Answer</strong></summary>

### In short

`AttentionForm` already named the choice: the models' `attention_form` took `:composite` or `:band`. A boolean would add a second word for the same idea and leave combinations that mean nothing, such as `exact: false` with `attention_form: :composite`. One enum with three values keeps one word, one place to read it, and room for a fourth form. Leaving `form` out keeps today's behaviour, and a form without `causal: true` raises, since the band and flash only exist for causal attention.

### An analogy

A gearbox with one lever against two. One lever with marked positions can't be in two gears at once; a lever for "fast" beside a lever for "which gear" can be set to a pair that the gearbox doesn't have.

### Worked example

Call                                                  |Result
------------------------------------------------------|----------------------------------------------
`Tensor.attention(q, k, v, scale: s, causal: true)`   |the band, where the device fuses it
`... causal: true, form: :flash`                      |`FlashAttention`, where the device fuses it
`... causal: true, form: :composite`                  |the mask composite, always
`... form: :flash` without `causal`                   |`ArgumentError`: "a form needs causal attention"

The same value rides on `AttentionBand#form`, so a model sets it once and every attention module passes it down.

```mermaid
flowchart LR
    f["AttentionForm"] --> c["Composite"]
    f --> b["Band"]
    f --> fl["Flash"]
    style f stroke:#1971c2,stroke-width:3px
```

### Where it shows up in tensomite

`AttentionForm` in `src/tensomite/builder.cr`, `Tensor.attention`'s `form:` in `tensor/composite.cr`, and Decision EK.

</details>

## See also

- [Q-EK](q-ek-per-call-or-per-device.md): why the choice is per call and per model, not per device.
