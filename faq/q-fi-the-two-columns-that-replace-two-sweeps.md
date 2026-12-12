# Q-FI: How do two extra columns save two sweeps of the keys?

*[Flash attention for training](README.md#flash-attention-for-training) · previous: [Q-FE](q-fe-within-rounding-and-the-same-every-run.md) · next: [Q-FC](q-fc-a-2000-fold-gap-that-isnt.md)*

## The question

`FlashAttention` writes `[..., rows, value width + 2]`: the output, then each row's running maximum and sum. With those two columns, the backward pass skips `BandStats` and `BandRowGrad`, two of the band's six sweeps. Why do they suffice?

> **Hint:** what does each skipped op compute, and has the forward pass already got it?

<details>
<summary><strong>Answer</strong></summary>

### In short

`BandStats` computes each row's maximum `m` and sum `ℓ = Σ exp(s − m)`, so that a backward op can rebuild any weight as `p = exp(s − m) / ℓ`. The online softmax ends holding exactly that pair, so the forward pass writes it beside the output instead of throwing it away. `BandRowGrad` computes each row's `D = Σⱼ pⱼ (g · vⱼ)`, a sweep over every key. But `Σⱼ pⱼ vⱼ` is the output row `o`, so `D = g · o`: a product and a sum over the 64 values of one row, with no keys at all.

### An analogy

A shop's till roll. Instead of recounting the day's takings from the receipts (a sweep), the cashier writes the total at the bottom as the day ends. Whoever does the books tomorrow reads one line.

### Worked example

For one row, with weights `p = [0.5, 0.5]` over two keys whose values are `v₁ = [2, 0]` and `v₂ = [0, 4]`, and an incoming gradient `g = [1, 1]`:

Route              |Computation                                   |Work
-------------------|----------------------------------------------|---------------------------
`BandRowGrad`      |`0.5 · (g·v₁) + 0.5 · (g·v₂) = 0.5·2 + 0.5·4`|a sweep over every key
`g · o`            |`o = [1, 2]`, so `1·1 + 1·2`                   |one row of the value width

Both give 3.

```mermaid
flowchart LR
    fwd["FlashAttention: o, m, ℓ"] --> stats["m, ℓ: replaces BandStats"]
    fwd --> o["o"]
    o --> d["D = Σ g · o: replaces BandRowGrad"]
    stats --> qg["BandQueryGrad"]
    d --> qg
    stats --> kvg["BandKeyValueGrad"]
    d --> kvg
    style fwd stroke:#1971c2,stroke-width:3px
```

### Where it shows up in tensomite

`flash_backward` in `src/tensomite/autograd.cr` slices the stats from the forward buffer and builds `rows = (grad * output).sum(-1)`.

</details>

## See also

- [Q-ET](q-et-stats-against-row-gradient.md): the two ops this removes.
- [Q-EV](q-ev-two-ways-to-the-row-gradient.md): why the two routes to `D` agree only in exact arithmetic.
