# Q-EV: Why do the two row gradients agree only in exact arithmetic?

*[Band attention for training](README.md#band-attention-for-training) · previous: [Q-EP](q-ep-where-flashattentions-speed-comes-from.md) · last in the theme*

## The question

The band ops compute each row's `D = Σₖ wₖ (g · vₖ)` by sweeping every key. FlashAttention-2 computes `D = g · o` over the head width. Why are the two equal in exact arithmetic, yet different in floating point?

> **Hint:** write `o` out in full, and see which sum each form does first.

<details>
<summary><strong>Answer</strong></summary>

### In short

Because they are the same double sum, added in different orders. The output is `o = Σₖ wₖ vₖ`, so `g · o = Σ_d g_d Σₖ wₖ vₖd`, which equals `Σₖ wₖ Σ_d g_d vₖd`, the band's `Σₖ wₖ (g · vₖ)`. Exact arithmetic lets the two sums swap. Floating point rounds after each addition, so the two orders round differently. FlashAttention-2 also uses `o` as stored, already rounded once. The band keeps the composite's bits because its order is the composite's; FlashAttention-2's is far cheaper, a dot product of the head width per row instead of a sweep over every key.

### An analogy

Totalling a shop's takings by till, then adding the tills, against totalling by product line, then adding the lines. The grand total is the same in principle, but each route rounds its subtotals at different points.

### Worked example

One query, two keys, head width 2:

Form            |Order                                                        |Sums                             
----------------|-------------------------------------------------------------|---------------------------------
Band            |for each key, `g · vₖ`, then weight by `wₖ` and add over keys|inner over width, outer over keys
FlashAttention-2|`o = w₁v₁ + w₂v₂`, stored; then `g · o`                      |inner over keys, outer over width

For a row that sees 2,048 keys at width 64, the band does about 131,000 multiply-adds and FlashAttention-2 does 64, once `o` exists.

```mermaid
flowchart LR
    s["Σ over keys and width of w · g · v"] --> a["band: width first, then keys"]
    s --> b["FlashAttention-2: keys first, as o; then width"]
    a --> ra["one rounding sequence"]
    b --> rb["another, from a rounded o"]
    style a stroke:#2b8a3e,stroke-width:3px
    style b stroke:#1971c2,stroke-width:3px
```

### Where it shows up in tensomite

`Op::BandRowGrad`, which keeps the composite's order (Decision EJ).

</details>

## See also

- [Q-AT](q-at-chunk-sums.md): how chunking a sum changes its bits.
- [Q-EP](q-ep-where-flashattentions-speed-comes-from.md): the sweep this saves.
