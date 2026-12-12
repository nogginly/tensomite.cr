# Q-DZ: What does `window: W` count?

*[Band attention for training](README.md#band-attention-for-training) · previous: [Q-EA](q-ea-same-seed-two-forms.md) · next: [Q-EB](q-eb-more-arithmetic-no-slower.md)*

## The question

`Tensor.attention(q, k, v, scale:, causal: true, window: W)` limits how far back each query looks. Should `W` count the keys a query sees, itself included, or the positions before it?

> **Hint:** what number does the code being ported already pass?

<details>
<summary><strong>Answer</strong></summary>

### In short

The positions before it. A query at position `p` sees keys `p − W` through `p`, which is `W + 1` keys. That is FlashAttention's `window_size=(W, 0)`, which autoresearch's `train.py` passes, so a port passes the number its source passes. Counting `W` keys, itself included, reads more naturally, but it would put an off-by-one into every port.

### An analogy

A ticket valid for "two stops back" on a train line covers your own stop as well: three platforms in all.

### Worked example

`causal_mask(3, 3, window: 1)`, where `0` is seen and `-∞` is hidden:

Query|Key 0|Key 1|Key 2|Keys seen
-----|-----|-----|-----|---------
0    |0    |-∞   |-∞   |1        
1    |0    |0    |-∞   |2        
2    |-∞   |0    |0    |2        

With `window: 2`, position 5 sees positions 3, 4 and 5.

```mermaid
flowchart LR
    k3["key 3"] --> q5["query 5"]
    k4["key 4"] --> q5
    k5["key 5"] --> q5
    k2["key 2"] -. "outside window 2" .-> q5
    style q5 stroke:#1971c2,stroke-width:3px
    style k2 stroke:#d9480f,stroke-width:3px
```

### Where it shows up in tensomite

`AttentionBand.new(length, window)`, `Tensor.causal_mask(rows, positions, window:)` and `Tensor.attention(..., causal: true, window:)`, which agree on the same set of keys; Decision EJ.

</details>

## See also

- [Q-FA](q-fa-the-window-where-they-meet.md): the window at which the band becomes the faster form.
