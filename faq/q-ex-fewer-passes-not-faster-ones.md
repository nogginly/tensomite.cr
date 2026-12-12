# Q-EX: Why fewer passes rather than faster ones?

*[Band attention for training](README.md#band-attention-for-training) · previous: [Q-ET](q-et-stats-against-row-gradient.md) · next: [Q-EW](q-ew-what-would-justify-a-third-turn.md)*

## The question

Merging the keys' and values' gradients into one op cost the M5 Pro about what the keys' op alone had cost: 30.0 ms against 31.5. Why does that point to fewer passes over the data, rather than faster passes, as the way to catch the composite?

> **Hint:** what does each of the band's passes redo before it does anything new?

<details>
<summary><strong>Answer</strong></summary>

### In short

Every band pass recomputes the scores it needs, and the merge shows that recomputation is most of a pass's cost on Metal: adding the values' gradients to the keys' pass cost almost nothing. So each pass removed saves about a whole pass, while making a pass faster means making the score arithmetic faster, which the kernels already spend their time on. After the merge the band still makes six passes, each recomputing scores, where the composite computes them once and pays instead to store them. Faster passes would need the GPU's matrix units, the same work FlashAttention-2 needs; fewer passes is what FlashAttention-2 is.

### An analogy

Paying for the drive to the shop, not the shopping. On Metal, the merge removed one drive and the shopping came almost free. On CUDA the drive was already cheap, so the shopping, about 3 ms, still showed.

### Worked example

One layer at 2,048 positions, ms:

Op              |M5 Pro, before|M5 Pro, merged|GB10, before|GB10, merged
----------------|--------------|--------------|------------|------------
Keys' gradient  |31.5          |30.0, both    |8.2         |11.4, both  
Values' gradient|21.5          |in the above  |5.8         |in the above
Band total      |133.9         |111.1         |37.5        |35.1        
Composite total |31.5          |31.5          |22.6        |22.9        

```mermaid
flowchart LR
    p["a band pass"] --> r["recompute scores: most of the cost on Metal"]
    p --> n["its own gradient: little extra"]
    r --> f["fewer passes: FlashAttention-2's 3 against 6"]
    style r stroke:#d9480f,stroke-width:3px
    style f stroke:#2b8a3e,stroke-width:3px
```

### Where it shows up in tensomite

`Op::BandKeyValueGrad`, which writes the keys' and values' gradients side by side for autograd to slice apart; Decision EJ records why tuning stopped there.

</details>

## See also

- [Q-EW](q-ew-what-would-justify-a-third-turn.md): what would have argued for more tuning.
- [Q-EP](q-ep-where-flashattentions-speed-comes-from.md): where FlashAttention-2's fewer passes come from.
