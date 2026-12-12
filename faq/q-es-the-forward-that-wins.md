# Q-ES: Why does a forward pass that sweeps the keys three times finish first?

*[Band attention for training](README.md#band-attention-for-training) · previous: [Q-EB](q-eb-more-arithmetic-no-slower.md) · next: [Q-EM](q-em-why-decoding-keeps-its-mask.md)*

## The question

On the GB10 the band's forward pass beat the composite's, 10.3 ms against 11.1, though it sweeps the keys three times: twice for each row's statistics and once for the output. Why would the kernel doing more passes finish first?

> **Hint:** what does the composite write to memory and read back between its steps, and how much of its square is masked?

<details>
<summary><strong>Answer</strong></summary>

### In short

Because the band's extra work stays on chip and the composite's does not. Under a causal mask the band's three sweeps cover only the keys each query can see, about half the square, so their arithmetic, four squares' worth over half the square, comes to about the composite's two full-square matmuls. The composite then also writes 268 MB of scores, reads them for softmax, writes 268 MB of weights and reads them again: about 1 GB a layer, some 4 ms at the GB10's 273 GB/s. The band writes its output and two numbers per row.

### An analogy

Three trips round a small kitchen, against one trip to a warehouse across town. The number of trips matters less than how far each one goes.

### Worked example

One layer, batch 4, 4 heads, 2,048 positions, forward pass:

                                       |Composite |Band                                                    
---------------------------------------|----------|--------------------------------------------------------
Arithmetic, in full squares of `q · kᵀ`|2         |4 over the half that is seen: about 2, plus exponentials
Memory traffic beyond inputs and output|about 1 GB|a few numbers per row                                   
Measured on the GB10                   |11.1 ms   |10.3 ms                                                 

```mermaid
flowchart TB
    subgraph composite["Composite: 2 matmuls over the full square"]
        c1["scores 268 MB"] --> c2["softmax 268 MB"] --> c3["output"]
    end
    subgraph band["Band: 3 sweeps over the half that is seen"]
        b1["max"] --> b2["sum of exponentials"] --> b3["output"]
    end
    style c1 stroke:#d9480f,stroke-width:3px
    style c2 stroke:#d9480f,stroke-width:3px
    style band stroke:#2b8a3e,stroke-width:3px
```

### Where it shows up in tensomite

`Op::BandStats` and `Op::BandAttention`, the two forward ops (Decision EJ).

</details>

## See also

- [Q-EB](q-eb-more-arithmetic-no-slower.md): the prediction this measurement tested.
