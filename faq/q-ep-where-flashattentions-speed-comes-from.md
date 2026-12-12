# Q-EP: Where would FlashAttention-2's speed come from?

*[Band attention for training](README.md#band-attention-for-training) · previous: [Q-EN](q-en-training-fast-decoding-exact.md) · next: [Q-EV](q-ev-two-ways-to-the-row-gradient.md)*

## The question

Choosing a form costs nothing: the branch is taken while the graph is built. So where would FlashAttention-2's speed-up over the band ops come from?

> **Hint:** count the sweeps over the keys each form makes, forward and backward.

<details>
<summary><strong>Answer</strong></summary>

### In short

From fewer sweeps. To keep the composite's bits the band finds each row's maximum before summing, so its forward pass sweeps the keys three times; FlashAttention-2's online softmax does it in one. The band's row gradient sweeps every key; FlashAttention-2 takes it from the output it already has, `Σ g · o` over the head width, with no sweep. Both then sweep once for the queries' gradients and once for the keys' and values'. That is three sweeps against six. Freed from a fixed order of addition, its kernels can also use the GPUs' matrix units. I estimate about 17 ms a layer on the GB10, below the composite's 23, and about 60 on the M5 Pro, still above its 31.5; neither has been measured.

### An analogy

Two ways to find the tallest person in a queue and greet everyone. One walks the queue to find the tallest, then walks it again to greet; the other greets as it goes and adjusts when a taller person appears.

### Worked example

Sweeps over the keys, one layer:

Step                      |Band (exact)|FlashAttention-2         
--------------------------|------------|-------------------------
Statistics                |2           |0, folded into the output
Output                    |1           |1                        
Row gradient              |1           |0, from `g · o`          
Queries' gradient         |1           |1                        
Keys' and values' gradient|1           |1                        
**Total**                 |**6**       |**3**                    

```mermaid
flowchart LR
    subgraph band["Band: 6 sweeps"]
        b1["max"] --> b2["sum"] --> b3["output"] --> b4["row gradient"] --> b5["dq"] --> b6["dk, dv"]
    end
    subgraph flash["FlashAttention-2: 3 sweeps"]
        f1["output, online"] --> f2["dq"] --> f3["dk, dv"]
    end
    style flash stroke:#2b8a3e,stroke-width:3px
```

### Where it shows up in tensomite

Decision EJ (b): FlashAttention-2 as a third `AttentionForm`, checked against the band ops.

</details>

## See also

- [Q-G](q-g-online-softmax.md): how an online softmax works.
- [Q-EV](q-ev-two-ways-to-the-row-gradient.md): why its row gradient rounds differently.
