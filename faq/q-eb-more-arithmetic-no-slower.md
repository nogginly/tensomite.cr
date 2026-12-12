# Q-EB: Why might more arithmetic be no slower?

*[Band attention for training](README.md#band-attention-for-training) · previous: [Q-DZ](q-dz-what-a-window-counts.md) · next: [Q-ES](q-es-the-forward-that-wins.md)*

## The question

Under a causal mask the band ops do about 7 units of arithmetic against the composite's 6. Why might they still be no slower on a GPU, and faster at 2,048 positions?

> **Hint:** what does the composite do between its matmuls, besides arithmetic?

<details>
<summary><strong>Answer</strong></summary>

### In short

The composite moves its scores through memory several times. It writes the `[T, T]` scores, softmax reads them and writes the weights, and the second matmul reads those; the backward pass does the same with the weights' and scores' gradients. At 2,048 positions those arrays are 268 MB a layer each, so the traffic is gigabytes a step. The band ops keep each tile of scores on chip, so they pay in arithmetic what the composite pays in traffic. The composite also computes the whole square, masked half included, where the band ops skip tiles above the diagonal.

That was the prediction. Measured, it held for the forward pass on the GB10, which beat the composite, and failed for the backward pass, whose kernels were 2.5 times slower on the GB10 and 27 times on the M5 Pro before tuning. Arithmetic and traffic were not the whole story: how well a kernel uses the GPU counts as well.

### An analogy

Doing a long sum on scrap paper on your desk, against copying each line to a filing cabinet and back. More pencil work can still be quicker than the walking.

### Worked example

One layer, batch 4, 4 heads, 2,048 positions, in units of one `q · kᵀ` over the whole square:

Form     |Arithmetic, causal|Arrays of `[T, T]` written and read                               
---------|------------------|------------------------------------------------------------------
Composite|6                 |scores, weights, their gradients: about 268 MB each, several trips
Band ops |7                 |none; a few numbers per row                                       

Measured at 2,048 positions before tuning, ms:

Device|Band forward|Composite forward|Band backward|Composite backward
------|------------|-----------------|-------------|------------------
GB10  |10.3        |11.1             |27.3         |11.1              
M5 Pro|35.5        |23.4             |141.1        |5.2               

```mermaid
flowchart LR
    subgraph composite["Composite"]
        m1["q · kᵀ"] -->|"write 268 MB"| s["scores"]
        s -->|"read, write"| w["weights"]
        w -->|"read"| m2["weights · v"]
    end
    subgraph band["Band ops"]
        t["tile of scores on chip"] --> o["output"]
    end
    style s stroke:#d9480f,stroke-width:3px
    style w stroke:#d9480f,stroke-width:3px
    style t stroke:#2b8a3e,stroke-width:3px
```

### Where it shows up in tensomite

`bench/band_attention.cr` times both forms of one layer's attention; Decision EJ records the cost table and the measurements.

</details>

## See also

- [Q-CA](q-ca-scores-that-stay-on-chip.md): the same saving in decoding's fused attention.
- [Q-ES](q-es-the-forward-that-wins.md): why the band's forward pass won on the GB10.
