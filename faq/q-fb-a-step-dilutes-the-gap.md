# Q-FB: Why is the step's slowdown smaller than attention's?

*[Band attention for training](README.md#band-attention-for-training) · previous: [Q-FA](q-fa-the-window-where-they-meet.md) · next: [Q-EK](q-ek-per-call-or-per-device.md)*

## The question

On the M5 Pro the band makes attention 3.5 times as slow, yet the whole training step only 2.1 times as slow. Why the difference?

> **Hint:** what else does a step spend its time on, and does the band change it?

<details>
<summary><strong>Answer</strong></summary>

### In short

Because attention is only part of a step. The rest, the projections, the MLP, layer norms, the loss and the optimizer, is the same under either form. At 2,048 positions the composite's attention takes about 126 ms of a 284 ms step, four layers at 31.5; the other 158 ms stay as they are. With band attention the four layers take about 444 ms, giving a predicted step of 602 ms; measured, 592. The same arithmetic on the GB10 predicts 242 ms against 230 measured.

### An analogy

A commute of a 20-minute drive and a 20-minute walk. If the drive takes three times as long, the commute takes twice as long, not three times.

### Worked example

GPT-2 of 4 layers, width 256, batch 4, 2,048 positions, M5 Pro:

                    |Composite        |Band              
--------------------|-----------------|------------------
Attention, 4 layers |4 × 31.5 = 126 ms|4 × 111.1 = 444 ms
The rest of the step|158 ms           |158 ms            
Predicted step      |284 ms           |602 ms            
Measured step       |284.2 ms         |591.6 ms          

```mermaid
flowchart LR
    s["a step"] --> a["attention: 3.5 times as slow"]
    s --> r["everything else: unchanged"]
    a --> t["step: 2.1 times as slow"]
    r --> t
    style a stroke:#d9480f,stroke-width:3px
    style r stroke:#2b8a3e,stroke-width:3px
```

### Where it shows up in tensomite

`bench/attention.cr` times whole steps, with `--band` for the band; `bench/band_attention.cr --profile T` times attention's ops alone.

</details>

## See also

- [Q-AY](q-ay-same-kernel-different-share.md): the same kernel's different share of a step on each GPU.
