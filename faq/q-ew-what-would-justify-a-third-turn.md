# Q-EW: What result would justify a third tuning turn?

*[Band attention for training](README.md#band-attention-for-training) · previous: [Q-EX](q-ex-fewer-passes-not-faster-ones.md) · next: [Q-FA](q-fa-the-window-where-they-meet.md)*

## The question

Merging two backward ops saves one sweep, but the band still sweeps six times to the composite's two. Which result would argue for a third turn of tuning, rather than going straight to FlashAttention-2?

> **Hint:** is the gap in how many sweeps there are, or in how much each one costs?

<details>
<summary><strong>Answer</strong></summary>

### In short

Evidence that a sweep's cost, not their number, is the problem, and that it can be fixed without FlashAttention-2's work. Part of it showed: a band sweep on the M5 Pro costs about three times one on the GB10, where the composite's matmuls cost about twice. That gap is kernel quality. But closing it means doing the sums on the GPU's matrix units, with each thread holding a block of scores in registers, which FlashAttention-2 needs as well. So the work goes into stage 5, where it pays twice. The small fixes left, a few per cent each, would have taken the M5 Pro from about 111 to about 90 ms, still three times the composite.

### An analogy

A car slower than its rival on every lap. If the gap is in the pit stops, practise the stops; if it is the engine, the new engine planned for next season is where the money goes.

### Worked example

Cost per sweep, one layer at 2,048 positions, after turn 2:

                      |M5 Pro  |GB10   |Ratio
----------------------|--------|-------|-----
Band, about six sweeps|111.1 ms|35.1 ms|3.2  
Composite's matmuls   |21.5 ms |10.9 ms|2.0  

```mermaid
flowchart TD
    g{"where is the gap?"} -->|"number of sweeps"| fa["FlashAttention-2: 3 sweeps"]
    g -->|"cost per sweep"| k{"fix needs matrix units?"}
    k -->|yes| fa
    k -->|no| t3["turn 3"]
    style fa stroke:#2b8a3e,stroke-width:3px
```

### Where it shows up in tensomite

Decision EJ records that tuning stopped after two turns, with FlashAttention-2 as the next stage.

</details>

## See also

- [Q-EX](q-ex-fewer-passes-not-faster-ones.md): what the merge showed about a pass's cost.
