# Q-GQ: 0.8 GB of tensors went, and the peak fell 0.11 GB. Where is the peak now?

*[Cross-entropy and peak memory](README.md#cross-entropy-and-peak-memory) · previous: [Q-GP](q-gp-recomputing-against-reading-back.md) · next: [Q-GR](q-gr-gradients-counted-once.md)*

## The question

The fused cross-entropy no longer stores two buffers of 412 MB, yet a step's growth in memory on `BLAS` fell only from 2.76 to 2.65 GB. What does that say about where in the step the peak sits?

> **Hint:** the peak is the highest of many moments, not their sum.

<details>
<summary><strong>Answer</strong></summary>

### In short

It has moved. A peak is a maximum over time, so lowering the highest moment helps only until the next highest takes over. The two buffers did leave the moment around cross-entropy; some other moment, only 0.11 GB lower, now sets the figure. Removing more from cross-entropy would gain nothing. The measurement does not say which moment it is.

### An analogy

A mountain range. Take 800 metres off the tallest summit and the highest point of the range drops by only 110, because its neighbour was nearly as tall. Further digging at the first summit lowers nothing.

### Worked example

The 2.76 and 2.65 GB are measured. The before figure at cross-entropy is assumed to have been the peak, and the after figure is that less the two buffers:

Moment in the step  |Before |After        
--------------------|-------|-------------
Around cross-entropy|2.76 GB|about 1.94 GB
Some other moment   |2.65 GB|2.65 GB      
Peak, the larger    |2.76 GB|2.65 GB      

One candidate is the optimizer's update, which must hold the new weights, `m` and `v`, 1.49 GB for GPT-2 small, beside the old ones. That is a guess; finding out means recording the live bytes as each op runs.

```mermaid
flowchart LR
    ce["cross-entropy: 2.76 → 1.94 GB"] --> max["peak = the larger"]
    other["another moment: 2.65 GB"] --> max
    max --> now["2.65 GB"]
    style other stroke:#1971c2,stroke-width:3px
    style now stroke:#1971c2,stroke-width:3px
```

### Where it shows up in tensomite

`Device#peak_live_bytes` keeps one number, the high-water mark since `#reset_peak`, so it says how high and not when.

</details>

## See also

- [Q-GP](q-gp-recomputing-against-reading-back.md): the change that removed the buffers.
- [Q-FC](q-fc-a-2000-fold-gap-that-isnt.md): the same limit, for time instead of memory.
