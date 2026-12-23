# Q-GT: If two dtypes show the same peak, do they need the same memory?

*[Cross-entropy and peak memory](README.md#cross-entropy-and-peak-memory) · previous: [Q-GS](q-gs-what-a-skipped-step-holds.md) · last in the theme*

## The question

The bench's peak includes dead tensors: ones no longer used that the garbage collector has not yet freed. Why can two dtypes with the same peak still need different amounts of live memory?

> **Hint:** the peak is a sum of two parts. Which one does the program decide, and which the collector?

<details>
<summary><strong>Answer</strong></summary>

### In short

Because the peak adds what the step needs to what the collector has not yet cleared, and only the sum is reported. One dtype could need less and carry more garbage. The second part depends on when the collector runs, which follows allocations on the host, not the needs of the model. Equal peaks are therefore evidence of equal needs, not proof; repeating the runs makes a coincidence less likely, but not a systematic difference in timing.

### An analogy

Two kitchens with equally full counters. One is cooking a banquet; the other a sandwich beside last night's dishes. Measuring the counter tells you how much counter to buy, not how much cooking was done.

### Worked example

Invented figures, to show the arithmetic:

Run|Live  |Dead, not yet collected|Peak reported
---|------|-----------------------|-------------
A  |3.9 GB|0.3 GB                 |4.2 GB       
B  |3.6 GB|0.6 GB                 |4.2 GB       

The measured case: `BF16` and `F16` both peaked at 4.17 GB in three runs each on the GB10. Their tensors have the same sizes, so equal needs are what one expects, and the figure agrees.

```mermaid
flowchart LR
    live["live: set by the model and batch"] --> peak["peak reported"]
    dead["dead: set by when the collector runs"] --> peak
    style dead stroke:#e03131,stroke-width:3px
```

### Where it shows up in tensomite

`bench/train_gpt2.cr` calls `GC.collect` and `Device#reset_peak` before its steps, which clears what came before them. Within a step, `Optimizer#step(loss)` releases intermediates itself rather than leave them to the collector.

</details>

## See also

- [Q-GS](q-gs-what-a-skipped-step-holds.md): garbage that every step makes.
- [Q-GQ](q-gq-a-peak-that-hardly-moved.md): what a peak can and cannot say.
