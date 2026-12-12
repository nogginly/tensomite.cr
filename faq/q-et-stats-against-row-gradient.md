# Q-ET: Why can the row gradient keep pace with `BandStats`?

*[Band attention for training](README.md#band-attention-for-training) · previous: [Q-ER](q-er-why-the-band-is-opt-in.md) · next: [Q-EX](q-ex-fewer-passes-not-faster-ones.md)*

## The question

After the first tuning turn, the row-gradient kernel does one more dot product per score than the forward output kernel. Why might it still run as fast as `BandStats`?

> **Hint:** how many times does `BandStats` compute each score, and how many threads compute its exponentials?

<details>
<summary><strong>Answer</strong></summary>

### In short

`BandStats` computes each score twice, once to find the row's maximum and once to sum its exponentials, so it too does two dot products per score. Its exponentials, the costlier operation, ran on one row of threads, 16 of Metal's 256 and 32 of CUDA's 256, while the rest waited. The row gradient computes the score and `g · v` once each, with its products spread over every thread after the fix. Measured, they tied: 21.3 against 21.2 ms on the M5 Pro, 5.9 against 5.9 on the GB10.

### An analogy

Two kitchens of 16 cooks. In one, every cook chops two vegetables; in the other, the cooks chop together and then one cook in eight does all the slow stirring. The second kitchen does the same chopping and still finishes no sooner.

### Worked example

One layer at 2,048 positions, after the first tuning turn:

Op           |Dot products per score|Threads on the costly step                   |M5 Pro ms|GB10 ms
-------------|----------------------|---------------------------------------------|---------|-------
`BandStats`  |2 (two sweeps)        |one row: 16 or 32 of 256 for the exponentials|21.2     |5.9    
`BandRowGrad`|2 (score and `g · v`) |all 256 for the products                     |21.3     |5.9    

```mermaid
flowchart LR
    subgraph stats["BandStats"]
        s1["sweep 1: scores, max"] --> s2["sweep 2: scores, exp, sum on 1 row of threads"]
    end
    subgraph row["BandRowGrad"]
        r1["one sweep: scores and g · v on all threads"] --> r2["each row sums in key order"]
    end
    style s2 stroke:#d9480f,stroke-width:3px
    style r1 stroke:#2b8a3e,stroke-width:3px
```

### Where it shows up in tensomite

`band_row_products` in the CUDA and Metal kernels, which spreads the row gradient's products over every thread and then sums each row in key order, so the bits are unchanged.

</details>

## See also

- [Q-BV](q-bv-idle-threads-still-help.md): when idle threads still help.
- [Q-EX](q-ex-fewer-passes-not-faster-ones.md): why the next gain was in passes, not threads.
