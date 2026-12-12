# Q-FC: Why doesn't a 2,000-fold saving make the backward pass 2,000 times faster?

*[Flash attention for training](README.md#flash-attention-for-training) · previous: [Q-FI](q-fi-the-two-columns-that-replace-two-sweeps.md) · next: [Q-FF](q-ff-every-device-even-blas.md)*

## The question

The band's row gradient takes about 131,000 multiply-adds a row at 2,048 positions; FlashAttention-2's `g · o` takes 64. Why is flash's whole forward and backward pass only about 30% faster than the band's, not 2,000 times?

> **Hint:** how much of the band's time was the row gradient in the first place?

<details>
<summary><strong>Answer</strong></summary>

### In short

Because the row gradient was a small slice of the whole. Shrinking one part, however much, saves at most that part's time; the rest of the pass is untouched. That is Amdahl's law. `BandRowGrad` was 5.8 ms of the band's 35.0 on the GB10, and `BandStats`, which flash also removes, another 5.8. The two gradient ops that remain, `BandQueryGrad` and `BandKeyValueGrad`, take 19.7 ms and sweep every key either way.

### An analogy

Taking the lift instead of the stairs for the last floor of a long commute. That floor gets 50 times faster; the journey, a few minutes shorter.

### Worked example

`bench/band_attention.cr --profile 2048` on the GB10, `[4, 4, 2048, 64]`:

Op                |band, ms|flash, ms
------------------|--------|---------
`BandStats`       |5.8     |—
`BandAttention`   |4.4     |—
`FlashAttention`  |—       |4.5
`BandRowGrad`     |5.8     |—
`Σ g · o`         |—       |0.2
`BandQueryGrad`   |7.6     |7.6
`BandKeyValueGrad`|11.3    |12.1
copies and views  |0.2     |0.2
Total             |35.0    |24.5

The 2,000-fold saving turned 5.8 ms into 0.2. What's left is mostly the two ops that remain.

```mermaid
flowchart LR
    band["band: 35.0 ms"] --> flash["flash: 24.5 ms"]
    flash --> rest["of which 19.7 ms: the two gradient ops"]
    style rest stroke:#c92a2a,stroke-width:3px
```

### Where it shows up in tensomite

The flash bullet in `HANDOFF.md`, and Q-FJ's choices: only the two remaining gradient ops are worth attacking now.

</details>

## See also

- [Q-FB](q-fb-a-step-dilutes-the-gap.md): the same arithmetic one level up, from attention to a whole step.
- [Q-EX](q-ex-fewer-passes-not-faster-ones.md): why removing passes beats speeding them up.
