# Q-FH: Why does `BLAS` fall back from flash after all?

*[Flash attention for training](README.md#flash-attention-for-training) · previous: [Q-FF](q-ff-every-device-even-blas.md) · next: [Q-FK](q-fk-two-runs-that-drift-apart.md)*

## The question

Flash on `BLAS` was correct and used half the memory of the composite. Why was it switched off there?

> **Hint:** what does `BLAS`'s composite run its products on, and what does flash's host kernel run on?

<details>
<summary><strong>Answer</strong></summary>

### In short

It was about 40 times slower. The host flash kernel is plain loops in Crystal, a row at a time on one thread; on `BLAS` the composite's products run on Accelerate's or OpenBLAS's tuned, vectorised, multi-threaded `sgemm`. Saving memory at that price helps almost no one, and anyone who needs the memory saving at that cost can still use the plain `CPU`. So `BLAS` now says no to flash, and `form: :flash` there falls back to the composite. On the plain `CPU`, flash stays: it is the fastest form there.

### An analogy

A bicycle against a bus for a commuter. The bicycle needs a sliver of the parking; the bus is 40 times faster on the motorway. Where there is a motorway, take the bus.

### Worked example

`bench/band_attention.cr`, forward and backward of `[4, 4, T, 64]`:

Device|T  |flash               |composite
------|---|--------------------|-------------------
`BLAS`|128|174 ms              |5.1 ms
`BLAS`|512|2,613 ms, 127 MB    |64 ms, 254 MB
`CPU` |512|2,352 ms            |2,551 ms

On the plain `CPU`, the composite's products are plain loops too, so flash's fewer sweeps win.

```mermaid
flowchart LR
    ask["form: :flash"] --> q{"device fuses flash?"}
    q -- "CPU, CUDA, Metal" --> f["FlashAttention"]
    q -- "BLAS" --> c["composite"]
    style c stroke:#1971c2,stroke-width:3px
```

### Where it shows up in tensomite

`BLAS#fuses_flash_attention?`, which returns false, and the "falls back to the composite on BLAS" spec in `spec/flash_attention_spec.cr`.

</details>

## See also

- [Q-FF](q-ff-every-device-even-blas.md): why it could run there at all.
- [Q-ER](q-er-why-the-band-is-opt-in.md): the same test, memory against time, for the band.
