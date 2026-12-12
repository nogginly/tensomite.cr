# Q-FF: Why could flash run on `BLAS` when the band can't?

*[Flash attention for training](README.md#flash-attention-for-training) · previous: [Q-FC](q-fc-a-2000-fold-gap-that-isnt.md) · next: [Q-FH](q-fh-why-blas-falls-back.md)*

## The question

`BLAS` never runs the band ops: `fuses_band_attention?` is false there. Yet the first plan for flash put it on every device, `BLAS` included. What changed between the two?

> **Hint:** what promise does each form make, and who sets the order of `BLAS`'s additions?

<details>
<summary><strong>Answer</strong></summary>

### In short

The band promises the composite's bits, and on `BLAS` the composite's products come from Accelerate or OpenBLAS, which add in their own order. A band op written in Crystal can't follow an order it can't see, so `BLAS` falls back to the composite. Flash promises only "within rounding", so there are no bits to follow: the host kernel that serves the CPU could serve `BLAS` as well. On the GPUs, flash runs for heads up to 128 wide, in every matmul mode, for the same reason: no mode's bits need matching.

### An analogy

Copying a house's key by hand against cutting a new lock. A copy must match the original exactly, which is hopeless if you can't see the original. A new lock only has to work.

### Worked example

Device       |Band ops               |Flash, as first planned
-------------|-----------------------|-----------------------
`CPU`        |yes                    |yes
`SimDiscrete`|yes                    |yes
`BLAS`       |no: its matmul's order |yes
CUDA, Metal  |heads up to 128        |heads up to 128, any matmul mode

The plan was sound on correctness. It was the timing that undid it for `BLAS` (Q-FH).

```mermaid
flowchart LR
    band["band: same bits"] -- "needs the matmul's order" --> no["BLAS: no"]
    flash["flash: within rounding"] -- "needs nothing" --> yes["BLAS: could"]
    style no stroke:#c92a2a,stroke-width:3px
    style yes stroke:#2b8a3e,stroke-width:3px
```

### Where it shows up in tensomite

`Device#fuses_band_attention?` and `Device#fuses_flash_attention?`, overridden in `devices/host.cr`, `blas.cr`, `cuda.cr` and `metal.cr`.

</details>

## See also

- [Q-FH](q-fh-why-blas-falls-back.md): why `BLAS` falls back after all.
- [Q-BY](q-by-what-exactness-buys.md): what the bits buy.
