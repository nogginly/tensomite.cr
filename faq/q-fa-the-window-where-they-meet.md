# Q-FA: At what window do the band and the composite cost the same?

*[Band attention for training](README.md#band-attention-for-training) · previous: [Q-EW](q-ew-what-would-justify-a-third-turn.md) · next: [Q-FB](q-fb-a-step-dilutes-the-gap.md)*

## The question

With a full causal mask the band costs 3.5 times the composite on the M5 Pro. With `window: 4` at 2,048 positions it is 5.4 times faster. Roughly where between them do the two cost the same?

> **Hint:** how does each form's cost change as the window narrows?

<details>
<summary><strong>Answer</strong></summary>

### In short

I think at a window of about 300 on the M5 Pro and 700 on the GB10, though neither has been measured. The composite computes the full square whatever the window, so its cost is fixed. The band computes only the keys each query sees, so its cost follows the window. Under a full causal mask a query sees 1,024 keys on average, so the band breaks even at about 1,024 ÷ 3.5 ≈ 290 keys on the M5 Pro and 1,024 ÷ 1.5 ≈ 680 on the GB10. Below a few dozen keys fixed costs take over: reading the queries, writing the outputs, tiles part-filled by the window's edge. That is why a window of 4 is 5 times faster, not the 60 times that proportion alone would give.

### An analogy

Reading a whole book to quote one paragraph, against turning straight to the page. Turning to the page always helps if the quote is short; for a long enough quote you might as well read through.

### Worked example

One layer, forward and backward, 2,048 positions:

Window       |Keys a query sees, on average|M5 Pro, band against composite
-------------|-----------------------------|------------------------------
none (causal)|1,024                        |3.5 times slower, measured    
about 290    |about 290                    |even, estimated               
4            |5                            |5.4 times faster, measured    

`crystal run --release bench/band_attention.cr -- metal 256` measures one window to check the estimate.

```mermaid
flowchart LR
    w["window narrows"] --> b["band cost falls with the keys seen"]
    w --> c["composite cost stays: full square"]
    b --> x["cross near 290 keys on Metal"]
    c --> x
    style x stroke:#1971c2,stroke-width:3px
```

### Where it shows up in tensomite

`AttentionBand.new(length, window)` and `Tensor.attention(..., causal: true, window:)`; `GUIDE.md` notes that under a narrow window the band is also the faster form.

</details>

## See also

- [Q-DZ](q-dz-what-a-window-counts.md): what the window counts.
