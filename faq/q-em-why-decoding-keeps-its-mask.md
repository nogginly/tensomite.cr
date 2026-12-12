# Q-EM: Why does decoding keep its mask?

*[Band attention for training](README.md#band-attention-for-training) · previous: [Q-ES](q-es-the-forward-that-wins.md) · next: [Q-ER](q-er-why-the-band-is-opt-in.md)*

## The question

Training now passes a band where it passed a mask. Why can't decoding and prefill drop their masks the same way, and what would it cost if they did?

> **Hint:** what does decoding keep for a backward pass, and what do a batch's rows have in common?

<details>
<summary><strong>Answer</strong></summary>

### In short

Decoding gains nothing from a band and would lose speed. A band saves the attention weights a backward pass would need, and decoding has no backward pass. Its mask is small, one row per new token, and the fused decode op (`Op::Attention`) already keeps scores on chip for up to 8 rows a head and 4,096 positions. A band would replace that one sweep with three, the price of keeping the composite's bits. A batch's rows also differ in start and length, which a mask or the ragged op's table describes and a band, one length and one window, cannot.

### An analogy

A road atlas against a sat-nav's turn-by-turn route. For a cross-country drive the atlas is too heavy to carry, so you want the route. For a trip to the corner shop you know already, it costs nothing either way.

### Worked example

SmolLM2-sized decoding, one new token against 1,000 cached positions:

                           |Mask with the decode op|Band ops       
---------------------------|-----------------------|---------------
Mask size                  |1 × 1,000 floats, 4 KB |none           
Sweeps over the cache      |1, scores on chip      |3              
Weights kept for backward  |none                   |none           
Rows with different lengths|described              |not describable

```mermaid
flowchart LR
    train["training forward"] -->|"T × T weights kept"| bandn["band: saves GBs"]
    decode["decoding a token"] -->|"nothing kept"| mask["mask: tiny, 1 sweep"]
    style bandn stroke:#2b8a3e,stroke-width:3px
    style mask stroke:#2b8a3e,stroke-width:3px
```

### Where it shows up in tensomite

`GPT2#forward` and `Llama#forward` pass an `AttentionBand` only without a cache and under `AttentionForm::Band`; cached paths keep their masks, so the decode op and the ragged op serve them.

</details>

## See also

- [Q-CA](q-ca-scores-that-stay-on-chip.md): why the decode op keeps scores on chip.
- [Q-DD](q-dd-a-ragged-attention-kernel.md): why rows of different lengths need a table.
