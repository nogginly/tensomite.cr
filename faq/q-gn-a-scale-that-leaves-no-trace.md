# Q-GN: Why does scaling the loss by a power of two leave `F32` gradients bit-identical?

*[Training in 16 bits](README.md#training-in-16-bits) · previous: [Q-GM](q-gm-an-error-above-100-percent.md) · last in the theme*

## The question

The loss is multiplied by the scale before differentiating, and the gradients are divided by it after. The scale is always a power of two. Why are `F32` gradients then the same to the last bit as unscaled ones, as long as nothing overflows?

> **Hint:** how does a float store `x` and `1024 · x`? And what does the backward pass do to the loss's gradient: only multiply and add?

<details>
<summary><strong>Answer</strong></summary>

### In short

A float is a sign, some digits and an exponent. Multiplying by a power of two changes only the exponent, so it never rounds. The backward pass is linear in the gradient it starts from: it multiplies it by numbers from the forward pass and adds the results. Every intermediate therefore has the digits it would have had, with a shifted exponent, and rounds at the same place. Dividing at the end shifts the exponent back. Overflow breaks this, and so do values so small that they lose digits near 0.

### An analogy

Doing the accounts in pence rather than pounds, if a pound were 1,024 pence and the ledger were binary. Every entry has the same digits with the point moved, so every rounding falls in the same place.

### Worked example

A small backward pass, `(s·0.1)·0.3 + (s·0.7)·0.1`, computed in `F32` at three scales `s`, then divided by `s`:

Scale |Sum before dividing|After dividing |Same bits as unscaled
------|-------------------|---------------|---------------------
1     |`0x1.99999ap-4`    |`0x1.99999ap-4`|yes                  
32,768|`0x1.99999ap+11`   |`0x1.99999ap-4`|yes                  
3     |`0x1.333334p-2`    |`0x1.99999cp-4`|no                   

At 32,768 the digits `1.99999a` never change; only the exponent goes from −4 to 11 and back. A scale of 3 changes the digits, so the roundings fall elsewhere.

```mermaid
flowchart LR
    loss["loss"] -- "× 2¹⁵" --> scaled["same digits, exponent + 15"]
    scaled --> back["backward pass: multiply and add"]
    back --> grads["same digits, exponent + 15"]
    grads -- "÷ 2¹⁵" --> same["the unscaled bits"]
    style same stroke:#2f9e44,stroke-width:3px
```

### Where it shows up in tensomite

`LOSS_SCALE` is 32,768, and the scale only ever halves or doubles, so it stays a power of two and its reciprocal is exact too. The gradients are widened to `F32` before the division, which is what lets `F16`'s small values survive it.

</details>

## See also

- [Q-BX](q-bx-scaling-by-a-power-of-two.md): why 1/256 is exact and 1/3 is not.
- [Q-GM](q-gm-an-error-above-100-percent.md): what the scaling is for.
