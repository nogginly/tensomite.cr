# Q-EA: Would exact and FlashAttention-2 training give the same model?

*[Band attention for training](README.md#band-attention-for-training) · first in the theme · next: [Q-DZ](q-dz-what-a-window-counts.md)*

## The question

Train the same model twice from the same seed, once with attention that keeps the composite's bits and once with FlashAttention-2. Would the loss curves look the same, and would the final weights be identical? Which of the two matters for an autoresearch-style search, which keeps a change only if validation loss improves?

> **Hint:** what happens to a difference of one bit after thousands of steps, and what does a search compare between runs?

<details>
<summary><strong>Answer</strong></summary>

### In short

The curves would look the same and the weights would not be identical. FlashAttention-2 adds in a different order, so its outputs differ from the composite's in the last bit or two. Training feeds every difference back into the weights, and after thousands of steps the two runs have different weights, just as two seeds would. They still learn equally well, so their curves overlap within noise.

For a search, the curves matter for the result: either form trains as well. Identical weights matter for judging the change. With the exact form, the same code and seed give the same loss to the last bit, so any difference between two runs comes from the change being tested. With a form that rounds differently, a run's noise is part of the comparison.

### An analogy

Two cashiers totalling the same till. One sorts the notes first and counts once; the other counts as notes arrive and re-counts the pile when a bigger note turns up. Both are right to the penny, but not to the thousandth of a penny, and over a year's ledgers those thousandths make the two books differ line by line while the annual totals agree.

### Worked example

One softmax row of scores `[1, 3, 2]`:

Form              |Order of work                                                                                    |Sum of exponentials      
------------------|-------------------------------------------------------------------------------------------------|-------------------------
Composite and band|find the maximum, 3, then add `e⁻² + e⁰ + e⁻¹` in fixed chunks                                   |one rounding sequence    
FlashAttention-2  |running maximum 1, total `e⁰`; at 3, rescale the total by `e^(1−3)` and add `e⁰`; at 2, add `e⁻¹`|another rounding sequence

`e⁰ · e⁻²` is not always the same float as `e⁻²`, so the totals differ in the last bit, and so do the weights a step later.

```mermaid
flowchart LR
    seed["same seed"] --> a["exact form"]
    seed --> b["FlashAttention-2"]
    a --> wa["weights A"]
    b --> wb["weights B"]
    wa --> ca["loss curve A"]
    wb --> cb["loss curve B"]
    ca -. "overlap within noise" .- cb
    wa -. "differ after a few steps" .- wb
    style a stroke:#2b8a3e,stroke-width:3px
    style b stroke:#d9480f,stroke-width:3px
```

### Where it shows up in tensomite

Decision EJ: the band ops keep the composite's bits, and FlashAttention-2 is to come as an opt-in checked against them.

</details>

## See also

- [Q-H](q-h-tile-order.md): why tile order changes the last bits of an online softmax.
- [Q-BY](q-by-what-exactness-buys.md): what exactness buys against a few per cent of speed.
