# Q-GM: How can rounding small gradients to zero cause an error above 100%?

*[Training in 16 bits](README.md#training-in-16-bits) · previous: [Q-GL](q-gl-what-a-master-copy-saves.md) · next: [Q-GN](q-gn-a-scale-that-leaves-no-trace.md)*

## The question

Without loss scaling, GPT-2 small's `F16` gradients were off by 111% in relative error, and 16% of their elements were 0. If underflow turned every element to 0, the error would be exactly 100%. Where does the rest come from?

> **Hint:** a gradient is a sum of many terms. What happens to a sum when only some of its terms vanish?

<details>
<summary><strong>Answer</strong></summary>

### In short

Losing a whole answer costs 100%; losing part of a sum can cost more. A gradient adds positive and negative terms that largely cancel. Rounding removes the small ones and keeps the large ones, so what is left no longer cancels, and the result can overshoot or change sign. Each layer's error then feeds the layer before it in the backward pass.

### An analogy

A household's accounts. Lose the entire ledger and you know nothing: a balance of 0 is wrong by 100%. Lose only the small receipts for income and keep the one large bill, and the books show a debt several times the real one.

### Worked example

`F16`'s smallest step near 0 is `u = 2⁻²⁴`, about 5.96e-8. Three terms, in units of `u`, are added after each is rounded:

Term |Exact|Unscaled `F16`|Scaled by 1,024, then divided back
-----|-----|--------------|----------------------------------
1    |0.4  |0             |0.4004                            
2    |0.4  |0             |0.4004                            
3    |−1.0 |−1.0          |−1.0                              
Sum  |−0.2 |−1.0          |−0.1992                           
Error|none |400%          |0.4%                              

GPT-2 small's gradients, against `F32`'s:

Dtype and scale |Elements at 0|Relative error
----------------|-------------|--------------
`F16`, unscaled |16%          |111%          
`F16`, × 1,024  |0.6%         |0.7%          
`BF16`, unscaled|0.5%         |4.1%          

`F32` itself has 0.5% zeros, so `BF16` loses none to underflow: it has `F32`'s range and fewer digits. At a scale of 65,536 `F16` overflowed instead.

```mermaid
flowchart LR
    terms["terms: 0.4, 0.4, −1.0"] --> exact["exact sum: −0.2"]
    terms --> round["small terms round to 0"]
    round --> wrong["sum: −1.0, off by 400%"]
    terms --> scale["scale by 1,024 first"]
    scale --> right["sum: −0.199, off by 0.4%"]
    style wrong stroke:#e03131,stroke-width:3px
    style right stroke:#2f9e44,stroke-width:3px
```

### Where it shows up in tensomite

`Optimizer#step(loss)` scales the loss when any param is `F16`, starting at `LOSS_SCALE`, 32,768. It halves the scale after a step whose gradients are not finite, and doubles it after 2,000 finite steps in a row.

</details>

## See also

- [Q-GN](q-gn-a-scale-that-leaves-no-trace.md): why the scaling itself costs no accuracy.
- [Q-BX](q-bx-scaling-by-a-power-of-two.md): scaling by a power of two, in quantised weights.
