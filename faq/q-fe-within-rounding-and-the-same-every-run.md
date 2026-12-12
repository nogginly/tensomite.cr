# Q-FE: What should a spec demand of an answer that can't match bit for bit?

*[Flash attention for training](README.md#flash-attention-for-training) · previous: [Q-FD](q-fd-a-form-not-a-flag.md) · next: [Q-FI](q-fi-the-two-columns-that-replace-two-sweeps.md)*

## The question

Every other attention form in tensomite is checked bit for bit against the composite. FlashAttention-2 rescales as it goes, so it rounds differently and can't be. What should its specs require instead?

> **Hint:** a tolerance per element fails near zero. What is a fair yardstick for an error?

<details>
<summary><strong>Answer</strong></summary>

### In short

Two things. First, within 1e-5 of each tensor's largest magnitude: `|flash − composite| ≤ 1e-5 · max|composite|`, for the output and every gradient. Rounding errors scale with the numbers being added, not with the element that ends up small, so the tensor's largest value is the fair yardstick. Second, the same bits run after run: the order of every sum is fixed, so any change between runs is a bug, not rounding. Host and GPU need not agree with each other.

### An analogy

Weighing on two good scales. You don't expect them to agree to the milligram, but each should give the same reading twice, and both should be within a gram of each other for a 10 kg sack, not for a single grain.

### Worked example

Measured on the CPU at `[4, 4, 256, 64]`, as a fraction of each tensor's largest value:

Tensor|Error
------|------
output|1.6e-7
dq    |3.2e-7
dk    |3.2e-7
dv    |1.7e-7

That is about 30 times inside the tolerance. Is the tolerance too loose to catch a real bug? Removing the output's rescale from the host kernel, a plausible slip, failed 13 of the 21 examples the spec then had.

```mermaid
flowchart LR
    run1["flash, run 1"] -- "same bits" --> run2["flash, run 2"]
    run1 -- "within 1e-5 · max" --> comp["composite"]
    style run1 stroke:#2b8a3e,stroke-width:3px
```

### Where it shows up in tensomite

`within_rounding` in `spec/spec_helper.cr`, used by `spec/flash_attention_spec.cr` and the flash examples in `spec/gpu_spec.cr`.

</details>

## See also

- [Q-I](q-i-exact-prefill-decode.md): why the exact forms are tested with no tolerance at all.
- [Q-EV](q-ev-two-ways-to-the-row-gradient.md): where flash's backward rounds differently.
