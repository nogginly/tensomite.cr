# Q-EN: Train fast, decode exactly: does the first token match?

*[Band attention for training](README.md#band-attention-for-training) · previous: [Q-EO](q-eo-which-default.md) · next: [Q-EP](q-ep-where-flashattentions-speed-comes-from.md)*

## The question

Suppose you train with FlashAttention-2 and then decode with the cache, which goes through the exact decode op. Would the first generated token's logits equal, bit for bit, the last row of the training forward pass's logits on the same prompt? Does it matter?

> **Hint:** which attention computes each of the two sets of logits, given the same weights?

<details>
<summary><strong>Answer</strong></summary>

### In short

No, but it rarely matters. Both passes use the same weights, so training fast is not the cause. The training forward pass computes attention with FlashAttention-2, and prefill with the exact decode op, so their logits differ in the last bits, about one part in a million. The token chosen is the same unless its two best candidates are that close, and sampling draws from nearly identical probabilities. It matters to a test comparing the two passes, which would need a tolerance, and to anyone expecting a forward pass to reproduce decoding exactly. With the exact forms the two agree bit for bit, as tensomite's specs require.

### An analogy

Two clerks totalling the same receipt on different calculators. They agree on the total to the penny; only a check of the thousandths would catch them out.

### Worked example

A prompt of 5 tokens, then the first generated token:

Path                  |Attention used  |Logits for the last position                                          
----------------------|----------------|----------------------------------------------------------------------
Training forward, fast|FlashAttention-2|`L₁`                                                                  
Prefill and decode    |exact decode op |`L₂`                                                                  
`L₁` against `L₂`     |-               |equal to about 1e-6 relative; same top token unless two are that close

```mermaid
flowchart LR
    w["the same weights"] --> tf["forward with FlashAttention-2"]
    w --> pd["prefill with the exact op"]
    tf --> l1["logits L1"]
    pd --> l2["logits L2"]
    l1 -. "differ in the last bits" .- l2
    style tf stroke:#d9480f,stroke-width:3px
    style pd stroke:#2b8a3e,stroke-width:3px
```

### Where it shows up in tensomite

The prefill-against-decode specs, which hold the exact forms to the same bits (Decision EJ), and the fused decode op (`Op::Attention`).

</details>

## See also

- [Q-I](q-i-exact-prefill-decode.md): why prefill and decode are compared exactly.
