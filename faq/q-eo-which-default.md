# Q-EO: Why default to exact when PyTorch defaults to fast?

*[Band attention for training](README.md#band-attention-for-training) · previous: [Q-EK](q-ek-per-call-or-per-device.md) · next: [Q-EN](q-en-training-fast-decoding-exact.md)*

## The question

PyTorch picks the fastest attention backend by default; tensomite proposes defaulting to the exact form. What does each default assume about who notices a difference in the last bits, and when?

> **Hint:** who compares results bit for bit, and what do they do when two runs differ?

<details>
<summary><strong>Answer</strong></summary>

### In short

PyTorch assumes most users judge a model by its loss and metrics, which a last-bit difference does not move, and that the few who need reproducibility will ask for it with `torch.use_deterministic_algorithms`. A difference is noticed late, if ever, by someone debugging why two runs disagree. tensomite assumes its own specs, fixtures and digests compare results exactly, so a last-bit difference is noticed at once and treated as a bug. Exactness is how its fused ops are tested against the composite. Defaulting to fast would turn every such comparison into a tolerance to argue over. Users who want the speed opt in knowingly.

### An analogy

A shop that rounds prices to the nearest penny at the till, against an auditor who must reconcile every account to the penny. Customers never notice the rounding; the auditor notices at once, and needs it switched off.

### Worked example

The same change, a fused kernel that adds in a new order:

                                |Fast by default                  |Exact by default               
--------------------------------|---------------------------------|-------------------------------
Who notices                     |someone comparing two runs, later|the bit-equality spec, at once 
What they see                   |curves that differ slightly      |a failing `should eq`          
What it costs to find a real bug|separating it from rounding noise|none: any difference is the bug

```mermaid
flowchart LR
    d["a last-bit difference"] --> f["fast default: noticed late, if ever"]
    d --> e["exact default: a spec fails now"]
    style e stroke:#2b8a3e,stroke-width:3px
    style f stroke:#d9480f,stroke-width:3px
```

### Where it shows up in tensomite

Decision EJ: the composite and band forms keep the same bits, and FlashAttention-2 is to be an opt-in checked against them.

</details>

## See also

- [Q-I](q-i-exact-prefill-decode.md): why tests compare exactly, not within a tolerance.
- [Q-EA](q-ea-same-seed-two-forms.md): what exactness buys a search.
