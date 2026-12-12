# Q-EK: Should fast attention be chosen per call or per device?

*[Band attention for training](README.md#band-attention-for-training) · previous: [Q-FB](q-fb-a-step-dilutes-the-gap.md) · next: [Q-EO](q-eo-which-default.md)*

## The question

FlashAttention-2 rounds differently from the exact forms. Should using it be a setting on the device, as `Atomic` matmul is, or a choice made per call?

> **Hint:** would you ever want both forms in one process, on one GPU?

<details>
<summary><strong>Answer</strong></summary>

### In short

Per call, set per model through the `Builder`, with the exact form the default and no device mode. A device-wide setting cannot mix forms: tensors on different device instances refuse to combine, so training fast and evaluating exactly on the same weights would need a second device and a second copy of the model. Per call, a spec builds both forms from the same tensors and compares them, and the form a model used travels with it. `Atomic` is a device mode because it changes how a matmul adds; fast attention changes what attention returns, so it belongs with the model. Hugging Face chooses per model and llama.cpp per context; neither ties the choice to the device.

### An analogy

An oven's mode against a recipe card. The oven's fan setting applies to every dish inside; "bake this one at 180" is written on each card, and two cards can say different things in the same oven.

### Worked example

How each system places the choice:

System      |Where the choice sits                             |Default            
------------|--------------------------------------------------|-------------------
PyTorch     |per call, with a scoped override                  |the fastest backend
Hugging Face|per model, at load                                |`sdpa`             
llama.cpp   |per context, `-fa`                                |a context setting  
tensomite   |per model through the `Builder`, acted on per call|exact              

Per model is the policy; per call is the mechanism. The branch is taken while the graph is built, so it costs nothing on the GPU.

```mermaid
flowchart LR
    b["Builder: attention_form"] --> m["model"] --> blk["attention module"] --> op["Tensor.attention: per call"]
    style b stroke:#1971c2,stroke-width:3px
    style op stroke:#2b8a3e,stroke-width:3px
```

### Where it shows up in tensomite

`AttentionForm` in `Builder.new(attention_form:)`, passed down to `Tensor.attention` by the attention modules; FlashAttention-2 is its third value, `Flash` (Q-FD).

</details>

## See also

- [Q-EO](q-eo-which-default.md): why the default is exact.
- [Q-ER](q-er-why-the-band-is-opt-in.md): the first use of the setting.
