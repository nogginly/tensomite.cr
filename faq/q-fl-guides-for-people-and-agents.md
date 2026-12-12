# Q-FL: Why several narrow guides rather than one about tensomite?

*[Guides and other uses](README.md#guides-and-other-uses) · first in the theme · next: [Q-FN](q-fn-a-simulation-is-a-deep-network.md)*

## The question

tensomite ships four task guides in `skills/`: tensors, training, running a model and fine-tuning. One guide pointing at `GUIDE.md` would be shorter to keep. Why four?

> **Hint:** how does a coding agent decide which guide to read?

<details>
<summary><strong>Answer</strong></summary>

### In short

Each guide opens with a `description` of when it applies, and an agent loads a guide only when its description matches the task. A narrow guide loads only when it is useful, and then carries the steps for that job alone: a session serving a model never reads about learning rates. A person benefits the same way: four short guides, each with an example that runs. `GUIDE.md` stays the reference they point to. The cost is drift, so CI type-checks each guide's example; that catches an API change, though not stale advice.

### An analogy

Recipe cards against a cookbook. The cookbook is complete; the card for tonight's dish is what's on the counter.

### Worked example

Task                                   |Guide that loads
---------------------------------------|-------------------------
"fit these parameters to my data"      |`use-tensomite`
"train a classifier on my CSV"         |`train-a-model`
"chat with SmolLM2 on my GPU"          |`run-a-model`
"fine-tune GPT-2 on my letters"        |`finetune-a-model`

When the guide for training lagged behind `:flash`, the type-check passed: the API hadn't changed, only the advice. That gap is why updating guides is part of any PR that makes them wrong.

```mermaid
flowchart TD
    core["use-tensomite"] --> train["train-a-model"]
    core --> run["run-a-model"]
    train --> ft["finetune-a-model"]
    style core stroke:#1971c2,stroke-width:3px
```

### Where it shows up in tensomite

`skills/README.md` and Decision EL, which moved the guides out of `.claude/` so they serve any agent and any reader.

</details>

## See also

- [Q-FN](q-fn-a-simulation-is-a-deep-network.md): a use of tensomite that `use-tensomite` covers and no other guide does.
