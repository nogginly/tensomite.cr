# Q-GR: Why leave the gradients out of a step's starting memory?

*[Cross-entropy and peak memory](README.md#cross-entropy-and-peak-memory) · previous: [Q-GQ](q-gq-a-peak-that-hardly-moved.md) · next: [Q-GS](q-gs-what-a-skipped-step-holds.md)*

## The question

For GPT-2 small, the weights and AdamW's state come to 1.49 GB, but `bench/train_gpt2.cr` prints 1.99 GB for "weights, gradients and AdamW state". When measuring how much a step's memory grows, why start from 1.49?

> **Hint:** which of the four copies exist before the step begins?

<details>
<summary><strong>Answer</strong></summary>

### In short

Because the step makes the gradients. Before it there are weights, `m` and `v`; the gradients appear during the backward pass and are gone by the end. They are therefore already in the growth. Starting from 1.99 GB would count them twice, and make the step look 0.5 GB thriftier than it is.

### An analogy

Weighing a suitcase to see what a trip added. The souvenirs are not in it when you leave; adding their weight to the departure figure hides them from the difference.

### Worked example

GPT-2 small has 124.4M parameters, so one `F32` copy takes 0.50 GB:

Copies   |Memory |Exists before the step
---------|-------|----------------------
Weights  |0.50 GB|yes                   
AdamW `m`|0.50 GB|yes                   
AdamW `v`|0.50 GB|yes                   
Subtotal |1.49 GB|the starting point    
Gradients|0.50 GB|no, made by the step  
Total    |1.99 GB|what the bench prints 

The bench's figure answers another question: what training needs at the least, whatever the batch.

```mermaid
flowchart LR
    start["before: weights, m, v = 1.49 GB"] --> grow["the step: activations, gradients, new state"]
    grow --> peak["peak = 1.49 GB + growth"]
    style start stroke:#1971c2,stroke-width:3px
```

### Where it shows up in tensomite

`bench/train_gpt2.cr` prints the total before training and the peak after it. `Optimizer#step(loss)` gives each gradient's memory back as soon as nothing else needs it, so the gradients need never all be alive at once.

</details>

## See also

- [Q-BB](q-bb-memory-of-a-training-step.md): where the four copies come from.
- [Q-GQ](q-gq-a-peak-that-hardly-moved.md): the growth this measures.
