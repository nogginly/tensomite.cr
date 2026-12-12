# Q-FK: Two runs drift apart. Is one of them wrong?

*[Flash attention for training](README.md#flash-attention-for-training) · previous: [Q-FH](q-fh-why-blas-falls-back.md) · last in the theme*

## The question

Two training runs start from the same seed, one with flash and one with the composite. After 10,000 steps their weights differ in the third significant figure. Is one of them wrong, and what would you measure to find out?

> **Hint:** compare the gap between the two forms with the gap between two seeds of the same form.

<details>
<summary><strong>Answer</strong></summary>

### In short

Neither, unless the measurements say so. Flash and the composite differ by about 1e-7 of a tensor's largest value per step. Training feeds each step's weights into the next, and nudges that small compound, as a ball's path down a bumpy hill depends on the smallest push. So the weights drift apart, as they would between two GPUs, without either being worse. Measure what training is for: validation loss, and the task's own metrics, for several seeds of each form. If the gap between the forms is within the spread between seeds, they are equivalent; if flash is consistently worse, that is a bug.

### An analogy

Two dice rolled from almost the same hand. They land on different faces, but neither die is loaded. You find a loaded die by rolling many times, not by comparing two rolls.

### Worked example

Shakespeare, 200 steps, 2 layers of width 64, on `BLAS`:

Form     |Loss at step 199|Validation loss
---------|----------------|---------------
composite|2.6545          |2.5566
band     |2.6545          |2.5566
flash    |2.6545          |2.5566

At 200 steps the drift hasn't reached the fourth decimal place. Over 10,000 steps the weights would diverge; the test is whether the validation losses, over a handful of seeds, still overlap.

```mermaid
flowchart LR
    seeds["5 seeds x 2 forms"] --> val["validation loss each"]
    val --> cmp{"gap between forms within seed spread?"}
    cmp -- yes --> same["equivalent"]
    cmp -- no --> bug["look for a bug"]
    style bug stroke:#c92a2a,stroke-width:3px
```

### Where it shows up in tensomite

The guide's advice to pick one form for a whole run (`skills/train-a-model/SKILL.md`), and Decision EK.

</details>

## See also

- [Q-EA](q-ea-same-seed-two-forms.md): the same question asked before flash existed.
- [Q-FE](q-fe-within-rounding-and-the-same-every-run.md): how close each step is.
