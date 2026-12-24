# Q-GS: What is alive in a skipped step that a normal one has finished with?

*[Cross-entropy and peak memory](README.md#cross-entropy-and-peak-memory) · previous: [Q-GR](q-gr-gradients-counted-once.md) · next: [Q-GT](q-gt-one-peak-two-live-sizes.md)*

## The question

With dynamic loss scaling, an `F16` step whose gradients are not finite is undone: the old weights and AdamW state are put back. Which tensors could be alive in such a step that a normal step would already have finished with?

> **Hint:** when does the step find out that it must be undone, and what has it computed by then? Then ask the same of a normal step.

<details>
<summary><strong>Answer</strong></summary>

### In short

Fewer than you might expect: none, by size. The step computes the whole update and checks the gradients in the same pass, so by the time it knows, the old and the new state are both in memory. But a normal step holds both too, since tensors are immutable and an update makes new ones. The two differ only in which set is thrown away. A skipped step wastes its time, not extra memory.

### An analogy

A shop refitting overnight in the unit next door. By morning both shops stand complete. If the inspector approves, the old one is cleared; if not, the new one. Either way, for a moment, the rent is paid on two.

### Worked example

Per `F16` parameter, once the update is computed and before either set is dropped:

Tensor              |Old    |New    
--------------------|-------|-------
Weight              |2 bytes|2 bytes
Master copy         |4      |4      
AdamW `m` and `v`   |8      |8      
Total               |14     |14     
After a normal step |garbage|kept   
After a skipped step|kept   |garbage

Three runs each of GPT-2 small on the GB10 agree: `F16`, with three skipped steps, and `BF16`, with none, both peaked at 4.17 GB.

```mermaid
flowchart LR
    both["old and new state, both in memory"] --> check{"gradients finite?"}
    check -- "yes" --> normal["keep new, drop old"]
    check -- "no" --> skip["keep old, drop new, halve the scale"]
    style both stroke:#1971c2,stroke-width:3px
```

### Where it shows up in tensomite

`Optimizer#apply` in `src/tensomite/optim.cr` keeps each previous entry in `@kept` until the check, then clears it or puts it back. Checking first would save the wasted update but make every step wait for the device twice.

</details>

## See also

- [Q-GM](q-gm-an-error-above-100-percent.md): why `F16` needs the scaling that leads to skipped steps.
- [Q-GT](q-gt-one-peak-two-live-sizes.md): how long the dropped set stays in memory.
