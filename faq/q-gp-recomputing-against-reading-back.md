# Q-GP: Why can recomputing a result be faster than reading it back?

*[Cross-entropy and peak memory](README.md#cross-entropy-and-peak-memory) · first in the theme · next: [Q-GQ](q-gq-a-peak-that-hardly-moved.md)*

## The question

Cross-entropy's old backward pass read a log-softmax that the forward pass had stored. The fused one recomputes it from the logits. How can doing the work twice be faster than reading the answer?

> **Hint:** how large is the stored answer, and where does it live?

<details>
<summary><strong>Answer</strong></summary>

### In short

Because the answer is as large as the question. The log-softmax of `[2048, 50257]` logits is another 412 MB in `F32`, too big for any cache, so reading it costs as much as reading the logits, and it had to be written first. The arithmetic is cheap beside that traffic. The old route also wrote and read a buffer of zeros with one entry a row; the new one knows where that entry is and stores nothing.

### An analogy

A reference library whose photocopies are kept in the same distant stacks as the books. If fetching the copy takes as long as fetching the book, and the reader needs a minute to find the passage again, the copy was wasted paper.

### Worked example

Full-size buffers, 412 MB each, that one step's cross-entropy moves. Each row's loss is one number, too small to count:

Pass             |Composite                                         |Fused                        
-----------------|--------------------------------------------------|-----------------------------
Forward          |reads logits, writes log-softmax                  |reads logits                 
Target's gradient|writes a buffer that is 0 but for one entry a row |nothing                      
Backward         |reads log-softmax and that buffer, writes gradient|reads logits, writes gradient
Total            |6 buffers, 2.5 GB                                 |3 buffers, 1.2 GB            

On the GB10 these ops took 23.4 ms a step before and 17.4 after. Half the traffic did not halve the time, so memory was not the only cost. The whole step went from 384.0 to 379.6 ms, and on the M5 Pro from 741.3 to 720.8.

```mermaid
flowchart LR
    logits["logits, 412 MB"] --> old["stored log-softmax, 412 MB"]
    old --> grad1["gradient"]
    zeros["zeros and one entry a row, 412 MB"] --> grad1
    logits --> fused["recompute, a row at a time"]
    fused --> grad2["the same gradient"]
    style old stroke:#e03131,stroke-width:3px
    style zeros stroke:#e03131,stroke-width:3px
    style fused stroke:#2f9e44,stroke-width:3px
```

### Where it shows up in tensomite

`Op::CrossEntropy` and `Op::CrossEntropyGrad`, which `Tensor#cross_entropy` uses for `F32` logits. They match the composite's bits on every device (Decision EA).

</details>

## See also

- [Q-EB](q-eb-more-arithmetic-no-slower.md): the same trade in band attention.
- [Q-DH](q-dh-a-new-op-to-pick-targets.md): the ops this fused one replaces.
- [Q-GQ](q-gq-a-peak-that-hardly-moved.md): what it did to the peak.
