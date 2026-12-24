# FAQ backlog

Questions asked while building tensomite that have no page yet. Each is here so that its wording is not lost.

**How to keep it.**

1. When a question is asked, add it under its theme with its label and hint. The next free label is in `HANDOFF.md`.
2. When its page is written, remove it from here and add the page to [the index](README.md).
3. If it turns out to be a decision or is not worth a page, remove it and say so in the index's closing paragraph.

## Specs and continuous integration

- **Q-GU:** If CI ran the specs in random order, what should each run print so that a failure could be reproduced on another machine?
- **Q-GW:** Under one seed, `live_bytes_spec` failed and then passed on a replay. What does that say about the kind of bug it was, compared with the server spec's shared `dir`, which failed under the same seeds every time? *Hint: what differs between two runs in the same order?*

## Training in 16 bits

- **Q-GV:** An `F16` step whose gradients overflow is undone, and the loss scale halves. If the scale never doubled again, what would slowly go wrong over a long run? *Hint: [Q-GM](q-gm-an-error-above-100-percent.md).*

- **Q-GX:** Over 40 steps of a tiny GPT-2, `BF16`'s loss stays within 0.004 of `F32`'s at one learning rate, and strays by up to 1.1 at a rate three times higher. The rounding is the same size in both. Why does the learning rate decide how far the runs part? *Hint: [Q-FK](q-fk-two-runs-that-drift-apart.md).*

## 16-bit decoding on the GPUs

- **Q-FX:** How many times more launches per token does `BF16` need than `F32` when every op widens and narrows: more or less than 3×? *(Reconstructed from its answer.)*
- **Q-FY:** Why would 16-bit fused attention pay off more for SmolLM2 than for GPT-2? *Hint: compare the attention heads with the shared key-value heads.*
- **Q-FZ:** The row-op kernels recompute each element (an extra `expf` in softmax) instead of reading back what they stored. Why is that about free on a GPU for a decode-sized row?
- **Q-GA:** `BF16` decode beat `F32` on the GB10 (4.0 ms against 4.9) once the launch counts matched. Will the M5 Pro gain by the same ratio? *Hint: is decode there limited by bandwidth or by dispatch overhead?*
- **Q-GB:** The GB10's narrow matmuls ran at only 70–140 GB/s, yet `BF16` still gained 18% there. Why might it suffer less than the M5 Pro from being latency-bound? *Hint: what does it cost each GPU to start a kernel?*

## Weight layout and decode products

- **Q-GD:** The logits product was thought to share the narrow products' transposed layout, yet reads 240 GB/s. Why would that suggest the threadgroup count matters more than misaligned reads? *Note: the premise proved wrong. The layer weights were contiguous `[k, n]`; only the logits weight was transposed.*
- **Q-GE:** If the `Rows` kernel reached 150 GB/s on `[576, 576]`, what was the bottleneck: the number of threadgroups, the scattered reads, or both? Which comparison of Rows 4 and Rows 8 would tell them apart? *Note: `Rows` lost and was removed.*
- **Q-GF:** Why does Metal's `Split` read `[n, k]` faster, when both layouts move the same bytes? *Hint: what do one SIMD group's 32 threads touch in a single step, in each layout?*
- **Q-GG:** The same layout change gained 6% on the GB10 and 37% on the M5 Pro. Using the launch count, why might the GB10's gain be hidden rather than small?
- **Q-GH:** Why might CUDA's `Split` be slower on `[n, k]ᵀ` for gate·up (41 against 26.5 µs), when Metal's is faster on it (30.8 against 41.0 µs)?
- **Q-GI:** Why would Accelerate's matrix-vector product care only a little about layout, when Metal's `Split` cares so much? *Hint: a CPU core reads 64-byte cache lines and prefetches along a stream.*
- **Q-GJ:** Would the CUDA `Warps` kernel beat `Split` on gate·up (`n` = 3072), or only on the narrow products? *Note: neither. `Warps` was dropped.*
- **Q-GK:** If a tree sum would take 6 steps instead of 64, why can't the kernel use one?

## Topic known, wording lost

- **Q-FR:** summing in 16 bits, where a long sum gets stuck at 1.0.
- **Q-FU:** why the logits product sped up 1.71×, not 2×, with half the bytes.
- **Q-FV:** how to steady the q·k·v bench's timings.
- **Q-FW:** when `F16` loses to `BF16`.

Of the other labels from Q-FO on, nothing is known of Q-FO, Q-FP, Q-FQ, Q-FS, Q-FT and Q-GO.
