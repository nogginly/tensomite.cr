# Understanding FAQ

The questions labelled Q-A, Q-B and so on that came up while building tensomite, each in its own page with an answer, an analogy, a worked example and a diagram. They are grouped by theme rather than by the order they were asked.

**How to read a page.** Each opens with the question and a hint. The answer sits in a folded section: try the question first, then open it. Pages within a theme build on each other's examples, so reading a theme in order pays off.

```mermaid
flowchart LR
    graphs["Lazy graphs and views"] --> fusion["Fusion and kernels"]
    graphs --> autograd["Autograd"]
    memory["Memory and devices"] --> runtime["GPU runtime and lifetimes"]
    fusion --> order["Order of addition and determinism"]
    order --> gpuspeed["GPU speed"]
    cpuspeed["CPU speed"] --> gpuspeed
    autograd --> modules["Modules"]
    order --> decode["Decoding and the KV cache"]
    runtime --> gpuspeed
    gpuspeed --> training["Fusion in training"]
    fusion --> training
    decode --> serving["Serving"]
    gpuspeed --> quantgpu["Quantised decoding on GPUs"]
    decode --> quantgpu
    decode --> batched["Batched decoding"]
    quantgpu --> batched
    training --> finetune["Fine-tuning"]
    finetune --> evaluate["Evaluating code"]
    training --> ready["Ready for autoresearch"]
    training --> band["Band attention for training"]
    order --> band
    band --> flash["Flash attention for training"]
    training --> bits["Training in 16 bits"]
    order --> bits
    training --> peak["Cross-entropy and peak memory"]
    bits --> peak
    autograd --> guides["Guides and other uses"]
    style order stroke:#1971c2,stroke-width:3px
```

## Order of addition and determinism

One running example threads through this theme: three float32 numbers, `1`, `1e8` and `−1e8`, whose sum depends on the order they are added in.

Question                                 |In one line                                                                                                                      
-----------------------------------------|---------------------------------------------------------------------------------------------------------------------------------
[Q-H](q-h-tile-order.md)                 |Does the order of tiles matter to online softmax? Not to the maths, but to the last bits.                                        
[Q-AG](q-ag-fused-multiply-add.md)       |Why does a more accurate fused multiply-add break bit-matching? Because the oracle rounds twice.                                 
[Q-S](q-s-fused-gelu.md)                 |Why can a fused CPU `gelu` match bit for bit, but Metal's not? `tanh` comes from a different maths library.                      
[Q-I](q-i-exact-prefill-decode.md)       |Why test prefill against decode exactly, not with a tolerance? Same device, same operations, same order: any difference is a bug.
[Q-R](q-r-split-depends-on-k.md)         |Why must split-K's split depend only on `k`? So that a row is summed the same way whatever the batch.                            
[Q-Z](q-z-modules-match-exactly.md)      |Why should a refactor match exactly rather than roughly? Same operations, same order, same draws.                                
[Q-AR](q-ar-splitting-a-sum.md)          |Why not split one long sum across 32 threads? It regroups the additions, and the bits change.                                    
[Q-AT](q-at-chunk-sums.md)               |Why write every chunk sum rather than one per run? Adding a run first regroups the sum, as in Q-AR.                              
[Q-BX](q-bx-scaling-by-a-power-of-two.md)|Why is scaling by 1/256 exact, and by 1/3 not? A power of two moves the exponent and keeps every bit.                            
[Q-CE](q-ce-integers-in-any-order.md)    |Why can a block's integer sum go in any order, but not the sum over blocks? Integers never round; floats round at every addition.
[Q-BY](q-by-what-exactness-buys.md)      |What does exactness buy? One oracle, prefill equal to decode, the same output every run; it cost 0% on CUDA, ~7% on Metal.       

## Lazy graphs and views

The running example: `a = [[1, 2, 3], [4, 5, 6]]` and a bias `b = [10, 20, 30]`, added as `a + b`.

Question                      |In one line                                                                                                  
------------------------------|-------------------------------------------------------------------------------------------------------------
[Q-A](q-a-lazy-errors.md)     |Why does an error in a lazy graph surface far from its cause? Building and running happen at different times.
[Q-K](q-k-stride-zero.md)     |What does a stride of 0 mean? Move nowhere: every row reads the same storage, so broadcasting copies nothing.
[Q-J](q-j-reduce-axis-last.md)|Why does `sum(axis)` move the summed axis to the end? So each output's inputs are one run of neighbours.     
[Q-L](q-l-cat-slice-views.md) |Why does `Cat` write through slice views? A slice is a view, so writing is just a copy through two views.    
[Q-M](q-m-max-start.md)       |Why does `max` start from the first element? Zero is not neutral for maximum; all-negative rows would give 0.

## Memory and devices

The running example: the bias `b = [10, 20, 30]` from the previous theme, followed onto each kind of device.

Question                                         |In one line                                                                                                                                 
-------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------
[Q-B](q-b-unified-as-special-case.md)            |Why is unified memory a special case of discrete? Code that always copies works on both; code that reads directly breaks on discrete.       
[Q-AE](q-ae-mapped-memory-on-a-discrete-card.md) |Why can device-local, host-visible memory fail on a discrete card? On a card it is a small window, and allocations past it cannot be mapped.
[Q-AF](q-af-compute-and-graphics-capabilities.md)|Why does Vulkan need the `graphics` capability? Its driver is in the graphics library, which a container gets only from the host.           
[Q-AJ](q-aj-host-copy-after-upload.md)           |Why may a host copy stay valid after an upload? It equals the GPU's memory until something writes that memory.                              

## Fusion and kernels

Two running examples: GPT-2's `gelu` on a `[1024, 3072]` activation, and the softmax row `[1, 2, 3, 4]`.

Question                        |In one line                                                                                                           
--------------------------------|----------------------------------------------------------------------------------------------------------------------
[Q-D](q-d-spir-v-writer.md)     |Why would a SPIR-V writer need no compiler? It writes the bytecode itself; the driver always does the rest.           
[Q-E](q-e-matmul-fusion.md)     |Why is matmul not fused like elementwise ops? It reuses every input many times, so tiling rules; only its edges fuse. 
[Q-F](q-f-epilogue-fusion.md)   |Which ops ride along at the end of a matmul? Those that need only their own element; not softmax or layernorm.        
[Q-G](q-g-online-softmax.md)    |How can softmax work a tile at a time? Rescale the running sum by `exp(m − m')` when the maximum grows.               
[Q-T](q-t-softmax-two-passes.md)|Why can softmax's `exp` pass vectorise and keep the bits? The `exp`s are independent; only the sum must stay in order.

## CPU speed

The running example: a 512 × 512 matmul, measured one change at a time.

Question                                 |In one line                                                                                                                                            
-----------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------
[Q-N](q-n-where-blas-speed-comes-from.md)|Why does a naive matmul lose to BLAS by thousands of times? Several factors of 5 to 20, multiplied: bookkeeping, loop order, reuse, wider instructions.
[Q-O](q-o-which-loop-vectorises.md)      |Why does `c[j] += …` vectorise when `acc += …` cannot? Independent outputs can run side by side; one running sum cannot without regrouping.            
[Q-CF](q-cf-the-share-outside-the-ops.md)|Does a larger model spend more of a token outside its ops? Less: the overhead goes with the op count, the work with the weights.                       
[Q-CJ](q-cj-the-serial-share.md)         |What can 20 threads do when 2 ms of 15 runs on one? 2.65 ms at best: the serial part sets the floor (Amdahl).                                          
[Q-CI](q-ci-tables-against-arithmetic.md)|How can a table beat a few instructions? It runs 53 million times a token, and its entries in use stay in cache.                                       
[Q-CG](q-cg-who-sets-the-flags.md)       |Should the portable macOS build enable `+dotprod`? Not tensomite's to decide: the app's build compiles the shard.                                      

## Autograd

The running example: the bias `b = [10, 20, 30]` again, in `loss = ((a + b) · w).sum`.

Question                                |In one line                                                                                             
----------------------------------------|--------------------------------------------------------------------------------------------------------
[Q-Q](q-q-gradient-of-a-broadcast.md)   |What is a broadcast tensor's gradient? The sum over every place it was copied to: `[5, 7, 9]`.          
[Q-W](q-w-gradient-node-of-an-expand.md)|What does that gradient look like in the graph? An `Unview` node, the one backward rule all views share.

## Modules

The running example: one transformer block of the tiny GPT-2, by its parameter names, from `h.0.ln_1.weight` to `h.0.mlp.c_proj.bias`.

Question                               |In one line                                                                                                              
---------------------------------------|-------------------------------------------------------------------------------------------------------------------------
[Q-Y](q-y-decay-by-parameter.md)       |How do named parameters simplify AdamW's split? A rule replaces a list; tensomite puts a `decay?` flag on each parameter.
[Q-AA](q-aa-what-a-macro-buys.md)      |What would a `parts` macro buy over a builder? A shorter call, at the cost of worse errors and lint exclusions.          
[Q-AB](q-ab-instance-variable-types.md)|Why must the builder be an argument? Instance variable types come from declarations, before any local exists.            
[Q-AC](q-ac-stored-attention-mask.md)  |Why does GPT-2's file hold `attn.bias`? PyTorch saves buffers, and the causal mask is one.                               

## GPU runtime and lifetimes

Two running examples: the bias `b`'s buffer on its way back to the pool, and CUDA's first probe, which squares a million floats. From Q-BG, a third: the GPT-2 fine-tune on the GB10 that failed at its validation at step 750.

Question                                |In one line                                                                                                                      
----------------------------------------|---------------------------------------------------------------------------------------------------------------------------------
[Q-U](q-u-finalizer-and-lock.md)        |Why can't a finalizer wait for a lock? The thread holding it may be its own, two frames up.                                      
[Q-V](q-v-encoded-is-not-executed.md)   |When is reusing a buffer unsafe on Metal but not the CPU? When its consumer is encoded but not yet run.                          
[Q-AH](q-ah-v2-symbols.md)              |Why does `libcuda` export both `cuMemAlloc` and `cuMemAlloc_v2`? Old binaries keep their old names; new code wants `_v2`.        
[Q-AI](q-ai-asynchronous-errors.md)     |Why did a bad launch fail at the copy? A launch only queues; the next wait reports the fault.                                    
[Q-AK](q-ak-emulating-barriers.md)      |Why can't the emulator loop over every kernel's threads? Threads that share memory across a barrier must run together.           
[Q-BG](q-bg-which-validation-fails.md)  |Why did the fine-tune fail at the third validation? Long file writes moved the fiber between threads; the count of moves decided.
[Q-BH](q-bh-isolated-and-finalizers.md) |Why can't `Isolated` alone make finalizers safe? Finalizers run on the collector's thread, not the pinned one.                   
[Q-BK](q-bk-per-fiber-not-per-thread.md)|Why must per-task state follow the fiber? A fiber changes threads; state kept on the thread stays behind.                        
[Q-BL](q-bl-buffers-a-write-fills.md)   |Why is a buffer a `Write` fills never released mid-step? Its readers come in a later realize: it is the KV cache.                

## GPU speed

Two running examples: GPT-2's decode products, `qkv [768, 2304]` beside the transposed head; and the Metal training profile, with `Unview [192]`.

Question                                   |In one line                                                                                                                
-------------------------------------------|---------------------------------------------------------------------------------------------------------------------------
[Q-X](q-x-patch-per-thread.md)             |Why does a 4 × 4 patch per thread cut reads? Each loaded value is used 4 times: 8 loads for 16 multiply-adds.              
[Q-AL](q-al-storing-the-head-transposed.md)|What if the head's weights were stored transposed? The head would read well, and the embedding lookup badly.               
[Q-AM](q-am-which-gains-from-two-passes.md)|Which decode products gain from two passes? The head, whose reads were strided; not those already side by side.            
[Q-AN](q-an-which-way-the-weights-run.md)  |What makes the head's reads slow? 32 threads read 32 rows 3 KB apart, not one row.                                         
[Q-AP](q-ap-narrower-blocks.md)            |Why did narrower blocks hurt mlp in but not mlp out? More blocks help only a product short of them; shorter reads hurt all.
[Q-AQ](q-aq-predicting-the-profile.md)     |Where would Metal's 59 ms go? One slow kernel, matmuls spread wide, and the GPU waiting on the host.                       
[Q-AS](q-as-loading-ahead.md)              |How can loading ahead help if no addition happens sooner? The time was waiting for memory, not adding.                     

## Fusion in training

The running example: one training step of the larger Shakespeare model on the GB10 and the M5 Pro, followed from 925 launches to 334, and then into its matmuls.

Question                                        |In one line                                                                                                                              
------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------
[Q-AU](q-au-fewer-launches-less-saving.md)      |Why did fusing AdamW save less than its launches suggested? Each fused kernel cost more, and launches had overlapped with work.          
[Q-AV](q-av-which-kernel-the-fast-path-helps.md)|Which kernels gain when broadcast scalars skip their divisions? Those that did the most of them, on the GPU that paid for them.          
[Q-AW](q-aw-counting-passes-over-memory.md)     |How much should fusing softmax's scale and mask save? Count the passes over memory: about 0.9 ms on the GB10.                            
[Q-AX](q-ax-launches-not-bytes.md)              |Which GPU gains more from fusing layer norm's backward? Neither: the cost was launches, not bytes.                                       
[Q-AY](q-ay-same-kernel-different-share.md)     |Why is `MatMul` a larger share of a step on the M5 Pro? Arithmetic, not bandwidth: its matmuls run 2.3× slower, its memory as fast.      
[Q-AZ](q-az-bigger-patches.md)                  |Why did bigger patches per thread make the matmul slower? Registers: a thread holding ~144 floats leaves too few threads to hide latency.

## Fine-tuning

The running example: GPT-2 small fine-tuned on Tiny Shakespeare, then GPT-2 small and large on Crystal's standard library, all on the GB10.

Question                                        |In one line                                                                                                                       
------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------
[Q-BB](q-bb-memory-of-a-training-step.md)       |How much memory does fine-tuning GPT-2 small take before activations? 16 bytes a parameter: about 2 GB.                           
[Q-BC](q-bc-what-a-checkpoint-holds.md)         |What must a checkpoint hold to resume exactly? The step and early-stopping state; batches and dropout come from the seed and step.
[Q-BE](q-be-why-dropout-helps.md)               |Why does dropout help on unseen text? Patterns that hang on a few activations keep failing; shared ones survive.                  
[Q-BI](q-bi-when-validation-follows-training.md)|Why did validation follow training on code? Held-out code shares the training code's patterns; Shakespeare's other scenes do not. 
[Q-BD](q-bd-testing-for-memorised-passages.md)  |How could you test for a memorised passage? Swap two words: recitation shows as a spike of loss, then near zero.                  
[Q-BM](q-bm-what-patience-costs.md)             |Why did early stopping run 1,500 steps past the best? Patience 6 × 250 steps; less risks stopping at noise.                       
[Q-BP](q-bp-more-from-xl.md)                    |What would get more out of GPT-2 XL? More text, most likely: 3.7M tokens is little for 1.5B parameters.                           
[Q-CX](q-cx-advantage-weighted-loss.md)         |Why can't a weighted mean give advantage-weighted loss? It divides by the weights' sum, which is about zero.                      

## Evaluating code

The running example: 200 methods from the standard library's held-out files, completed by GPT-2 small, fine-tuned small and fine-tuned large.

Question                            |In one line                                                                                                                  
------------------------------------|-----------------------------------------------------------------------------------------------------------------------------
[Q-BF](q-bf-where-code-fails.md)    |Where does fine-tuned code fail most? Least at parsing, most at doing the right thing; types cannot be checked this way.     
[Q-BJ](q-bj-why-greedy.md)          |Why evaluate greedily, loops and all? The same table every run, so differences are the models'.                              
[Q-BN](q-bn-loss-and-first-lines.md)|How can lower loss come with fewer matching first lines? One is graded on the real text, the other on the model's top choice.
[Q-BO](q-bo-copying-or-coherence.md)|Copying the file, or code that holds together? Both matter; neither model has both yet.                                      

## Serving

The running example: two requests to GPT-2 small at once, on the GB10.

Question                            |In one line                                                                                                   
------------------------------------|--------------------------------------------------------------------------------------------------------------
[Q-BA](q-ba-two-requests-at-once.md)|One request after the other, or step by step? Step by step, batched: two tokens share one read of the weights.

## Decoding and the KV cache

The running example: decoding GPT-2 small's 80th token, with a cache of capacity 1,024.

Question                              |In one line                                                                                                           
--------------------------------------|----------------------------------------------------------------------------------------------------------------------
[Q-AD](q-ad-cache-written-in-place.md)|What does a cache written in place save? A fixed 72 KB a token, where `cat` copied everything, about 6 MB at token 80.
[Q-AO](q-ao-the-empty-slots.md)       |How does attention avoid the empty slots? It reads a slice of the filled positions; the rest are never touched.       

## Quantised decoding on GPUs

The running example: SmolLM2-1.7B at Q4_0, decoding on the GB10 and the M5 Pro, from about 7 ms a token towards llama.cpp's 4.7–4.9; and, for Q-BR and Q-BV, SmolLM2-135M.

Question                                |In one line                                                                                                                         
----------------------------------------|------------------------------------------------------------------------------------------------------------------------------------
[Q-BT](q-bt-how-decode-scales.md)       |Does a 13-times larger model decode 13 times slower? About 2 times: the small one is bound by dispatches.                           
[Q-BR](q-br-joining-projections.md)     |Why should joining projections save less than fusing? It removes dispatches, not bytes; but tiny products cost a fixed minimum.     
[Q-BU](q-bu-the-heads-bandwidth.md)     |Why does the head read fastest? 49,152 outputs keep every core busy; the others have too few.                                       
[Q-BV](q-bv-idle-threads-still-help.md) |Why can 256 threads with 112 idle beat 36? Four times the loads in flight, combined reads, a short tree.                            
[Q-BW](q-bw-what-grouping-saves.md)     |Wider loads or grouped outputs for the down projection? Wider loads on CUDA; the activations were already in cache.                 
[Q-CA](q-ca-scores-that-stay-on-chip.md)|Why does fused attention matter more as the context grows? The scores grow with it; the dispatches do not.                          
[Q-CB](q-cb-repeating-a-pass.md)        |Can repeating a pass in every threadgroup beat one dispatch? Only if the repeat is small: here it doubled the products.             
[Q-CC](q-cc-a-launch-bound-profile.md)  |What does a launch-bound token look like? Launching fills it and waiting is near zero; the 1.7B model is the opposite.              
[Q-CN](q-cn-the-slowest-product.md)     |Which product reads slowest on Metal? `o_proj`, the smallest: 104 GB/s against 171–240.                                             
[Q-CO](q-co-a-fixed-cost-per-product.md)|What does the gap between down and `o_proj` suggest? A fixed cost per product: about 13.8 µs plus bytes at 254 GB/s.                
[Q-CP](q-cp-the-profilers-own-cost.md)  |Could the 14 µs be the profiler's own cost? No: the per-kernel total came to 101% of the wall time, not the 120% it would have been.
[Q-CQ](q-cq-the-floor-of-a-dispatch.md) |How cheap can the activations' quantise get? About 3 µs, the cost of a dispatch itself.                                             
[Q-CR](q-cr-latency-at-few-outputs.md)  |Is the fixed cost all dispatch? No: at 64 outputs, each lane's serial blocks show as latency.                                       
[Q-CS](q-cs-loads-that-must-stay.md)    |Why must a measurement mode's loads stay as they are? Unused loads are removed; different loads measure something else.             
[Q-CT](q-ct-splitting-the-gap.md)       |How do you tell how much of a gap is the activations? Add a mode between: weights as `stream`, activations as the kernel.           
[Q-CU](q-cu-rewrite-or-repack.md)       |Rewrite the kernel's loads or repack the weights? Rewrite: the block layout is shared by `Gather`, CUDA and the host.               
[Q-CV](q-cv-threadgroup-memory-loads.md)|Why are byte loads from threadgroup memory cheaper? On-chip SRAM, a few cycles away; the copy is a few wide loads.                  

## Batched decoding

The running example: a Llama-shaped model of 30M parameters (8 layers, width 512, 8 heads of 64) with random weights, decoding 64 rows at a time on the M5 Pro (Metal) and the GB10 (CUDA), `bench/batched_decode.cr`. Decisions DT to DV.

Question                                 |In one line                                                                                                         
-----------------------------------------|--------------------------------------------------------------------------------------------------------------------
[Q-CL](q-cl-last-position-head.md)       |Why is the last-only head less than 64 times cheaper? Both read the 154 MB head once; only the arithmetic differs.  
[Q-CY](q-cy-padding-changes-bits.md)     |Why does left padding change a softmax's bits? Zeros are harmless; the shifted chunks regroup the sum.              
[Q-DA](q-da-the-cost-of-each-row.md)     |Why does doubling the rows nearly double a step? Each row brings about 25 small ops a layer: 0.33 ms a row on Metal.
[Q-DB](q-db-where-a-step-waits.md)       |Does a 64-row step mostly wait for the GPU? On Metal, 78%; on the GB10 the host dominated.                          
[Q-DC](q-dc-fewer-wider-ops.md)          |Why do fewer, wider ops help when the host is idle? Dispatches run one after another; each one's latency adds up.   
[Q-DD](q-dd-a-ragged-attention-kernel.md)|Why does a shared cache need a new attention kernel? Rows differ in start and length; a table supplies them.        
[Q-DE](q-de-one-dispatch-for-all-rows.md)|Why one dispatch for all rows' attention? 512 tiny dispatches pay the fixed cost 512 times; one pays it once.       

## Ready for autoresearch

The running example: a GPT-2 small training step on the GB10 and the M5 Pro, 2,048 rows over a vocabulary of 50,257 (`bench/train_gpt2.cr`), and the gaps M13 closed for a Crystal port of `karpathy/autoresearch`. Decisions DO, DZ, EA and EB.

Question                                      |In one line                                                                                                                        
----------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------
[Q-DH](q-dh-a-new-op-to-pick-targets.md)      |Why a new op to pick each row's target? The GPUs have no `I32` kernels, and a one-hot product needs a 10 GB identity.              
[Q-DI](q-di-the-size-of-the-losss-gradient.md)|Why did `Place` take 2 ms, not 0.1? GPT-2's 50,257 classes make the loss's gradient 412 MB, written at memory speed.               
[Q-DJ](q-dj-recovering-merges-from-ranks.md)  |How can a tiktoken file become a `tokenizer.json`? Replay its merging below each token's rank to find the token's merge.           
[Q-DK](q-dk-one-module-or-many.md)            |Why does `-O3` rebuild fast but run the host slowly? One module inlines across types; a module per type rebuilds only what changed.

## Band attention for training

The running example: a GPT-2 of 4 layers, 4 heads and width 256 training at 2,048 positions, batch 4, on the GB10 and the M5 Pro (`bench/attention.cr`), and one layer's attention, `[4, 4, T, 64]` (`bench/band_attention.cr`). Decision EJ.

Question                                              |In one line                                                                                                             
------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------
[Q-EA](q-ea-same-seed-two-forms.md)                   |Would exact and FlashAttention-2 training give the same model? The same curves, not the same weights.                   
[Q-DZ](q-dz-what-a-window-counts.md)                  |What does `window: W` count? Keys `p − W` through `p`, `W + 1` of them, as FlashAttention counts.                       
[Q-EB](q-eb-more-arithmetic-no-slower.md)             |Why might more arithmetic be no slower? The composite pays in memory traffic; the band ops keep scores on chip.         
[Q-ES](q-es-the-forward-that-wins.md)                 |Why does a three-sweep forward pass finish first? Its sweeps stay on chip; the composite moves about 1 GB a layer.      
[Q-EM](q-em-why-decoding-keeps-its-mask.md)           |Why does decoding keep its mask? It keeps nothing for a backward pass, so a band would add sweeps and save nothing.     
[Q-ER](q-er-why-the-band-is-opt-in.md)                |Why is band attention an opt-in? It was measured slower; it is for when memory, not time, binds.                        
[Q-ET](q-et-stats-against-row-gradient.md)            |Why can the row gradient keep pace with `BandStats`? Stats computes each score twice, its exponentials on a few threads.
[Q-EX](q-ex-fewer-passes-not-faster-ones.md)          |Why fewer passes rather than faster ones? Recomputing the scores is most of a pass; only removing passes removes it.    
[Q-EW](q-ew-what-would-justify-a-third-turn.md)       |What would justify a third tuning turn? A per-sweep cost fixable without FlashAttention-2's own work.                   
[Q-FA](q-fa-the-window-where-they-meet.md)            |At what window do the forms cost the same? About 300 keys on the M5 Pro, 700 on the GB10, by estimate.                  
[Q-FB](q-fb-a-step-dilutes-the-gap.md)                |Why is the step's slowdown smaller than attention's? The rest of the step does not change.                              
[Q-EK](q-ek-per-call-or-per-device.md)                |Per call or per device? Per call, set per model through the `Builder`; a device mode could not mix forms.               
[Q-EO](q-eo-which-default.md)                         |Why default to exact when PyTorch defaults to fast? tensomite's specs compare bits, so a difference must be a bug.      
[Q-EN](q-en-training-fast-decoding-exact.md)          |Train fast, decode exactly: does the first token match? Not bit for bit; the same token unless two are within 1e-6.     
[Q-EP](q-ep-where-flashattentions-speed-comes-from.md)|Where would FlashAttention-2's speed come from? Three sweeps over the keys against the band's six.                      
[Q-EV](q-ev-two-ways-to-the-row-gradient.md)          |Why do the two row gradients agree only in exact arithmetic? The same double sum in another order, from a rounded `o`.  

## Flash attention for training

The running example continues the band's: one layer's attention, `[4, 4, 2048, 64]`, and the small GPT-2's step at 2,048 positions, now with FlashAttention-2 as a third form. Decision EK.

Question                                               |In one line                                                                                                            
-------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------
[Q-FD](q-fd-a-form-not-a-flag.md)                      |Why `form: :flash` rather than `exact: false`? One word for the choice already existed: `AttentionForm`.               
[Q-FE](q-fe-within-rounding-and-the-same-every-run.md) |What should a spec demand of an answer that can't match? Within 1e-5 of the largest value, and the same bits every run.
[Q-FI](q-fi-the-two-columns-that-replace-two-sweeps.md)|How do two extra columns save two sweeps? They are `BandStats`' answer, and `D = g · o` needs no keys.                 
[Q-FC](q-fc-a-2000-fold-gap-that-isnt.md)              |Why doesn't a 2,000-fold saving make the pass 2,000 times faster? It saved 5.8 ms of 35; the rest is untouched.        
[Q-FF](q-ff-every-device-even-blas.md)                 |Why could flash run on `BLAS` when the band can't? It has no bits to keep, so `BLAS`'s order doesn't matter.           
[Q-FH](q-fh-why-blas-falls-back.md)                    |Why does `BLAS` fall back after all? Flash's scalar kernel took 40 times BLAS's `sgemm`.                               
[Q-FK](q-fk-two-runs-that-drift-apart.md)              |Two runs drift apart: is one wrong? Not unless the forms differ by more than seeds do.                                 

## Training in 16 bits

The running example: GPT-2 small, 124.4M parameters, trained in `BF16` and `F16` against `F32` (`bench/train_gpt2.cr`). Decision EM.

Question                                    |In one line                                                                                                       
--------------------------------------------|------------------------------------------------------------------------------------------------------------------
[Q-GL](q-gl-what-a-master-copy-saves.md)    |What does 16-bit training save, if each weight keeps an `F32` copy? Nothing on the weights; the activations halve.
[Q-GM](q-gm-an-error-above-100-percent.md)  |How can underflow cause an error above 100%? Lost terms leave a sum that no longer cancels.                       
[Q-GN](q-gn-a-scale-that-leaves-no-trace.md)|Why does the loss scale leave `F32` gradients bit-identical? A power of two moves only the exponent.              

## Cross-entropy and peak memory

The running example continues: one training step of GPT-2 small at batch 8, context 256, whose logits are `[2048, 50257]`. Decisions EA and EM.

Question                                        |In one line                                                                                                      
------------------------------------------------|-----------------------------------------------------------------------------------------------------------------
[Q-GP](q-gp-recomputing-against-reading-back.md)|Why can recomputing beat reading back? The stored answer was as large as the logits, and had to be written first.
[Q-GQ](q-gq-a-peak-that-hardly-moved.md)        |Why did removing 0.8 GB lower the peak by 0.11? The peak is the highest moment, and another one took over.       
[Q-GR](q-gr-gradients-counted-once.md)          |Why leave gradients out of the starting memory? The step makes them, so they are in its growth already.          
[Q-GS](q-gs-what-a-skipped-step-holds.md)       |What does a skipped step hold that a normal one doesn't? Nothing more: both hold the old and the new state.      
[Q-GT](q-gt-one-peak-two-live-sizes.md)         |Does the same peak mean the same needs? Not by itself: it includes tensors the collector has yet to free.        

## Guides and other uses

The running example: the four guides in `skills/`, and `examples/fit_trajectory.cr`, which recovers a ball's drag through 120 time steps. Decision EL.

Question                                      |In one line                                                                                                          
----------------------------------------------|---------------------------------------------------------------------------------------------------------------------
[Q-FL](q-fl-guides-for-people-and-agents.md)  |Why several narrow guides rather than one? A guide loads only when its task matches, and carries that job alone.     
[Q-FN](q-fn-a-simulation-is-a-deep-network.md)|Why is fitting through a simulation like training a deep network? Each time step is a layer sharing the same weights.

Q-C and Q-P were labels on a decision and a list, not questions, so they have no page; nor do Q-BQ, Q-BS and Q-CD, which were decisions, recorded in `DECISIONS.md`. Q-CK, Q-CM, Q-CW and Q-CZ were questions about preferences or decisions, recorded in `DECISIONS.md` where they led to one. After Q-DE, the labels Q-DA to Q-DG were reused in conversation for requests to run checks and for choices of what came next, recorded in `DECISIONS.md` where they led to one; the pages continue from Q-DH. After Q-DK, the labels Q-DL to Q-DY, Q-EL, Q-EU, Q-EY and Q-EZ were requests to run checks and choices of what came next, and Q-EC to Q-EJ and Q-EQ were not used; the pages continue from Q-DZ. Q-FG (staging the flash work in three PRs) and Q-FM (whether to draft the guides and an example) were choices of what came next, and Q-FJ (whether to go further than flash) is open. Q-GC (whether the profile's shape table hides rows that round to 0) was a choice of what came next. The labels from Q-FO to Q-GK, and Q-GO, were asked while 16-bit decoding was built and have no page yet.
