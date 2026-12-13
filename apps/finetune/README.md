# finetune

Fine-tunes a pretrained GPT-2 on a text file, built on tensomite. A run lives in its own directory, checkpoints as it goes, resumes where it stopped, and exports a model `apps/server` serves.

```sh
scripts/fetch_gpt2.sh                                    # GPT-2 small; `medium`, `large` or `xl` for larger
ops br finetune                                          # builds bin/release/finetune
bin/release/finetune --out runs/mine --data my-text.txt --device metal --steps 2000 --patience 5
bin/release/finetune --out runs/mine --device metal      # after an interruption: resumes
bin/release/server --model runs/mine/best                # serves the best weights
```

`ops run-finetune ARGS` builds and runs it in one step. `--device` picks `cpu`, `blas` (the default), `metal` on Apple Silicon, or `cuda` in a build with `-Dcuda`.

## A run

```mermaid
flowchart LR
    text["text file"] -->|"once"| tokens["tokens.bin: 16-bit ids, memory-mapped"]
    tokens --> train["first nine tenths: training windows"]
    tokens --> val["last tenth: fixed validation windows"]
    train --> step["step: batch from (seed, step), forward, loss, backward, AdamW"]
    step -->|"every --eval-every"| check["validation loss and a sample"]
    check -->|"new best"| best["best/"]
    check -->|"no new best in --patience checks"| stop["stop"]
    step -->|"every --checkpoint-every"| ckpt["checkpoint/: weights, AdamW's m and v, step"]
    ckpt -.->|"resume"| step
    step -->|"last step"| model["model/"]
    style ckpt stroke:#1971c2,stroke-width:3px
    style best stroke:#2b8a3e,stroke-width:3px
```

The run directory holds:

File or directory         |What it is                                                                                                         
--------------------------|-------------------------------------------------------------------------------------------------------------------
`settings.json`           |every setting, written by the first run; a resumed run reads it, and only `--device` and `--checkpoint-every` apply
`tokens.bin`, `split.json`|the text, tokenised once, and where its validation tenth begins                                                    
`checkpoint/`             |the weights, AdamW's state and the progress: step, best validation loss, checks since the best                     
`best/`                   |the weights at the best validation loss, with the tokeniser and config: a model directory                          
`model/`                  |the weights at the end, the same way                                                                               
`log.txt`                 |the lines printed, appended across resumes                                                                         

## A smaller model to serve

With `--quantize Q8_0`, each export also writes `model.gguf` beside `model.safetensors`: the same weights quantised, about a quarter of the size, with the attention heads in its metadata. `apps/server` serves a directory's `model.gguf` when it has one. The safetensors file stays, for resuming or fine-tuning further, and the model being trained is never quantised: the export reads its weights back and quantises the copy.

```sh
bin/release/finetune --out runs/mine --data my-text.txt --steps 2000 --quantize Q8_0
bin/release/server --model runs/mine/best                # serves best/model.gguf
```

The matrices take the format given and the embeddings `Q8_0`: GPT-2's token table is also its output head, and at 4 bits it ruins the model. Measured on GPT-2 small against its F32 predictions, on the last 8% of Tiny Shakespeare:

`--quantize`                         |Size  |KL divergence from F32, nats/token
-------------------------------------|------|----------------------------------
none (F32)                           |548 MB|0                                 
`Q8_0`                               |132 MB|0.001                             
`Q4_0`                               |90 MB |0.128                             
`Q4_0`, embeddings too (not exported)|      |3.31                              

Q8_0 is close to free; Q4_0 costs noticeably more. `bench/perplexity.cr --reference` measures a model's own (see "Quantised models" in `GUIDE.md`).

## Resuming exactly

A checkpoint holds the weights, AdamW's `m` and `v`, and the step. The rest of what decides the next step is already fixed. The batch of step *n* comes from a generator seeded with the run's seed and *n*, and so does its dropout, so no generator state needs saving. The learning rate is a function of the step and the settings. The text is the saved `tokens.bin`, not the text file, which may since have changed. So on one device, a run resumed from a checkpoint takes the same steps, to the bit, as one that never stopped; the specs check this. Each checkpoint is written to `checkpoint.new/` and then swapped in, so an interruption leaves one whole checkpoint.

## Settings

Option                          |Default         |Meaning                                                                                                            
--------------------------------|----------------|-------------------------------------------------------------------------------------------------------------------
`--model`                       |`models/gpt2`   |the pretrained GPT-2; its heads come from its `config.json`                                                        
`--data`                        |Tiny Shakespeare|the text to fine-tune on                                                                                           
`--batch`, `--context`          |8, 256          |sequences per step, and tokens per sequence                                                                        
`--steps`                       |1000            |training steps                                                                                                     
`--lr`, `--min-lr`, `--warmup`  |1e-4, 1e-5, 50  |a linear warm-up to the peak, then a cosine decay to the minimum                                                   
`--weight-decay`                |0.01            |AdamW's pull of the weights towards zero                                                                           
`--dropout`                     |0.1             |the share of activations zeroed at each training step, as GPT-2 was trained; 0 for none                            
`--eval-every`, `--eval-batches`|100, 8          |steps between validations, and batches in each                                                                     
`--patience`                    |0               |validations without a new best before stopping; 0 never stops early                                                
`--prompt`                      |a newline       |what each validation's sample continues                                                                            
`--quantize`                    |none            |also export `model.gguf`, its matrices in this block format, `Q8_0`, `Q4_0` or `Q4_1`, and its embeddings in `Q8_0`

**How long a run takes.** GPT-2 small at batch 8 × 256 trains at about 5,000 tokens/s on a GB10 and 2,700 on an M5 Pro, so a night is roughly 150M and 75M tokens. A small text is seen many times over: Tiny Shakespeare's 300K tokens would pass about 1,200 times in a night on the GB10. Set `--patience` so the run stops when validation stops improving, rather than memorising the text. On Tiny Shakespeare with GPT-2 small, the best validation loss came at step 200 without dropout and at step 500 with 0.1, which also kept validation loss nearly level for hundreds of steps after its best.

## Fine-tuning on code

`scripts/make_code_corpus.sh` writes the Crystal standard library's source, by default from the installed compiler, as one text: 1,646 files and 9.1 MB, or 4.1M GPT-2 tokens. Each file follows a `# File: path` line, in an order shuffled by a checksum of its path, so the validation tenth is whole files from every part of the library. `bench/code_eval.cr` then compares models on methods from those held-out files.

```sh
scripts/make_code_corpus.sh                              # data/crystal/input.txt
bin/release/finetune --out runs/crystal --data data/crystal/input.txt --device cuda \
  --batch 4 --context 512 --steps 6000 --eval-every 250 --patience 4 --prompt "  def"
crystal run --release -Dcuda bench/code_eval.cr -- --run runs/crystal --device cuda --verbose
```

The run uses the same 2,048 tokens a step as the default, but in windows of 512, since the evaluation's prompts and bodies run to 512 positions. 6,000 steps is about 3.3 passes over the training text.

For each method, the evaluation shows a model the file up to the `def` line, at most 320 tokens of it, and asks for a greedy completion of at most 192 tokens. It reports five things:

- **body loss:** the loss of the real body;
- **closes:** whether the completion reached an `end` at the `def`'s indent;
- **parses:** whether the file, with the completion in place, is valid Crystal according to `crystal tool format`;
- **first line:** whether the completion's first line matches the real one;
- **exact:** whether the whole completion matches the real body.

It doesn't check types: the compiler checks only the methods a program calls, so a type check of the file would pass any body.

GPT-2 large fine-tunes the same way, from `scripts/fetch_gpt2.sh large`, with a schedule that ends near where its validation loss peaks:

```sh
bin/release/finetune --out runs/crystal-large --model models/gpt2-large --data data/crystal/input.txt --device cuda \
  --batch 4 --context 512 --steps 3500 --lr 4e-5 --min-lr 4e-6 --eval-every 250 --patience 6 --checkpoint-every 500 --prompt "  def"
```

A step takes 2.7 s on the GB10, with about 34 GB of device memory. Measured on 200 methods, with `--methods 200`:

Model                                                   |Body loss|Closes|Parses|First line|Exact
--------------------------------------------------------|---------|------|------|----------|-----
GPT-2 small                                             |1.879    |26    |26    |2         |0    
small, fine-tuned 6,000 steps                           |0.934    |161   |159   |23        |2    
large, fine-tuned, 9,000-step schedule, stopped at 4,750|0.807    |174   |170   |14        |1    
large, fine-tuned 3,500 steps                           |0.786    |168   |165   |16        |2    
XL, fine-tuned 3,000 steps                              |0.764    |167   |165   |20        |5    

GPT-2 small mostly repeats comments or writes other languages. The fine-tuned models write Crystal's grammar, often with the wrong logic, and most of their misses are loops such as `builder.builder.builder…`. Large closes and parses more often and has the lower loss, but small matches more first lines: where only one matched, small copied the opening of a neighbouring method in the prompt more often than large, which writes plausible code of its own. `scripts/compare_first_lines.py EVAL.txt MODEL_A MODEL_B` lists those methods from the `--verbose` output.

Leave the trailing space off `--prompt`: GPT-2 attaches a space to the word after it, so a prompt ending in a lone space looks like indentation, and samples come out as spaces.

## Specs

```sh
crystal spec apps/finetune/spec
```

They train the tiny GPT-2 of `spec/fixtures/tiny_gpt2` on the CPU on a generated text: the corpus file, the learning-rate schedule, batches drawn from the seed and step alone, a resumed run equal bit for bit to an uninterrupted one, the loss falling, and the best weights kept and exported with early stopping.
