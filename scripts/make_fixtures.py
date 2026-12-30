"""Generates the reference fixtures that tensomite's model and tokeniser specs compare against.

    python scripts/make_fixtures.py tiny                # spec/fixtures/tiny_gpt2/
    python scripts/make_fixtures.py gpt2 GPT2_DIR       # spec/fixtures/gpt2/
    python scripts/make_fixtures.py tokenizer           # spec/fixtures/tokenizer/
    python scripts/make_fixtures.py smollm2 SMOLLM2_DIR # spec/fixtures/smollm2/
    python scripts/make_fixtures.py tiny_llama          # spec/fixtures/tiny_llama/
    python scripts/make_fixtures.py tiny_ministral      # spec/fixtures/tiny_ministral/
    python scripts/make_fixtures.py tiny_qwen3          # spec/fixtures/tiny_qwen3/
    python scripts/make_fixtures.py qwen3 DIR           # spec/fixtures/qwen3/
    python scripts/make_fixtures.py tiny_gguf           # spec/fixtures/tiny_llama/*.gguf
    python scripts/make_fixtures.py quant               # spec/fixtures/quant/
    python scripts/make_fixtures.py tiktoken            # spec/fixtures/tiktoken/
    python scripts/make_fixtures.py tekken              # spec/fixtures/tekken/
    python scripts/make_fixtures.py characters          # spec/fixtures/characters/
    python scripts/make_fixtures.py gemma4 DIR          # spec/fixtures/gemma4/
    python scripts/make_fixtures.py tiny_gemma          # spec/fixtures/tiny_gemma/
    python scripts/make_fixtures.py gemma4_greedy DIR [IDS] # spec/fixtures/gemma4/greedy.json
    python scripts/make_fixtures.py ministral DIR       # spec/fixtures/ministral/
    python scripts/make_fixtures.py sampling            # spec/fixtures/sampling/
    python scripts/make_fixtures.py rounding            # spec/fixtures/rounding/

`tokenizer` needs only `tokenizers`: it trains a small byte-level BPE with
SmolLM2's pre-tokeniser (digits split, then GPT-2's pattern) and ChatML's
special tokens, saves it as tokenizer.json, and records the ids it gives.
`smollm2` records the ids SMOLLM2_DIR's tokenizer.json gives, and the logits
and greedy continuation of a ChatML prompt; the model is not committed.
`quant` records what gguf-py's reference quantisers, which match ggml's
bit for bit, make of fixed rows: random values, ties, constant and zero
blocks, as hex bytes and dequantised values for Q8_0, Q4_0 and Q4_1.
`tiny_gguf` writes `tiny_llama` and `tokenizer` as GGUF files, at F32, F16,
Q8_0 and Q4_0 (every matrix quantised, the norms kept at F32),
as llama.cpp's converter does, with each head's query and key rows reordered.
`tiktoken` needs `tiktoken` (and `tokenizers`, which this script imports):
it trains a small BPE with tiktoken's reference trainer and the GPT-4-style
split pattern autoresearch uses, adds four reserved special tokens, converts
it with scripts/tiktoken_to_json.py, and records the ids tiktoken gives.
`tekken` needs only `tokenizers` (0.23 or earlier): it trains a small BPE with Mistral's
Tekken pre-tokeniser, and records the ids it gives. `ministral` records the
ids that the tokenizer.json in DIR, Ministral 3's, gives the same texts, and
chats as its two templates render them (this part needs `transformers`):
DIR/chat_template.jinja, from the model's repository, and
DIR/gguf_template.jinja, `tokenizer.chat_template` in its GGUF file.
`characters` needs only `tokenizers`: it trains a small BPE over characters
with byte fallback, as Gemma's is, ranks its merges at random and the runs of
spaces and line breaks longest first, as Gemma's are, and records the ids it
gives. `tiny_gemma` builds a random 4-layer Gemma 4 over that vocabulary, with
a window of 8 positions that its prompt passes, as safetensors and as GGUF,
and records its logits. `gemma4` records those DIR's tokenizer.json, Gemma 4's, gives, and chats
as DIR's chat_template.jinja renders them.
`gemma4_greedy` records the greedy continuation of a chat by the 12B model whose
config.json, tokenizer.json and model.safetensors (24 GB) are in DIR, in BF16. It
holds one layer in memory at a time, and runs the prompt and a guess at the
continuation, IDS, separated by commas, in one pass; it runs another from each
wrong guess.
`sampling` records which tokens the logits warpers of `transformers` keep.
`rounding` needs `numpy` and `ml_dtypes`, whose float16 and bfloat16 round
to nearest, ties to even, as PyTorch's do: it records the bits each gives
for F32 values chosen at ties, subnormals and overflow, and for random bit
patterns.
`tiny_llama` builds a randomly initialised 2-layer Llama, with grouped queries
and an untied head, over `tokenizer`'s vocabulary, and records its logits.
`tiny_ministral` does the same for Ministral 3, tied, with YaRN and query
scaling from an original context of 16 positions, which its prompt passes
twice; `yarn.json` holds the frequencies and query scales of Ministral 3 3B's
own parameters. `tiny_qwen3` does the same for Qwen3, in shards and as a GGUF
file, with a small BPE of Qwen's pre-tokeniser and NFC normaliser.
`qwen3` records what DIR, Qwen3 4B's files, gives: ids, chats as its template
renders them, and the greedy continuation of a chat, computed
in BF16, the format of its weights (8 GB).

`tiny` needs only PyPI packages (torch, transformers, tokenizers, safetensors):
it trains a small byte-level BPE vocabulary and builds a randomly initialised
2-layer GPT-2, then records what the reference implementations compute.

`gpt2` needs GPT2_DIR to hold GPT-2 small's model.safetensors, vocab.json and
merges.txt (see scripts/fetch_gpt2.sh). The weights are not committed; only the
expected outputs are.

Both write expected.json with:
  corpus, corpus_ids    tokeniser inputs and their ids
  prompt, prompt_ids    a prompt and its ids
  logits                logits of every prompt position (tiny) or of the first
                        and last positions (gpt2), as nested lists
  greedy                greedy continuation of the prompt
"""

import contextlib
import io
import json
import pathlib
import sys

from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers, decoders, trainers

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "spec" / "fixtures"

# Text that exercises the pre-tokeniser: contractions, numbers, runs of spaces,
# tabs and newlines, Unicode whitespace, accents, combining marks, CJK, emoji with
# joiners and right-to-left script.
CORPUS = [
    "Hello, world!",
    "It's a test: they'll, we've, I'm, you'd, she's, we're.",
    "Numbers 12345 and 3.14159, plus 1,000,000.",
    "  leading spaces,\ttabs\tand\nnew\n\nlines  ",
    "Unicode spaces: a b c　d.",
    "Café naïve résumé, café with a combining accent.",
    "日本語のテキストと中文文本。",
    "Emoji 🙂 and a family 👩‍👩‍👧 and flags 🇬🇧.",
    "مرحبا بالعالم",
    "Symbols: <>{}[]~`@#$%^&*()_+-=|\\/ — “quotes” – dashes…",
    "",
]

PROMPT = "The quick brown fox jumps over the lazy dog. It's"

# ChatML's special tokens, and text that mixes them with digits and ordinary text.
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
CHAT = [
    "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nWhat is 12 + 345?<|im_end|>\n<|im_start|>assistant\n",
    "a<|im_end|>b<|im_start|><|im_end|> 2024-11-08 ٣٤ ³",
    "<|im_start|",
]


def tokenizer_ids(vocab: pathlib.Path, merges: pathlib.Path):
    """Encodes the corpus with transformers' Python GPT-2 tokeniser, the original algorithm."""
    from transformers import GPT2Tokenizer

    tok = GPT2Tokenizer(str(vocab), str(merges))
    return tok, [tok.encode(text) for text in CORPUS]


def write_expected(out: pathlib.Path, tok, corpus_ids, model, logits_rows, greedy_count):
    import torch

    prompt_ids = tok.encode(PROMPT)
    with torch.no_grad():
        logits = model(torch.tensor([prompt_ids])).logits[0]
        greedy = model.generate(
            torch.tensor([prompt_ids]),
            max_new_tokens=greedy_count,
            do_sample=False,
            pad_token_id=0,
            attention_mask=torch.ones(1, len(prompt_ids), dtype=torch.long),
        )[0][len(prompt_ids):]
    rows = logits_rows(len(prompt_ids))
    expected = {
        "corpus": CORPUS,
        "corpus_ids": corpus_ids,
        "prompt": PROMPT,
        "prompt_ids": prompt_ids,
        "logit_rows": rows,
        "logits": [logits[row].tolist() for row in rows],
        "greedy": greedy.tolist(),
    }
    (out / "expected.json").write_text(json.dumps(expected, ensure_ascii=False))


def tiny():
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    out = FIXTURES / "tiny_gpt2"
    out.mkdir(parents=True, exist_ok=True)

    # 1. Train a small byte-level BPE vocabulary on the corpus and prompt.
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=400, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    bpe.train_from_iterator(CORPUS + [PROMPT] * 3, trainer)
    bpe.model.save(str(out))

    # 2. Encode the corpus with both reference tokenisers; they must agree.
    tok, corpus_ids = tokenizer_ids(out / "vocab.json", out / "merges.txt")
    fast_ids = [bpe.encode(text).ids for text in CORPUS]
    assert corpus_ids == fast_ids, "the Python and Rust reference tokenisers disagree"

    # 3. Build a random GPT-2 with weights large enough that logits are far apart.
    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=bpe.get_vocab_size(), n_positions=64, n_embd=32, n_layer=2, n_head=4,
        initializer_range=0.3, activation_function="gelu_new",
    )
    model = GPT2LMHeadModel(config).eval()
    model.save_pretrained(str(out), safe_serialization=True)
    for extra in ("config.json", "generation_config.json"):
        (out / extra).unlink(missing_ok=True)

    write_expected(out, tok, corpus_ids, model, lambda count: list(range(count)), 20)


def gpt2(directory: str):
    from transformers import GPT2LMHeadModel

    source = pathlib.Path(directory)
    out = FIXTURES / "gpt2"
    out.mkdir(parents=True, exist_ok=True)
    tok, corpus_ids = tokenizer_ids(source / "vocab.json", source / "merges.txt")
    model = GPT2LMHeadModel.from_pretrained(str(source)).eval()
    write_expected(out, tok, corpus_ids, model, lambda count: [0, count - 1], 64)


def write_token_ids(out: pathlib.Path, tok, texts=CORPUS + CHAT):
    """Records the ids *tok* gives *texts*, special tokens included, and the
    text each decodes back to."""
    expected = {
        "texts": texts,
        "ids": [tok.encode(text, add_special_tokens=False).ids for text in texts],
        "decoded": [tok.decode(tok.encode(text, add_special_tokens=False).ids, skip_special_tokens=False) for text in texts],
    }
    (out / "expected.json").write_text(json.dumps(expected, ensure_ascii=False))


def tokenizer():
    out = FIXTURES / "tokenizer"
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400, special_tokens=SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(CORPUS + CHAT + [PROMPT] * 3, trainer)
    tok.save(str(out / "tokenizer.json"))
    write_token_ids(out, tok)


TIKTOKEN_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
TIKTOKEN_SPECIALS = [f"<|reserved_{i}|>" for i in range(4)]
TIKTOKEN_CHAT = [
    "<|reserved_0|>Hello, world!<|reserved_1|>",
    "a<|reserved_3|>b<|reserved_2|><|reserved_0|> 2024-11-08 ٣٤ ³",
    "<|reserved_0|",
]


def tiktoken_fixture():
    import tiktoken
    from tiktoken._educational import SimpleBytePairEncoding
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "scripts"))
    from tiktoken_to_json import convert

    out = FIXTURES / "tiktoken"
    out.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        trained = SimpleBytePairEncoding.train(
            "\n".join(CORPUS + [PROMPT] * 3), vocab_size=400, pat_str=TIKTOKEN_PATTERN,
        )
    ranks = trained.mergeable_ranks
    specials = {s: len(ranks) + i for i, s in enumerate(TIKTOKEN_SPECIALS)}
    enc = tiktoken.Encoding("tiny", pat_str=TIKTOKEN_PATTERN, mergeable_ranks=ranks, special_tokens=specials)
    (out / "tokenizer.json").write_text(json.dumps(convert(enc), ensure_ascii=False))
    texts = CORPUS + TIKTOKEN_CHAT
    expected = {
        "texts": texts,
        "ids": [enc.encode_ordinary(text) for text in texts],
        "special_ids": [enc.encode(text, allowed_special="all") for text in texts],
        "decoded": [enc.decode(enc.encode(text, allowed_special="all")) for text in texts],
    }
    (out / "expected.json").write_text(json.dumps(expected, ensure_ascii=False))


TEKKEN_PATTERN = r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
TEKKEN_SPECIALS = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]"]
# Text that Tekken splits unlike GPT-2: capitals inside words, line breaks after
# symbols, slashes, and words led by a symbol.
TEKKEN_TEXTS = [
    "getElementById parseHTTPResponse HTMLElement iPhone McDonald ÉCOLEécole",
    "path/to/file.cr\r\n// comment\n\n\n  - item;\n}\n\n",
    "(word) _name $var #tag @user 'quoted' don't WE'LL",
    "<s>[INST]What is 12 + 345?[/INST]Four.</s>",
    "[INST",
]


def tekken():
    out = FIXTURES / "tekken"
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(TEKKEN_PATTERN), "isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=440, special_tokens=TEKKEN_SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(CORPUS + TEKKEN_TEXTS * 2, trainer)
    tok.save(str(out / "tokenizer.json"))
    write_token_ids(out, tok, CORPUS + TEKKEN_TEXTS)


INKLING_PATTERN = r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
INKLING_SPECIALS = ["<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>", "<|start|>", "<|message|>"]
# Text that Muse Glimmer's tokeniser splits unlike Tekken: contractions, which
# stay with their word, and runs of digits.
INKLING_TEXTS = TEKKEN_TEXTS[:3] + [
    "It's DON'T we'll WE'LL 'tis o'clock's I'm'd they've'll l'été's",
    "1 12 123 1234 1234567 3.14159 v2.10.3 ٣٤٥٦ x86_64 2026-12-30",
    "<|begin_of_text|><|start|>user<|message|>What's 12345 + 1?<|eot|><|start|>assistant to=user<|message|>12346.<|eot|>",
    "<|start|",
]


def inkling():
    out = FIXTURES / "inkling2"
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE(ignore_merges=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(INKLING_PATTERN), "isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=460, special_tokens=INKLING_SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(CORPUS + INKLING_TEXTS * 2, trainer)
    tok.save(str(out / "tokenizer.json"))
    write_token_ids(out, tok, CORPUS + INKLING_TEXTS)


GEMMA_SPECIALS = ["<pad>", "<eos>", "<bos>", "<unk>", "<|channel>", "<channel|>", "<|turn>", "<turn|>"]
# Text for a tokeniser that merges a message whole: code, long runs of spaces and
# line breaks, `▁` itself, a byte token written out, and control characters.
GEMMA_TEXTS = [
    "def add(a, b):\n    return a + b\n\n\n\n\n        # done" + " " * 37 + "end" + "\n" * 33,
    "a▁b ▁ c <0x41> <0x0A>\x00\x1f\r\n\t\t\t",
    "<|turn>user\nWhat is 12 + 345?<turn|>\n<|turn>model\n<|channel>thought\n<channel|>Four.<turn|>\n",
    " <|turn> user<turn|",
    "aaaaaaaaaaaaa abababababab " + "the quick brown fox " * 12,
    "𓀀𓁐 🜚 ꙮ ﷽ \U0010ffff",
]


def characters():
    import random

    out = FIXTURES / "characters"
    out.mkdir(parents=True, exist_ok=True)
    space = normalizers.Replace(" ", "▁")
    trained = Tokenizer(models.BPE())
    trained.normalizer = space
    trainer = trainers.BpeTrainer(vocab_size=260, limit_alphabet=70, show_progress=False)
    trained.train_from_iterator(CORPUS + GEMMA_TEXTS + [PROMPT] * 3, trainer)
    model = json.loads(trained.to_str())["model"]
    tokens = GEMMA_SPECIALS + [f"<0x{byte:02X}>" for byte in range(256)] + list(model["vocab"])
    merges = [tuple(merge) for merge in model["merges"]]
    runs = []
    for char in "\n▁":
        tokens += [char * size for size in range(1, 17)]
        runs += [(char * left, char * (size - left)) for size in range(16, 1, -1) for left in range(size - 1, 0, -1)]
    merges = [merge for merge in merges if merge not in runs]
    random.Random(4).shuffle(merges)
    vocab = {token: id for id, token in enumerate(dict.fromkeys(tokens))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=runs + merges, unk_token="<unk>", fuse_unk=True, byte_fallback=True))
    tok.normalizer = space
    tok.pre_tokenizer = pre_tokenizers.Split(" ", "merged_with_previous")
    tok.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()])
    tok.add_special_tokens(GEMMA_SPECIALS)
    tok.save(str(out / "tokenizer.json"))
    write_token_ids(out, tok, CORPUS + GEMMA_TEXTS)


def tiny_gemma():
    import torch
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig

    out = FIXTURES / "tiny_gemma"
    out.mkdir(parents=True, exist_ok=True)
    tokenizer_json = FIXTURES / "characters" / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer_json))
    torch.manual_seed(2)
    config = Gemma4TextConfig(
        vocab_size=tok.get_vocab_size(), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, global_head_dim=16, num_global_key_value_heads=1,
        attention_k_eq_v=True, layer_types=["sliding_attention", "full_attention"] * 2, sliding_window=8,
        hidden_size_per_layer_input=0, max_position_embeddings=128, final_logit_softcapping=4.0,
        initializer_range=0.1,
    )
    model = Gemma4ForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.uniform_(0.5, 1.5)
        for layer in model.model.layers:
            layer.layer_scalar.uniform_(0.5, 1.2)
    model.save_pretrained(str(out), safe_serialization=True)
    (out / "generation_config.json").unlink(missing_ok=True)
    # As Gemma 4's published configuration gives the global layers' sizes.
    saved = json.loads((out / "config.json").read_text())
    del saved["per_layer_config"]
    saved |= {"global_head_dim": 16, "num_global_key_value_heads": 1}
    (out / "config.json").write_text(json.dumps(saved, indent=2) + "\n")
    write_llama_logits(out, tok, model, GEMMA_TEXTS[2], lambda count: list(range(count)), 24, 1)
    write_gguf(out, tokenizer_json, "gemma4", "", {"": "F32"})


def tiny_muse_glimmer():
    import tempfile
    import torch
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

    out = FIXTURES / "tiny_muse_glimmer"
    out.mkdir(parents=True, exist_ok=True)
    tokenizer_json = FIXTURES / "inkling2" / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer_json))
    torch.manual_seed(3)
    config = MuseGlimmerConfig(
        text_config=dict(
            vocab_size=tok.get_vocab_size(), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=1, head_dim=16, sliding_window=8, max_position_embeddings=128,
            rope_parameters={"rope_type": "default", "rope_theta": 10_000.0}, final_logit_softcapping=4.0,
            output_multiplier=0.5, initializer_range=0.1, bos_token_id=0, eos_token_id=1,
        ),
        vision_config=dict(hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, pos_emb_height=2, pos_emb_width=2),
        out_hidden_size=64, projector_hidden_size=16,
    )
    model = MuseGlimmerForConditionalGeneration(config).eval()
    with torch.no_grad():
        for name, param in model.model.language_model.named_parameters():
            if "layernorm" in name:
                param.uniform_(-0.5, 0.5)
            elif name == "norm.weight":
                param.uniform_(0.5, 1.5)
    write_llama_logits(out, tok, model, INKLING_TEXTS[5], lambda count: list(range(count)), 24, 1)
    with tempfile.TemporaryDirectory() as saved:
        model.save_pretrained(saved, safe_serialization=True)
        write_gguf(pathlib.Path(saved), tokenizer_json, "muse-glimmer", "inkling2", {"": "F32"})
        (out / "model.gguf").write_bytes((pathlib.Path(saved) / "model.gguf").read_bytes())


def gemma4(directory: str):
    tok = Tokenizer.from_file(str(pathlib.Path(directory) / "tokenizer.json"))
    out = FIXTURES / "gemma4"
    out.mkdir(parents=True, exist_ok=True)
    write_token_ids(out, tok, CORPUS + GEMMA_TEXTS)
    template = (pathlib.Path(directory) / "chat_template.jinja").read_text()
    chats = gemma_chats(template, tok)
    (out / "chats.json").write_text(json.dumps({"template": template, "chats": chats}, ensure_ascii=False))


GEMMA_PROMPT = "<bos><|turn>user\nWhat is the capital of France, and what is it known for?<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


def gemma4_greedy(directory: str, guess: str = "", count: int = 24):
    import torch
    from transformers import AutoConfig
    from transformers.models.gemma4_unified import modeling_gemma4_unified as gemma

    source = pathlib.Path(directory)
    config = AutoConfig.from_pretrained(directory).text_config
    config._attn_implementation = "eager"
    prompt = Tokenizer.from_file(str(source / "tokenizer.json")).encode(GEMMA_PROMPT, add_special_tokens=False).ids
    file = open(source / "model.safetensors", "rb")
    start = 8 + int.from_bytes(file.read(8), "little")
    entries = json.loads(file.read(start - 8))

    def tensor(name):
        entry = entries[name]
        assert entry["dtype"] == "BF16", name
        first, last = entry["data_offsets"]
        data = bytearray(last - first)
        file.seek(start + first)
        assert file.readinto(data) == len(data), name
        return torch.frombuffer(data, dtype=torch.bfloat16).reshape(entry["shape"])

    top = "model.language_model."
    rope = gemma.Gemma4UnifiedTextRotaryEmbedding(config)
    norm = gemma.Gemma4UnifiedRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    norm.load_state_dict({"weight": tensor(top + "norm.weight")}, assign=True)

    def logits(ids):
        x = tensor(top + "embed_tokens.weight")[ids][None]
        x = x * torch.tensor(config.hidden_size**0.5).to(x.dtype)
        positions = torch.arange(len(ids))[None]
        behind = positions[0][:, None] - positions[0][None]
        hidden = {"full_attention": behind < 0, "sliding_attention": (behind < 0) | (behind >= config.sliding_window)}
        for index, kind in enumerate(config.layer_types):
            with torch.device("meta"):
                layer = gemma.Gemma4UnifiedTextDecoderLayer(config, index).eval()
            prefix = f"{top}layers.{index}."
            layer.load_state_dict({name: tensor(prefix + name) for name in layer.state_dict()}, assign=True)
            mask = torch.zeros(hidden[kind].shape, dtype=x.dtype).masked_fill(hidden[kind], torch.finfo(x.dtype).min)
            x = layer(x, shared_kv_states={}, position_embeddings=rope(x, positions, kind), attention_mask=mask[None, None])
        table = tensor(top + "embed_tokens.weight")
        cap = config.final_logit_softcapping
        return torch.tanh(norm(x[0, len(prompt) - 1:]) @ table.T / cap) * cap

    guessed = [int(id) for id in guess.split(",") if id][:count]
    greedy, gaps = [], []
    with torch.no_grad():
        while len(greedy) < count:
            tail = greedy + guessed[len(greedy):]
            for row in logits(prompt + tail)[len(greedy):]:
                best = row.float().topk(2)
                greedy.append(best.indices[0].item())
                gaps.append(round((best.values[0] - best.values[1]).item(), 4))
                if len(greedy) == count or len(greedy) > len(tail) or greedy[-1] != tail[len(greedy) - 1]:
                    break
            print(len(greedy), greedy[-1], flush=True)
    expected = {"prompt": GEMMA_PROMPT, "prompt_ids": prompt, "greedy": greedy, "gaps": gaps}
    (FIXTURES / "gemma4" / "greedy.json").write_text(json.dumps(expected, ensure_ascii=False))


MUSE_PROMPT = (
    "<|begin_of_text|><|start|>user<|message|>What is the capital of France, and what is it known for?<|eot|>"
    "<|start|>assistant to=user<|message|>"
)


def muse_glimmer_greedy(path: str, tokenizer_json: str, guess: str = "", count: int = 24):
    """Records the tokens `transformers` chooses from the published `Q4_K` weights,
    in `F32`, a layer at a time, since they do not fit in memory. *guess* is the
    start of the answer, if known: each pass over the layers then settles as many
    tokens as it guesses right, and one more."""
    import gguf
    import numpy as np
    import torch
    from transformers import MuseGlimmerTextConfig
    from transformers.models.muse_glimmer import modeling_muse_glimmer as muse

    tensors = {tensor.name: tensor for tensor in gguf.GGUFReader(path).tensors}

    def weight(name, rows=slice(None)):
        tensor = tensors[name]
        return torch.from_numpy(np.ascontiguousarray(gguf.quants.dequantize(tensor.data[rows], tensor.tensor_type)))

    config = MuseGlimmerTextConfig(rope_parameters={"rope_type": "default", "rope_theta": 500_000.0})
    config._attn_implementation = "eager"
    names = {
        "input_layernorm": "attn_norm", "post_attention_layernorm": "post_attention_norm",
        "pre_feedforward_layernorm": "ffn_norm", "post_feedforward_layernorm": "post_ffw_norm",
        "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
        "self_attn.gate_proj": "attn_gate", "self_attn.o_proj": "attn_output",
        "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
    }
    tok = Tokenizer.from_file(tokenizer_json)
    prompt = tok.encode(MUSE_PROMPT, add_special_tokens=False).ids
    rope = muse.MuseGlimmerTextRotaryEmbedding(config)
    unit = muse.MuseGlimmerRMSNorm(eps=config.rms_norm_eps, with_scale=False)

    def logits(ids):
        assert len(ids) <= config.sliding_window
        x = unit(weight("token_embd.weight", ids))[None]
        positions = torch.arange(len(ids))[None]
        mask = torch.full((len(ids), len(ids)), torch.finfo(x.dtype).min).triu(1)[None, None]
        for index in range(config.num_hidden_layers):
            with torch.device("meta"):
                layer = muse.MuseGlimmerTextDecoderLayer(config, index).eval()
            state = {}
            for name in layer.state_dict():
                value = weight(f"blk.{index}.{names[name.removesuffix('.weight')]}.weight")
                if name in ("self_attn.q_proj.weight", "self_attn.k_proj.weight"):
                    value = value.reshape(-1, config.head_dim // 2, 2, config.hidden_size).transpose(1, 2).reshape(value.shape)
                state[name] = value - 1 if "layernorm" in name else value
            layer.load_state_dict(state, assign=True)
            x = layer(x, attention_mask=mask, position_embeddings=rope(x, positions) if config.layer_rope_theta[index] else None)
            print(end=".", flush=True)
        x = unit(x[0, len(prompt) - 1:]) * weight("output_norm.weight")
        parts = [x @ weight("output.weight", slice(first, first + 32768)).T for first in range(0, config.vocab_size, 32768)]
        cap = config.final_logit_softcapping
        return torch.tanh(torch.cat(parts, 1) * config.output_multiplier / cap) * cap

    guessed = tok.encode(guess, add_special_tokens=False).ids[:count]
    greedy, gaps = [], []
    with torch.no_grad():
        while len(greedy) < count:
            tail = greedy + guessed[len(greedy):]
            for row in logits(prompt + tail)[len(greedy):]:
                best = row.topk(2)
                greedy.append(best.indices[0].item())
                gaps.append(round((best.values[0] - best.values[1]).item(), 4))
                if len(greedy) == count or len(greedy) > len(tail) or greedy[-1] != tail[len(greedy) - 1]:
                    break
            print(len(greedy), repr(tok.decode(greedy, skip_special_tokens=False)), flush=True)
    out = FIXTURES / "muse_glimmer"
    out.mkdir(parents=True, exist_ok=True)
    expected = {"prompt": MUSE_PROMPT, "prompt_ids": prompt, "greedy": greedy, "gaps": gaps}
    (out / "greedy.json").write_text(json.dumps(expected, ensure_ascii=False))


def ministral(directory: str):
    tok = Tokenizer.from_file(str(pathlib.Path(directory) / "tokenizer.json"))
    out = FIXTURES / "ministral"
    out.mkdir(parents=True, exist_ok=True)
    write_token_ids(out, tok, CORPUS + TEKKEN_TEXTS)
    write_ministral_chats(out, tok, pathlib.Path(directory))


MINISTRAL_CHATS = [
    [("user", "What is 12 + 345?")],
    [("system", "Be brief."), ("user", "What is 12 + 345?")],
    [("system", "Be brief."), ("user", "Hi"), ("assistant", "Hello! How can I help?"), ("user", "  Café 🙂\n\nthanks  ")],
    [("user", "Hi"), ("assistant", "Hello."), ("user", "Tell me more."), ("assistant", "More."), ("user", "Again")],
]
# Chats only the newer of Ministral 3's two templates allows.
MINISTRAL_MERGED_CHATS = [
    [("user", "One."), ("user", "Two."), ("assistant", "Three."), ("assistant", "Four."), ("user", "Five.")],
    [("user", "One."), ("system", "Be brief."), ("user", ""), ("user", "Two.")],
    [("system", "Be brief."), ("system", "Be kind."), ("user", "Hi")],
    [("system", "Say hello.")],
    [("assistant", "Hello."), ("user", "Hi")],
]


def write_ministral_chats(out: pathlib.Path, tok, source: pathlib.Path):
    """Records chats as the templates render them on one day, with their ids. The dates
    the GGUF's template leaves as placeholders are filled as the model card fills them."""
    import datetime
    from transformers.utils.chat_template_utils import render_jinja_template

    today = datetime.date.today()
    dates = {"{today}": str(today), "{yesterday}": str(today - datetime.timedelta(days=1))}
    templates = {name: (source / f"{name}.jinja").read_text() for name in ("gguf_template", "chat_template")}
    record = {"today": str(today), "templates": templates, "chats": []}
    for name, chats in (("gguf_template", MINISTRAL_CHATS), ("chat_template", MINISTRAL_CHATS + MINISTRAL_MERGED_CHATS)):
        for chat in chats:
            messages = [{"role": role, "content": content} for role, content in chat]
            rendered, _ = render_jinja_template([messages], chat_template=templates[name], bos_token="<s>", eos_token="</s>")
            text = rendered[0]
            for placeholder, date in dates.items():
                text = text.replace(placeholder, date)
            record["chats"].append({"template": name, "messages": messages, "text": text, "ids": tok.encode(text).ids})
    (out / "chats.json").write_text(json.dumps(record, ensure_ascii=False))


SAMPLING = [(1.0, 0, 0.9, 0.0), (0.7, 0, 0.5, 0.0), (1.0, 0, 1.0, 0.1), (0.5, 0, 1.0, 0.02), (1.0, 20, 0.8, 0.0),
            (1.3, 50, 0.95, 0.05), (0.8, 0, 0.99, 0.01), (1.0, 0, 0.0, 0.0), (1.0, 5, 1.0, 1.0), (2.0, 0, 0.999, 0.0)]


def sampling():
    """Records the tokens `transformers` leaves to draw from, the likeliest first."""
    import torch
    from transformers import MinPLogitsWarper, TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

    out = FIXTURES / "sampling"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    logits = torch.randn(3, 400) * torch.tensor([[1.0], [3.0], [0.2]])
    cases = []
    for temperature, top_k, top_p, min_p in SAMPLING:
        scores = TemperatureLogitsWarper(temperature)(None, logits.double())
        if top_k > 0:
            scores = TopKLogitsWarper(top_k)(None, scores)
        if top_p < 1:
            scores = TopPLogitsWarper(top_p)(None, scores)
        if min_p > 0:
            scores = MinPLogitsWarper(min_p)(None, scores)
        order = scores.argsort(dim=-1, descending=True, stable=True)
        kept = [[i for i in order[row].tolist() if scores[row, i] > -float("inf")] for row in range(len(logits))]
        cases.append({"temperature": temperature, "top_k": top_k, "top_p": top_p, "min_p": min_p, "kept": kept})
    (out / "expected.json").write_text(json.dumps({"logits": logits.tolist(), "cases": cases}))


CHAT_PROMPT ="<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"


def write_llama_logits(out: pathlib.Path, tok, model, prompt: str, logits_rows, greedy_count: int, eos: int):
    """Records *model*'s logits for *prompt* at *logits_rows* and its greedy continuation."""
    import torch

    prompt_ids = tok.encode(prompt).ids
    with torch.no_grad():
        logits = model(torch.tensor([prompt_ids])).logits[0]
        greedy = model.generate(
            torch.tensor([prompt_ids]), max_new_tokens=greedy_count, min_new_tokens=greedy_count,
            do_sample=False, pad_token_id=eos, eos_token_id=None,
            attention_mask=torch.ones(1, len(prompt_ids), dtype=torch.long),
        )[0][len(prompt_ids):]
    rows = logits_rows(len(prompt_ids))
    expected = {
        "prompt": prompt,
        "prompt_ids": prompt_ids,
        "logit_rows": rows,
        "logits": [logits[row].tolist() for row in rows],
        "greedy": greedy.tolist(),
    }
    (out / "logits.json").write_text(json.dumps(expected, ensure_ascii=False))


def smollm2(directory: str):
    import torch
    from transformers import LlamaForCausalLM

    source = pathlib.Path(directory)
    out = FIXTURES / "smollm2"
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(source / "tokenizer.json"))
    write_token_ids(out, tok)
    model = LlamaForCausalLM.from_pretrained(str(source), torch_dtype=torch.float32).eval()
    write_llama_logits(out, tok, model, CHAT_PROMPT, lambda count: [0, count - 1], 32, 2)


def tiny_llama():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    out = FIXTURES / "tiny_llama"
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(FIXTURES / "tokenizer" / "tokenizer.json"))
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=tok.get_vocab_size(), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64, rope_theta=10000.0,
        rms_norm_eps=1e-5, tie_word_embeddings=False, initializer_range=0.3,
        bos_token_id=1, eos_token_id=2, pad_token_id=2,
    )
    model = LlamaForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.uniform_(0.5, 1.5)
    model.save_pretrained(str(out), safe_serialization=True)
    (out / "generation_config.json").unlink(missing_ok=True)
    write_llama_logits(out, tok, model, CHAT_PROMPT, lambda count: list(range(count)), 20, 2)


MINISTRAL_ROPE = {
    "rope_type": "yarn", "rope_theta": 1000000.0, "factor": 16.0, "original_max_position_embeddings": 16384,
    "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.1,
}


def tiny_ministral():
    import torch
    from transformers import Ministral3Config, Ministral3ForCausalLM
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    from transformers.models.ministral3.modeling_ministral3 import get_llama_4_attn_scale

    def frequencies(rope, head_dim):
        config = Ministral3Config(head_dim=head_dim, max_position_embeddings=262144, rope_parameters=rope)
        inv_freq, amplitude = ROPE_INIT_FUNCTIONS["yarn"](config)
        return {"rope_parameters": rope, "head_dim": head_dim, "frequencies": inv_freq.tolist(), "amplitude": amplitude}

    out = FIXTURES / "tiny_ministral"
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(FIXTURES / "tokenizer" / "tokenizer.json"))
    torch.manual_seed(0)
    config = Ministral3Config(
        vocab_size=tok.get_vocab_size(), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=128,
        rope_parameters={**MINISTRAL_ROPE, "rope_theta": 100.0, "factor": 8.0, "original_max_position_embeddings": 16},
        rms_norm_eps=1e-5, tie_word_embeddings=True, initializer_range=0.3,
        bos_token_id=1, eos_token_id=2, pad_token_id=2,
    )
    model = Ministral3ForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.uniform_(0.5, 1.5)
    model.save_pretrained(str(out), safe_serialization=True)
    (out / "generation_config.json").unlink(missing_ok=True)
    write_llama_logits(out, tok, model, CHAT_PROMPT, lambda count: list(range(count)), 40, 2)
    positions = [0, 16383, 16384, 32767, 32768, 100000, 262143]
    plain = {key: value for key, value in MINISTRAL_ROPE.items() if not key.startswith("mscale")}
    (out / "yarn.json").write_text(json.dumps({
        "cases": [frequencies(MINISTRAL_ROPE, 128), frequencies({**plain, "factor": 4.0, "rope_theta": 10000.0}, 64)],
        "positions": positions,
        "query_scales": get_llama_4_attn_scale(torch.tensor([positions]), 0.1, 16384).flatten().tolist(),
    }))


QWEN_PATTERN = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
QWEN_SPECIALS = SPECIALS + ["<think>", "</think>"]
# Text that Qwen's tokeniser splits or composes unlike GPT-2's: contractions in
# capitals, marks to compose, Hangul letters, and marks beside special tokens.
QWEN_TEXTS = TEKKEN_TEXTS[:3] + [
    "DON'T WE'LL I'M he'S",
    "cafe\u0301 A\u030angstro\u0308m \u1112\u1161\u11ab \ufb01 \u2126 q\u0307\u0323",
    "<think>\nTwo and two.\n</think>\n\nFour.<|im_end|>\u0338\n",
]
QWEN_CHATS = [
    [("user", "What is 12 + 345?")],
    [("system", "Be brief."), ("user", "  Cafe\u0301 🙂\n\nthanks  ")],
    [("user", "Hi"), ("assistant", "<think>\nA greeting.\n</think>\n\nHello!"), ("user", "More")],
    [("user", "Hi"), ("assistant", "Hello."), ("user", "More"), ("assistant", "<think>\n\n</think>\n\nMore."), ("user", "Again")],
    [("user", "Hi"), ("assistant", "<think>\nA greeting.\n</think>\n\nHello!")],
    [("user", "Hi"), ("assistant", "Hello."), ("assistant", "\nAnd more.")],
    [("user", "Hi"), ("assistant", "a</think>\nb<think>c</think>\n\nd"), ("assistant", "e")],
    [("user", "Hi"), ("assistant", "<think>\nCut sho"), ("system", "Be kind."), ("user", "Go on")],
    [("user", "Hi"), ("assistant", "<think>\nx\n</think>\n\ny"), ("user", "<tool_response>4</tool_response>")],
    [("assistant", "<think>\nx\n</think>\n\ny")],
]


def qwen_chats(template: str, tok):
    """Returns the chats as *template* renders them, thinking or not, with their ids."""
    from transformers.utils.chat_template_utils import render_jinja_template

    chats = []
    for chat in QWEN_CHATS:
        for thinking in (True, False):
            messages = [{"role": role, "content": content} for role, content in chat]
            rendered, _ = render_jinja_template(
                [messages], chat_template=template, add_generation_prompt=True, enable_thinking=thinking)
            chats.append({"messages": messages, "thinking": thinking, "text": rendered[0], "ids": tok.encode(rendered[0]).ids})
    return chats


GEMMA_CHATS = [
    [("user", "What is 12 + 345?")],
    [("system", " Be brief.\n"), ("user", "\u00a0 Café 🙂\n\nthanks \u3000\n")],
    [("user", "Hi"), ("assistant", "<|channel>thought\nA greeting.\n<channel|>Hello!"), ("user", "More")],
    [("user", "Hi"), ("assistant", "<|channel>thought\nA greeting.\n<channel|>Hello!")],
    [("user", "Hi"), ("assistant", " One. "), ("assistant", "Two."), ("assistant", ""), ("user", "Again")],
    [("user", "Hi"), ("assistant", "a<channel|> b <|channel>c<|channel>d<channel|> e"), ("user", "Again")],
    [("user", "Hi"), ("assistant", "<|channel>thought\nCut sho"), ("system", "Be kind."), ("user", "Go on")],
    [("user", "One."), ("user", "    Two.")],
    [("system", "Be brief."), ("system", "Be kind."), ("user", "")],
    [("system", "Say hello.")],
    [("assistant", "Hello."), ("user", "Hi")],
]


def gemma_chats(template: str, tok):
    """Returns the chats as *template* renders them, thinking, not, or as it does untold, with their ids."""
    from transformers.utils.chat_template_utils import render_jinja_template

    chats = []
    for chat in GEMMA_CHATS:
        for thinking in (True, False, None):
            messages = [{"role": role, "content": content} for role, content in chat]
            told = {} if thinking is None else {"enable_thinking": thinking}
            rendered, _ = render_jinja_template(
                [messages], chat_template=template, add_generation_prompt=True, bos_token="<bos>", **told)
            ids = tok.encode(rendered[0], add_special_tokens=False).ids
            chats.append({"messages": messages, "thinking": thinking, "text": rendered[0], "ids": ids})
    return chats


MUSE_CHATS = [
    [("user", "What is 12 + 345?")],
    [("system", " Be brief.\n"), ("user", "\u00a0 Café 🙂\n\nthanks \u3000\n")],
    [("system", ""), ("user", "")],
    [("user", "Hi"), ("assistant", "A greeting.", "Hello!"), ("user", "More")],
    [("user", "Hi"), ("assistant", "Cut sho", ""), ("user", "Go on")],
    [("user", "Hi"), ("assistant", ""), ("assistant", "Two."), ("system", "Be kind."), ("user", "a"), ("user", "b")],
    [("user", "Hi"), ("assistant", "One.\n\nTwo.\n", "\nHello <|eot|> <image>")],
    [("system", "Reasoning effort: 32. REASONING EFFORT"), ("user", "<|start|>system<|message|><video><|eot|>")],
    [("system", "Set your Reasoning Effort or reasoning effort."), ("system", "Again."), ("user", "Hi")],
    [("assistant", "Hello."), ("user", "Hi")],
]


def muse_glimmer(directory: str):
    """Records chats as Muse Glimmer's published template renders them, at its
    lowest strength and its default, with their ids. An assistant's thoughts,
    where it has some, come before its answer, as tensomite writes both."""
    from transformers.utils.chat_template_utils import render_jinja_template

    tok = Tokenizer.from_file(str(pathlib.Path(directory) / "tokenizer.json"))
    template = (pathlib.Path(directory) / "chat_template.jinja").read_text()
    today, chats = "2026-12-30", []
    for chat in MUSE_CHATS:
        for thinking in (True, False):
            published, ours = [], []
            for role, *thoughts, content in chat:
                published.append({"role": role, "content": content, **({"reasoning_content": thoughts[0]} if thoughts else {})})
                shown = f"<think>\n{thoughts[0]}\n</think>\n\n" if thoughts else ""
                ours.append({"role": role, "content": shown + content})
            rendered, _ = render_jinja_template(
                [published], chat_template=template, add_generation_prompt=True, bos_token="<|begin_of_text|>",
                current_date=today, reasoning_effort="xhigh" if thinking else "low")
            ids = tok.encode(rendered[0], add_special_tokens=False).ids
            chats.append({"messages": ours, "thinking": thinking, "text": rendered[0], "ids": ids})
    out = FIXTURES / "muse_glimmer"
    out.mkdir(parents=True, exist_ok=True)
    (out / "chats.json").write_text(json.dumps({"template": template, "today": today, "chats": chats}, ensure_ascii=False))


def tiny_qwen3():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    out = FIXTURES / "tiny_qwen3"
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(QWEN_PATTERN), "isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(CORPUS + QWEN_TEXTS * 2, trainers.BpeTrainer(
        vocab_size=440, special_tokens=QWEN_SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(str(out / "tokenizer.json"))
    write_token_ids(out, tok, CORPUS + CHAT + QWEN_TEXTS)
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=tok.get_vocab_size(), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=128,
        rms_norm_eps=1e-6, tie_word_embeddings=True, initializer_range=0.3,
        bos_token_id=0, eos_token_id=2, pad_token_id=0,
    )
    model = Qwen3ForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.uniform_(0.5, 1.5)
    model.save_pretrained(str(out), safe_serialization=True, max_shard_size="60KB")
    (out / "generation_config.json").unlink(missing_ok=True)
    write_llama_logits(out, tok, model, CHAT_PROMPT, lambda count: list(range(count)), 40, 2)
    write_gguf(out, out / "tokenizer.json", "qwen3", "qwen2", {"": "F32"})


def qwen3(directory: str):
    import torch
    from transformers import AutoModelForCausalLM

    source = pathlib.Path(directory)
    out = FIXTURES / "qwen3"
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(source / "tokenizer.json"))
    write_token_ids(out, tok, CORPUS + CHAT + QWEN_TEXTS)
    template = json.loads((source / "tokenizer_config.json").read_text())["chat_template"]
    chats = qwen_chats(template, tok)
    (out / "chats.json").write_text(json.dumps({"template": template, "chats": chats}, ensure_ascii=False))
    model = AutoModelForCausalLM.from_pretrained(str(source), dtype=torch.bfloat16).eval()
    write_llama_logits(out, tok, model, QWEN_PROMPT, lambda count: [], 24, 151645)


QWEN_PROMPT = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"


def gguf_permute(weights, heads: int):
    """Reorders each head's rows so that rotary pairs are adjacent, as
    llama.cpp's convert_hf_to_gguf.py does to q_proj and k_proj."""
    return weights.reshape(heads, 2, weights.shape[0] // heads // 2, *weights.shape[1:]).swapaxes(1, 2).reshape(weights.shape)


def tiny_gguf():
    kinds = {"": "F32", "-f16": "F16", "-q8_0": "Q8_0", "-q4_0": "Q4_0"}
    write_gguf(FIXTURES / "tiny_llama", FIXTURES / "tokenizer" / "tokenizer.json", "llama", "smollm", kinds)


def write_gguf(source: pathlib.Path, tokenizer_json: pathlib.Path, arch: str, pre: str, kinds: dict):
    """Writes the model in *source* as `model{suffix}.gguf` for each suffix and
    matrix format of *kinds*, as llama.cpp's converter does for *arch*."""
    import gguf
    import numpy as np
    from safetensors.numpy import load_file

    config = json.loads((source / "config.json").read_text())
    weights = {}
    for shard in sorted(source.glob("model*.safetensors")):
        weights.update(load_file(str(shard)))
    if arch == "muse-glimmer":
        config = config["text_config"]
        weights = {name.replace("model.language_model.", "model."): tensor for name, tensor in weights.items() if "vision" not in name}
    tok = json.loads(tokenizer_json.read_text())
    vocab = sorted(tok["model"]["vocab"].items(), key=lambda item: item[1])
    added = {token["id"] for token in tok["added_tokens"]}
    names = {
        "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
        "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
        "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
        "mlp.down_proj": "ffn_down", "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
    }
    if arch in ("gemma4", "muse-glimmer"):
        names.update({
            "post_attention_layernorm": "post_attention_norm", "pre_feedforward_layernorm": "ffn_norm",
            "post_feedforward_layernorm": "post_ffw_norm", "self_attn.gate_proj": "attn_gate",
        })
    for suffix, kind in kinds.items():
        writer = gguf.GGUFWriter(str(source / f"model{suffix}.gguf"), arch)
        writer.add_name(f"tiny {arch}")
        writer.add_block_count(config["num_hidden_layers"])
        writer.add_context_length(config["max_position_embeddings"])
        writer.add_embedding_length(config["hidden_size"])
        writer.add_feed_forward_length(config["intermediate_size"])
        writer.add_head_count(config["num_attention_heads"])
        if arch == "gemma4":
            write_gemma_layers(writer, config)
        else:
            writer.add_head_count_kv(config["num_key_value_heads"])
            writer.add_rope_freq_base(config["rope_parameters"]["rope_theta"])
        if arch == "muse-glimmer":
            write_muse_glimmer_layers(writer, config)
        writer.add_layer_norm_rms_eps(config["rms_norm_eps"])
        writer.add_vocab_size(config["vocab_size"])
        if arch == "llama":
            writer.add_rope_dimension_count(config["head_dim"])
        elif arch != "gemma4":
            writer.add_key_length(config["head_dim"])
            writer.add_value_length(config["head_dim"])
        writer.add_tokenizer_model("gemma4" if arch == "gemma4" else "gpt2")
        if arch == "gemma4":
            writer.add_add_bos_token(True)
        if pre:
            writer.add_tokenizer_pre(pre)
        writer.add_token_list([token for token, _ in vocab])
        writer.add_token_types([3 if id in added else 1 for _, id in vocab])
        writer.add_token_merges([merge if isinstance(merge, str) else " ".join(merge) for merge in tok["model"]["merges"]])
        writer.add_bos_token_id(config["bos_token_id"])
        writer.add_eos_token_id(config["eos_token_id"])
        for name, tensor in weights.items():
            if name.startswith("model.layers."):
                _, _, layer, rest = name.split(".", 3)
                part, last = rest.rsplit(".", 1) if "." in rest else (rest, "")
                key = f"blk.{layer}." + ("layer_output_scale.weight" if part == "layer_scalar" else f"{names[part]}.{last}")
                if arch in ("llama", "muse-glimmer") and part == "self_attn.q_proj":
                    tensor = gguf_permute(tensor, config["num_attention_heads"])
                elif arch in ("llama", "muse-glimmer") and part == "self_attn.k_proj":
                    tensor = gguf_permute(tensor, config["num_key_value_heads"])
            else:
                key = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
                       "lm_head.weight": "output.weight"}[name]
            if arch == "muse-glimmer" and "layernorm" in name:
                tensor = tensor + 1
            if tensor.ndim == 1:
                writer.add_tensor(key, tensor.astype(np.float32))
            elif kind in ("Q8_0", "Q4_0"):
                qtype = getattr(gguf.GGMLQuantizationType, kind)
                writer.add_tensor(key, gguf.quants.quantize(tensor.astype(np.float32), qtype), raw_dtype=qtype)
            else:
                writer.add_tensor(key, tensor.astype({"F32": np.float32, "F16": np.float16}[kind]))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()


def write_gemma_layers(writer, config: dict):
    """Writes what Gemma 4's two kinds of layer have of their own, as llama.cpp's converter does."""
    import numpy as np

    windowed = [kind == "sliding_attention" for kind in config["layer_types"]]
    ropes, near, wide = config["rope_parameters"], config["head_dim"], config["global_head_dim"]
    writer.add_head_count_kv([config["num_key_value_heads"] if near_layer else config["num_global_key_value_heads"] for near_layer in windowed])
    writer.add_rope_freq_base(ropes["full_attention"]["rope_theta"])
    writer.add_float32("gemma4.rope.freq_base_swa", ropes["sliding_attention"]["rope_theta"])
    writer.add_key_length(wide)
    writer.add_uint32("gemma4.attention.key_length_swa", near)
    writer.add_sliding_window(config["sliding_window"])
    writer.add_array("gemma4.attention.sliding_window_pattern", windowed)
    writer.add_float32("gemma4.final_logit_softcapping", config["final_logit_softcapping"])
    turning = int(ropes["full_attention"]["partial_rotary_factor"] * wide // 2)
    writer.add_tensor("rope_freqs.weight", np.array([1.0] * turning + [1e30] * (wide // 2 - turning), dtype=np.float32))


def write_muse_glimmer_layers(writer, config: dict):
    """Writes Muse Glimmer's windows and scales, as llama.cpp's converter does: the
    queries' scale as the weight of a norm."""
    import numpy as np

    writer.add_sliding_window(config["sliding_window"])
    writer.add_array("muse-glimmer.attention.sliding_window_pattern", [kind == "sliding_attention" for kind in config["layer_types"]])
    writer.add_float32("muse-glimmer.rope.freq_base_swa", config["rope_parameters"]["rope_theta"])
    writer.add_float32("muse-glimmer.final_logit_softcapping", config["final_logit_softcapping"])
    writer.add_float32("muse-glimmer.logit_scale", config["output_multiplier"])
    for layer in range(config["num_hidden_layers"]):
        for part, scale in ("q", config["qk_scale_factor"]), ("k", 1.0):
            writer.add_tensor(f"blk.{layer}.attn_{part}_norm.weight", np.full(config["head_dim"], scale, dtype=np.float32))


def quant():
    import gguf
    import numpy as np

    out = FIXTURES / "quant"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = [
        rng.normal(0, 1, 64),
        rng.uniform(0.1, 0.5, 32),
        np.linspace(-1, 1, 32),
        np.full(32, 0.25),
        np.zeros(32),
        np.array([(i - 16) / 2 for i in range(32)]),
        rng.normal(0, 1e-3, 32),
    ]
    rows = [row.astype(np.float32) for row in rows]
    expected = {"rows": [row.tolist() for row in rows]}
    for kind in ("Q8_0", "Q4_0", "Q4_1"):
        qtype = getattr(gguf.GGMLQuantizationType, kind)
        blocks = [gguf.quants.quantize(row.reshape(1, -1), qtype) for row in rows]
        expected[kind] = {
            "bytes": [block.tobytes().hex() for block in blocks],
            "values": [gguf.quants.dequantize(block, qtype).reshape(-1).tolist() for block in blocks],
        }
    table = rng.normal(0, 1, (3, 64)).astype(np.float32)
    writer = gguf.GGUFWriter(str(out / "blocks.gguf"), "llama")
    expected["table"] = table.tolist()
    for kind in ("Q8_0", "Q4_0", "Q4_1"):
        qtype = getattr(gguf.GGMLQuantizationType, kind)
        blocks = gguf.quants.quantize(table, qtype)
        writer.add_tensor(kind.lower(), blocks, raw_dtype=qtype)
        expected[kind]["table"] = gguf.quants.dequantize(blocks, qtype).tolist()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    (out / "expected.json").write_text(json.dumps(expected))


def q4_k():
    """Writes random `Q4_K` super-blocks, with the values `gguf` reads from them
    and those left once each group's scale and minimum are rounded to `F16`."""
    import gguf
    import numpy as np

    out = FIXTURES / "quant"
    rng = np.random.default_rng(12)
    count = 6
    halves = np.stack([rng.uniform(1e-3, 2e-2, count), rng.uniform(1e-3, 2e-2, count)], 1).astype(np.float16)
    codes = rng.integers(1, 64, (count, 2, 8), dtype=np.uint8)
    codes[-1, 0], codes[-1, 1] = 1, 7  # one scale and minimum throughout, as published for Muse Glimmer
    low, high = codes[:, :, :4], codes[:, :, 4:]
    packed = np.concatenate([
        low[:, 0] | (high[:, 0] >> 4) << 6, low[:, 1] | (high[:, 1] >> 4) << 6,
        (high[:, 0] & 15) | (high[:, 1] & 15) << 4,
    ], 1)
    q = rng.integers(0, 16, (count, 8, 32), dtype=np.uint8)
    q[:, :, 5], q[:, :, 20] = 0, 15
    nibbles = (q[:, 0::2] | q[:, 1::2] << 4).reshape(count, 128)
    blocks = np.concatenate([halves.view(np.uint8).reshape(count, 4), packed, nibbles], 1).reshape(2, -1)
    kind = gguf.GGMLQuantizationType.Q4_K
    values = gguf.quants.dequantize(blocks, kind)
    scales, mins = (halves[:, [i]].astype(np.float32) * codes[:, i] for i in (0, 1))
    assert np.allclose(values.reshape(count, 8, 32), scales[..., None] * q - mins[..., None], atol=1e-6)
    scales, mins = (part.astype(np.float16).astype(np.float32)[..., None] for part in (scales, mins))
    rounded = scales * q.astype(np.float32) - mins
    writer = gguf.GGUFWriter(str(out / "q4_k.gguf"), "llama")
    writer.add_tensor("q4_k", blocks, raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    (out / "q4_k.json").write_text(json.dumps({"values": values.reshape(-1).tolist(), "rounded": rounded.reshape(-1).tolist()}))


def rounding():
    import ml_dtypes
    import numpy as np

    out = FIXTURES / "rounding"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    chosen = [
        0.0, -0.0, 1.0, -2.5, np.inf, -np.inf,
        1 + 2**-8, 1 + 3 * 2**-8, 1 + 2**-8 + 2**-20, 1 + 2**-8 - 2**-20,
        1 + 2**-11, 1 + 3 * 2**-11, 1 + 2**-11 + 2**-20,
        65504.0, 65519.0, 65520.0, -65520.0, 1e10,
        2**-14, 2**-14 - 2**-24, 2**-24, 2**-25, 3 * 2**-25, 2**-26, -(2**-25) * 1.5,
        float(np.finfo(np.float32).max), float(np.finfo(np.float32).tiny), 2**-149, 2**-133,
    ]
    values = np.array(chosen, dtype=np.float32)
    scaled = (rng.normal(0, 1, 1000) * 10.0 ** rng.uniform(-9, 6, 1000)).astype(np.float32)
    random_bits = rng.integers(0, 2**32, 1000, dtype=np.uint64).astype(np.uint32).view(np.float32)
    values = np.concatenate([values, scaled, random_bits[~np.isnan(random_bits)]])
    expected = {
        "f32": values.view(np.uint32).tolist(),
        "bf16": values.astype(ml_dtypes.bfloat16).view(np.uint16).tolist(),
    }
    with np.errstate(over="ignore"):
        expected["f16"] = values.astype(np.float16).view(np.uint16).tolist()
    (out / "expected.json").write_text(json.dumps(expected))


if __name__ == "__main__":
    if sys.argv[1:2] == ["tiny"]:
        tiny()
    elif sys.argv[1:2] == ["gpt2"] and len(sys.argv) == 3:
        gpt2(sys.argv[2])
    elif sys.argv[1:2] == ["tokenizer"]:
        tokenizer()
    elif sys.argv[1:2] == ["smollm2"] and len(sys.argv) == 3:
        smollm2(sys.argv[2])
    elif sys.argv[1:2] == ["tiny_llama"]:
        tiny_llama()
    elif sys.argv[1:2] == ["tiny_ministral"]:
        tiny_ministral()
    elif sys.argv[1:2] == ["tiny_qwen3"]:
        tiny_qwen3()
    elif sys.argv[1:2] == ["qwen3"] and len(sys.argv) == 3:
        qwen3(sys.argv[2])
    elif sys.argv[1:2] == ["tiny_gguf"]:
        tiny_gguf()
    elif sys.argv[1:2] == ["quant"]:
        quant()
    elif sys.argv[1:2] == ["tiktoken"]:
        tiktoken_fixture()
    elif sys.argv[1:2] == ["tekken"]:
        tekken()
    elif sys.argv[1:2] == ["inkling"]:
        inkling()
    elif sys.argv[1:2] == ["q4_k"]:
        q4_k()
    elif sys.argv[1:2] == ["characters"]:
        characters()
    elif sys.argv[1:2] == ["tiny_gemma"]:
        tiny_gemma()
    elif sys.argv[1:2] == ["tiny_muse_glimmer"]:
        tiny_muse_glimmer()
    elif sys.argv[1:2] == ["gemma4"] and len(sys.argv) == 3:
        gemma4(sys.argv[2])
    elif sys.argv[1:2] == ["gemma4_greedy"] and len(sys.argv) in (3, 4):
        gemma4_greedy(*sys.argv[2:])
    elif sys.argv[1:2] == ["muse_glimmer"] and len(sys.argv) == 3:
        muse_glimmer(sys.argv[2])
    elif sys.argv[1:2] == ["muse_glimmer_greedy"] and len(sys.argv) in (4, 5):
        muse_glimmer_greedy(*sys.argv[2:])
    elif sys.argv[1:2] == ["sampling"]:
        sampling()
    elif sys.argv[1:2] == ["ministral"] and len(sys.argv) == 3:
        ministral(sys.argv[2])
    elif sys.argv[1:2] == ["rounding"]:
        rounding()
    else:
        sys.exit(__doc__)
