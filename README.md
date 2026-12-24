# Qwen4-35B-A3B Metal

An inference engine in C++ and Metal for one model, Qwen4-35B-A3B in the Q4_K_M format, on Apple silicon. It gives llama.cpp's greedy tokens (see [how it is checked](#how-it-is-checked)), reads a prompt 5 to 17% faster and writes the answer 46 to 52% faster. It comes with a chat for the terminal and a program that continues a text.

```
$ build/release/bin/chat models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --no-think --seed 1
Loaded in 0.7 s. Thinking is off, temperature 1, top-k 20, top-p 0.95, seed 1. /help lists the commands.
> Why is the sky dark at night? Two sentences.
Because Earth rotates so that we face away from the Sun, and because the universe is finite in age
and expanding, the night sky doesn't glow with the light of every star—a paradox known as Olbers'
paradox. The darkness is actually evidence that the cosmos had a beginning and isn't infinitely old
and static.
[97 of 16384 tokens used, 54.7 tok/s]
> Who first asked that question?
The paradox is named after German astronomer Heinrich Wilhelm Olbers, who posed it clearly in 1823.
However, earlier thinkers like Edmund Halley (1720) and Johannes Kepler (1610) had also raised the
question—Kepler suggesting that the darkness results from the finite distance and number of stars.
[184 of 16384 tokens used, 56.0 tok/s]
```

## Run it

You need a Mac with Apple silicon and 64 GB of memory, 33 GB of disk space for the model, Xcode, and CMake 3.25 or newer. The download below and the checks also use [uv](https://docs.astral.sh/uv/). Tested on an M1 Max with macOS 26.7, Xcode's clang 21 and CMake 4.1.

```bash
git clone https://github.com/johnkimec/qwen4-35b-a3b-metal.git
cd qwen4-35b-a3b-metal
make release

# the model, 32.9 GB in 3 files, into models/
uvx --from huggingface_hub hf download ggml-org/Qwen4-35B-A3B-GGUF \
    --include "*Q4_K_M*" --local-dir models

build/release/bin/chat models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
```

Give the programs the first of the 3 files, they find the others next to it. The first start reads the files from the disk and takes longer (13 s here, then 0.7 s).

**Only one program with the model fits in memory at a time.** The weights take 32.9 GB, so a second engine or llama.cpp next to it stops with "Insufficient Memory".

In `chat`, `/help` lists the commands, Ctrl-C stops an answer, and a line that ends with `\` goes on in the next one. Messages can also come from a pipe, one per line. The options:

| Option | |
|---|---|
| `--system "text"` | a system message |
| `--no-think` | start with thinking off, `/think` turns it on |
| `--drop-thinking` | earlier thinking is not read again, which leaves more room |
| `--temp`, `--top-k`, `--top-p` | the model file's values if not given (1, 20, 0.95). `--temp 0` always takes the most likely token |
| `--seed 1` | the same answers each time |
| `--length 32768` | room for the conversation in tokens, 16384 if not given |

`generate` continues a text as it is, without a chat format. It takes the most likely token unless `--temp` is given:

```bash
M=models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
build/release/bin/generate $M "The capital of France is" -n 20
build/release/bin/generate $M "Once upon a time" -n 40 --temp 0.7 --seed 1
build/release/bin/generate $M - -n 20 --length 32768 < reference/prompts/prose.txt
```

## Speed

Tokens per second, medians, on a 32-core M1 Max with 64 GB, plugged in:

| Prompt length | Prompt, engine | llama.cpp | | Answer, engine | llama.cpp | |
|---:|---:|---:|---:|---:|---:|---:|
| 70 | 340.2 | 291.0 | +17% | 69.8 | 46.3 | +51% |
| 128 | 485.5 | 426.8 | +14% | 69.9 | 46.0 | +52% |
| 512 | 749.5 | 710.9 | +5% | 69.9 | 46.0 | +52% |
| 1,048 | 733.6 | 661.4 | +11% | 68.1 | 45.0 | +51% |
| 1,898 | 744.5 | 670.9 | +11% | 66.8 | 44.8 | +49% |
| 2,916 | 713.6 | 643.1 | +11% | 65.6 | 44.7 | +47% |
| 8,094 | 687.2 | 615.0 | +12% | 65.2 | 44.4 | +47% |
| 16,137 | 708.4 | 620.2 | +14% | 63.7 | 43.6 | +46% |
| 31,765 | 695.5 | 610.0 | +14% | 62.0 | 42.2 | +47% |

The first 7 lengths are medians of 6 rounds, the last two of 3. In each round both programs read the same text and wrote 64 greedy tokens, one program after the other, in an order that changed from round to round. llama.cpp is commit `b344b48b1` with its Metal backend, run as `llama-simple -ngl 99`.

What you wait for in a chat, from sending a message to the first word of the answer:

| Conversation | Message | Engine | llama.cpp |
|---|---|---:|---:|
| 32,000 tokens | first, with the whole text | 46.2 s | 52.5 s |
| | second | 0.25 s | 0.27 s |
| 16,000 tokens | first, with the whole text | 23.0 s | 26.2 s |
| | second | 0.56 s | **0.24 s** |

llama.cpp (`llama-server`) is faster for the second message at 16,000 tokens. It goes on from its last token, while the engine reads its last answer again and up to 511 tokens before it. The engine's times at 32,000 tokens are medians of 3, the others are from one run.

## How it works

```
 token ──> embedding ──> 4 streams
                             │
      ┌──────────────────────┴───────────────────────┐
      │ blend ──> DeltaNet, or attention ──> add     │
      │ blend ──> 8 of 256 experts + 1 ───> add      │   40 layers
      └──────────────────────┬───────────────────────┘
                             │
                 blend ──> logits ──> next token
```

- **Layers.** Three layers with DeltaNet, which keeps a state of fixed size, then one with attention, 40 in all. Four streams run through the model, and every step reads a blend of them. The second layer also adds rows of a large table, looked up by the last 2 and 3 tokens.
- **Experts.** In each layer a router picks 8 of 256 experts for every token, and one shared expert always runs. The picking happens on the GPU, so a token does not wait for the CPU.
- **Blocks past 2048 tokens.** Up to there the attention reads every earlier token. After that it scores the text in blocks of 4 tokens, and each token reads the 512 best blocks and the few tokens after the last full one.
- **Batches.** A prompt is read 512 tokens at a time, so tokens that need the same expert share the work of unpacking it. Answers are written one token at a time.
- **Going on from the last turn.** DeltaNet's states cannot be undone. So the chat keeps a copy of them at the last multiple of 512 tokens, and the next message starts from there.

The weights are mapped from the files without a copy. `src/engine.h` is a good place to start reading, the kernels are in `src/kernels/`, and [this page](https://johnkimec.github.io/qwen4-35b-a3b-metal/entries/q4k-unpack/) shows how a Q4_K block unpacks.

## How it is checked

The reference is llama.cpp at commit `b344b48b1` on its Metal backend. `make` runs each check:

| Target | Compares | Limit |
|---|---|---|
| `tiny-check` | all 4720 tensors of 20 steps of a tiny model with random weights | relative error 1e-4 |
| `blocks-check` | all tensors of the tiny model past 2048 tokens, at two lengths, and the block choice alone | 1e-4 |
| `batch-check` | reading in batches against one token at a time, 16 lengths | 1e-4 |
| `real-check`, `long-check` | 64 greedy tokens of the real model after 3 short prompts and one of 1898 tokens | the same tokens |
| `past-2048-check` | the real model after 2916 and 8094 tokens: blocks, scores, 64 tokens | 1e-4 for the first attention layer's scores, the same tokens except at near ties |
| `chat-check` | conversations, and going on from the last turn against reading everything again | the same tokens |
| `token-check`, `chat-format-check`, `sampler-check`, `router-check` | the text side, the drawn tokens, the router | the same ids and tokens |
| `check` | format, lint and types | |

A near tie is a step where llama.cpp's own rounding can change its best token. That is measured with a second reference, made with `GGML_METAL_FUSION_DISABLE=1`. Those steps are listed but not judged, and the check fails if they are more than a quarter. One tensor, the gate of the shared expert, has a limit of its own, since its sum can cancel to almost 0 (see `reference/compare_dump.py`).

`check` and `router-check` need only the build tools and uv. The other targets need references that are too large for git. With the tiny models and what the checks write they take about 32 GB. The first run of a target makes most of them, but llama.cpp, the tiny model and its first references come before that. All of it together took half an hour here:

```bash
git clone https://github.com/ggml-org/llama.cpp ~/Projects/llama.cpp
git -C ~/Projects/llama.cpp checkout b344b48b1
cmake -S ~/Projects/llama.cpp -B ~/Projects/llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build ~/Projects/llama.cpp/build --target llama-quantize llama-cli -j 8

# in this repo, with the real model in models/
uv run python reference/make_tiny.py
reference/build_tiny.sh
cmake -S reference/dump_llama -B build/dump_llama -DCMAKE_BUILD_TYPE=Release
cmake --build build/dump_llama -j 8
mkdir -p out
D=build/dump_llama/dump_llama
T=models/tiny/tiny-Q4_K_M.gguf
$D -m $T -o refs/tiny -p "The capital of France is" -n 16 -ngl 0
uv run python -c "import json; m = json.load(open('refs/tiny/manifest.json')); \
    print(*m['prompt_tokens'], *m['generated_tokens'][:-1])" > out/tiny-tokens.txt
$D -m $T -o refs/tiny-metal --tokens out/tiny-tokens.txt -n 0 -ngl 99
```

For another llama.cpp folder, set `LLAMA_CPP` for `build_tiny.sh` and pass `-DLLAMA_CPP_DIR=` to the first `cmake` of `dump_llama`. `sampler-check` reads what `real-check` made, so run that one first. The two longest texts, 16,137 and 31,765 tokens, only run when asked for, with `make past-2048-check LONG_REFS="long16000 long32000"`. That takes about an hour the first time.

## Limits

- Tested only on an M1 Max with 64 GB.
- One model and one file type. Text only, no pictures.
- A conversation has room for 16,384 tokens by default and 32,768 at most.
- Compared with llama.cpp up to 31,765 tokens on the real model.
- Past 2048 tokens an answer can part from llama.cpp's at a near tie, as llama.cpp's own answer does when it rounds differently.
- `chat` draws its tokens with a temperature by default. That is about a tenth slower than the speeds in the table, 60 against 67 tokens per second in one comparison.

## Credits

- [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp), MIT license, copyright 2023-2026 The ggml authors. The formulas come from there. Several kernels follow theirs closely, such as the matrix products, the attention, RoPE and the choice of the best blocks, and the tokenizer's character table is made from theirs. Their notice is in [licenses/LICENSE-llama.cpp](licenses/LICENSE-llama.cpp).
- The model is [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team, the files are ggml-org's. Neither is part of this repo.
- [metal-cpp](https://github.com/apple/metal-cpp) by Apple, which the build downloads.
- The two long test texts are chapters of *Sailing Alone Around the World* by Joshua Slocum (1900) and *Unbeaten Tracks in Japan* by Isabella Bird (1880).

The code of this repo is under the [MIT license](LICENSE).
