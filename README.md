# Qwen4-35B-A3B Metal

This was my attempt at making Qwen4-35B-A3B run as fast as possible on my M1 Max. Too bad the single node inference engine became the new MERN stack while I was in the middle of this, but I thought it was a good learning experience nonetheless. 

I measured against [llama.cpp](https://github.com/ggml-org/llama.cpp), and the rule was to be faster while still giving the same answers ([how I checked that](#is-the-output-still-right)).

![Speed of writing an answer in tokens per second: my first version 35.9, llama.cpp 46.3, my engine now 69.8, limit of the memory 109](docs/images/result.png)

| | Against llama.cpp |
|---|---|
| Writing an answer | 46 to 52% faster |
| Reading a long prompt (1,048 tokens or more) | 11 to 14% faster |
| Reading a short prompt | about the same ([why](#what-to-know-before-trusting-the-numbers)) |

If you're new to this, a token is a word or a piece of one, and it's the unit models read and write in.

## The model

![A token goes through 40 layers and comes out as the next token. The picture shows 4 layers, which repeat 10 times. Each layer is mix, then DeltaNet or attention, then mix, then experts. The first 3 layers use DeltaNet and the 4th uses attention](docs/images/model.png)

Every token has to go through 40 layers, and every layer runs the same 4 boxes from top to bottom. The only difference is that every 4th layer uses attention instead of DeltaNet.

| Box | What it does |
|---|---|
| Mix | The model carries 4 versions of its data side by side, called streams. This blends them into one before the next box |
| DeltaNet | Looks back at the text so far through a running summary that never grows |
| Attention | Also looks back, but at the earlier tokens themselves |
| Experts | 256 small networks per layer. A token only uses the 8 that fit it best, plus one that every token shares |

## What I optimized/dumped my tokens into

The model has two jobs, writing the answer and reading the prompt. They're slow for different reasons. They're two separate problems.

| Job | How it runs | What makes it slow |
|---|---|---|
| Writing the answer | One token at a time, because each one depends on the last | Every single token has to pull ~3.27 GB of weights out of memory, and the GPU spends a lot of time waiting around |
| Reading the prompt | Lots of tokens at once, because the whole text is already there | There's just a shit ton of math |

**Writing the answer** went from 27.8 ms per token in my first working version to 14.3. Most of that came from keeping the GPU busy: unpacking the compressed weights with fewer memory reads, waiting less between steps, and letting the GPU pick the next token itself. The long version is in [Decode!](https://johnkimec.github.io/qwen4-35b-a3b-metal/entries/faster-decode/).

![Before, the GPU was idle after every token until the CPU had picked it. Now the GPU picks the token itself and the next step is already queued](docs/images/gpu-hand-over.png)

**Reading the prompt** went from 57 tokens per second to 749, mostly by reading up to 512 tokens at once. Plenty of them want the same expert, so I sort them by expert first and each one only gets unpacked once. The long version is in [Prefill...](https://johnkimec.github.io/qwen4-35b-a3b-metal/entries/faster-prefill/).

![Every token picks 8 of 256 experts. After sorting, each expert is unpacked once and serves all tokens that picked it](docs/images/experts.png)

Not everything worked. Doing the prompt math in 16 bits was 9% faster and gave wrong answers, so I stayed with 32.

## How I tested it

It's easy to fool yourself with benchmarks, so this is everything I did.

### Setup

| | |
|---|---|
| Machine | M1 Max, 32 GPU cores, 64 GB, plugged in |
| Software | macOS 26.7, Apple clang 21, CMake 4.1, release build |
| Model file | [ggml-org's Q4_K_M](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), the same file for both programs |
| My engine | commit `2987def` |
| llama.cpp | commit `b344b48b1`, Metal backend, `llama-simple -ngl 99` |
| Task | Both read the same text, then write 64 tokens, always picking the most likely one |
| Texts | Source code up to 1,898 tokens, mixed text and code at 2,916 and 8,094, book chapters at 16,137 and 31,765 |

### The benchmark

![Round 0 is a warm-up and does not count. In every later round both programs take turns, the order changes, and before each run the script waits until the GPU is free. The result is the median of the rounds](docs/images/benchmark.png)

I had the two programs take turns, so if the Mac was having a slow moment, it could hit either of them. "Free" means the GPU is under 20% busy, and the script waits up to 8 seconds for that. I ran 6 rounds for everything up to 8,094 tokens, and 3 for the two longest texts. An older build of my engine was also taking turns in the 6-round benchmark.

![Speed at nine prompt lengths. Writing the answer: my engine 69.8 falling to 62.0, llama.cpp 46.3 falling to 42.2. Reading the prompt: my engine is ahead by 5 to 17%](docs/images/speed.png)

<details>
<summary>All numbers: slowest / <b>median</b> / fastest round, in tokens per second</summary>

| Prompt tokens | Answer, engine | Answer, llama.cpp | | Prompt, engine | Prompt, llama.cpp | |
|---:|---:|---:|---:|---:|---:|---:|
| 70 | 69.0 / **69.8** / 71.4 | 45.7 / **46.3** / 47.8 | +51% | 330 / **340** / 353 | 288 / **291** / 304 | +17% |
| 128 | 68.8 / **69.9** / 71.4 | 45.8 / **46.0** / 47.6 | +52% | 479 / **486** / 497 | 423 / **427** / 439 | +14% |
| 512 | 69.5 / **69.9** / 70.9 | 45.4 / **46.0** / 47.2 | +52% | 743 / **749** / 771 | 708 / **711** / 725 | +5% |
| 1,048 | 67.0 / **68.1** / 68.4 | 44.6 / **45.0** / 46.3 | +51% | 733 / **734** / 736 | 657 / **661** / 668 | +11% |
| 1,898 | 66.0 / **66.8** / 68.0 | 44.4 / **44.8** / 46.2 | +49% | 743 / **744** / 748 | 668 / **671** / 676 | +11% |
| 2,916 | 65.1 / **65.6** / 66.9 | 44.3 / **44.7** / 44.9 | +47% | 712 / **714** / 724 | 642 / **643** / 648 | +11% |
| 8,094 | 62.9 / **65.2** / 65.8 | 44.0 / **44.4** / 45.2 | +47% | 580 / **687** / 688 | 593 / **615** / 616 | +12% |
| 16,137 | 63.1 / **63.7** / 65.0 | 43.5 / **43.6** / 43.8 | +46% | 677 / **708** / 709 | 595 / **620** / 624 | +14% |
| 31,765 | 61.7 / **62.0** / 64.1 | 42.1 / **42.2** / 42.4 | +47% | 695 / **696** / 696 | 599 / **610** / 610 | +14% |

</details>

The dots are medians, and the thin lines go from the slowest round to the fastest. Every run is in [baseline/benchmark.csv](baseline/benchmark.csv). Benchmark A goes up to 8,094 tokens, and benchmark B is the two longest texts.

### What to know before trusting the numbers

- `llama-simple` doesn't warm up, so its prompt time includes about 35 ms of startup. Take that away and it's a tie on prompts of 70 and 128 tokens.
- llama.cpp's [own benchmark](baseline/llamacpp-b344b48b1-Q4_K_M.json) got 786 tokens per second on a 512-token prompt, which beats my 749. My lead on answers holds up either way (llama.cpp gets 46.4 there and 46.3 in mine).
- I only tested one Mac and one model file, so I have no idea how this does on other Macs.

There are also two places where llama.cpp still beats me. It's faster at the DeltaNet matrices when reading a prompt, and it's quicker to answer the second message of a 16,000-token chat.

### Is the output still right?

Being fast is easy if you're allowed to be wrong, so I compared everything against llama.cpp.

| Check | What is compared | Result |
|---|---|---|
| Every step (`tiny-check`) | 4,720 intermediate results of a small model with random weights, against llama.cpp's | All within 0.01%, and the worst was 0.0004% off |
| Whole model (`real-check`, `long-check`) | 64 tokens after each of 4 prompts, up to 1,898 tokens, against llama.cpp's | 256 of 256 the same |
| Long texts (`past-2048-check`) | 64 tokens after each of 4 prompts, 2,916 to 31,765 tokens, against llama.cpp's | 241 of 241 the same, plus 15 I didn't judge |
| The checks themselves | 13 bugs I planted in the attention code on purpose | Every one got caught by at least one check |
| llama.cpp itself (`hf-check`) | A small version of the model, against the original PyTorch code | Same token at all 20 steps |

<details>
<summary>What the checks don't cover</summary>

- **The 15 tokens I didn't judge.** Sometimes two tokens are almost equally likely and it comes down to rounding. llama.cpp doesn't even agree with itself on those if you change how it rounds, so I list them and don't count them. If they're ever more than a quarter of the steps, the check fails.
- **llama.cpp's own rounding.** It rounds to 16 bits in a few places where I don't, so the check feeds my engine its rounded values there. Without that, 12 of the 4,720 results go over the limit.
- **One result plays by its own rule.** The shared expert's gate can cancel out to almost 0, which makes any error look huge, so I measure it against the size of the numbers that went into it.
- **Batches in deeper layers.** I also compare reading a prompt in batches with reading it one token at a time. On a small 8-layer model I only judge that up to the first attention layer. After the second one the results are up to 0.6% apart, and the check prints that without failing.

</details>

## Run it

Needs an Apple silicon Mac with 64 GB of memory and 33 GB of free disk, plus Xcode, CMake 3.25+ and [uv](https://docs.astral.sh/uv/).

```bash
# get the code and build it
git clone https://github.com/johnkimec/qwen4-35b-a3b-metal.git
cd qwen4-35b-a3b-metal
make release

# download the model, 32.9 GB in 3 files
uvx --from huggingface_hub hf download ggml-org/Qwen4-35B-A3B-GGUF \
    --include "*Q4_K_M*" --local-dir models

# chat with it (/help lists the commands)
build/release/bin/chat models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf

# or give it the start of a text and let it write 20 more tokens
build/release/bin/generate models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    "The capital of France is" -n 20
```

Don't run it next to llama.cpp, because only one of them fits in memory at a time. It's text only, and it goes up to 32,768 tokens if you pass `--length 32768`.

<details>
<summary>Repeat the speed test</summary>

Both programs print their speed at the end. Take turns between them a few times and throw out the first round.

```bash
# get the llama.cpp version I compared against and build it
git clone https://github.com/ggml-org/llama.cpp ~/Projects/llama.cpp
git -C ~/Projects/llama.cpp checkout b344b48b1
cmake -S ~/Projects/llama.cpp -B ~/Projects/llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build ~/Projects/llama.cpp/build --target llama-simple -j 8

# my engine reads an 8,094-token text and writes 64 tokens
build/release/bin/generate models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    - -n 64 < reference/prompts/long8000.txt

# llama.cpp does the same
~/Projects/llama.cpp/build/bin/llama-simple \
    -m models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -n 64 -ngl 99 \
    "$(cat reference/prompts/long8000.txt)"
```

</details>

If you want to check the answers too, the steps are in [docs/checks.md](docs/checks.md).

## License

[MIT](LICENSE). Parts of the code follow llama.cpp, which is also MIT ([notice](licenses/LICENSE-llama.cpp)).
