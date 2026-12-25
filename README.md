# Qwen4-35B-A3B Metal

This was my attempt at making Qwen4-35B-A3B run as fast as possible on my M1 Max. Too bad the single node inference engine became the new MERN stack while I was in the middle of this, but I thought it was a good learning experience nonetheless. 

I measured against [llama.cpp](https://github.com/ggml-org/llama.cpp), and the rule was to be faster while still giving the same answers ([how I checked that](#is-the-output-still-right)).

![Speed of writing an answer in tokens per second: my first version 35.9, llama.cpp 46.3, my engine now 67.3, limit of the memory 109](docs/images/result.png)

| | Against llama.cpp |
|---|---|
| Writing an answer | 40 to 45% faster |
| Reading a long prompt (1,048 tokens or more) | 8 to 10% faster |
| Reading a short prompt | about the same ([why](#what-to-know-before-trusting-the-numbers)) |
| Memory used | about the same, mine a bit higher |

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

**Writing the answer** went from 27.8 ms per token in my first working version to 14.8. Most of that came from keeping the GPU busy, which meant unpacking the compressed weights with fewer memory reads, waiting less between steps, and letting the GPU pick the next token itself. The long version is in [Decode!](https://johnkimec.github.io/qwen4-35b-a3b-metal/entries/faster-decode/).

![Before, the GPU was idle after every token until the CPU had picked it. Now the GPU picks the token itself and the next step is already queued](docs/images/gpu-hand-over.png)

**Reading the prompt** went from 57 tokens per second to 765, mostly by reading up to 512 tokens at once. Plenty of them want the same expert, so I sort them by expert first and each one only gets unpacked once. The long version is in [Prefill...](https://johnkimec.github.io/qwen4-35b-a3b-metal/entries/faster-prefill/).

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
| My engine | the code in this repo as of Dec 24, 2026 |
| llama.cpp | commit `5090ef2`, the newest on Dec 24, Metal backend, `llama-simple -ngl 99`, built with Apple clang |
| Task | Both read the same text, then write 64 tokens, always picking the most likely one |
| Texts | Source code up to 1,898 tokens, mixed text and code at 2,916 and 8,094, book chapters at 16,137 and 31,765 |

### The benchmark

![Round 0 is a warm-up and does not count. In every later round both programs take turns, the order changes, and before each run the script waits until the GPU is free. The result is the median of the rounds](docs/images/benchmark.png)

I had the two programs take turns, so if the Mac was having a slow moment, it could hit either of them. "Free" means the GPU is under 20% busy, and the script waits up to 8 seconds for that. I ran 6 rounds for everything up to 8,094 tokens, and 3 for the two longest texts. The older llama.cpp I started against (`b344b48b1`) also took turns at 70, 512 and 8,094 tokens, and came out within 1% of the newer one.

![Speed at nine prompt lengths. Writing the answer: my engine 67.3 falling to 61.1, llama.cpp 46.3 falling to 42.4. Reading the prompt: my engine is ahead by 4 to 15%](docs/images/speed.png)

<details>
<summary>All numbers: slowest / <b>median</b> / fastest round, in tokens per second</summary>

| Prompt tokens | Answer, engine | Answer, llama.cpp | | Prompt, engine | Prompt, llama.cpp | |
|---:|---:|---:|---:|---:|---:|---:|
| 70 | 67.0 / **67.3** / 68.0 | 46.3 / **46.3** / 46.4 | +45% | 347 / **351** / 359 | 304 / **306** / 308 | +15% |
| 128 | 67.1 / **67.2** / 68.1 | 46.4 / **46.4** / 46.5 | +45% | 490 / **492** / 505 | 439 / **445** / 449 | +10% |
| 512 | 66.8 / **67.0** / 67.2 | 46.3 / **46.4** / 47.1 | +44% | 762 / **765** / 767 | 733 / **737** / 740 | +4% |
| 1,048 | 65.9 / **66.2** / 67.2 | 45.5 / **45.5** / 45.6 | +45% | 740 / **742** / 745 | 686 / **688** / 688 | +8% |
| 1,898 | 65.0 / **65.2** / 66.5 | 45.3 / **45.4** / 45.8 | +44% | 748 / **751** / 752 | 694 / **695** / 696 | +8% |
| 2,916 | 62.6 / **63.5** / 63.9 | 45.2 / **45.4** / 45.9 | +40% | 718 / **719** / 721 | 665 / **665** / 666 | +8% |
| 8,094 | 63.1 / **63.3** / 64.1 | 44.6 / **44.8** / 45.2 | +41% | 692 / **692** / 692 | 632 / **633** / 633 | +9% |
| 16,137 | 62.2 / **62.5** / 63.0 | 43.9 / **44.0** / 44.4 | +42% | 691 / **692** / 692 | 629 / **629** / 629 | +10% |
| 31,765 | 61.1 / **61.1** / 61.3 | 42.4 / **42.4** / 42.4 | +44% | 678 / **679** / 680 | 616 / **616** / 616 | +10% |

</details>

The dots are medians, and the thin lines go from the slowest round to the fastest. Every run is in [baseline/benchmark.csv](baseline/benchmark.csv). Benchmark A goes up to 8,094 tokens, and benchmark B is the two longest texts.

### What to know before trusting the numbers

- `llama-simple` doesn't warm up, so its prompt time includes about 27 ms of startup. Take that away and it's a tie on prompts up to 512 tokens, and the lead at 1,048 drops from 8% to 6%.
- llama.cpp's [own benchmark](baseline/llamacpp-b344b48b1-Q4_K_M.json), which uses random tokens, got 786 tokens per second on a 512-token prompt. That beats my 765. I ran it on the older version I started with.
- The two programs often write different answers in this test. `llama-simple` reads the prompt in batches, and llama.cpp writes something else when it does that than when it reads one token at a time. I checked on two of the texts by changing only that setting. My engine matches the one-token-at-a-time version, which is the one the checks below use.
- Memory is what the Mac has to keep locked in place while a program runs. On a 1,898-token prompt that was 22.7 GB for mine and 22.3 GB for llama.cpp, and at 31,765 tokens they were even at 23.7.
- All of this is greedy, so always the most likely token. `chat` picks randomly by default, which it does on the CPU, and these numbers don't cover that.
- I only tested one Mac and one model file, so I have no idea how this does on other Macs.

There are also two places where llama.cpp still beats me. It's faster at the DeltaNet matrices when reading a prompt, and it's quicker to answer the second message of a 16,000-token chat. I measured both against the older version.

### Is the output still right?

Being fast is easy if you're allowed to be wrong, so I compared everything against llama.cpp, reading one token at a time. The checks use the version I started with, `b344b48b1`.

| Check | What is compared | Result |
|---|---|---|
| Every step (`tiny-check`) | 4,720 intermediate results of a small model with random weights, against llama.cpp's | All within 0.01%, and the worst was 0.0004% off |
| Whole model (`real-check`, `long-check`) | 64 tokens after each of 4 prompts, up to 1,898 tokens, against llama.cpp's | 256 of 256 the same |
| Long texts (`past-2048-check`) | The next token at 64 steps after each of 4 prompts, 2,916 to 31,765 tokens, with my engine fed llama.cpp's answer so far | 241 of 241 the same, plus 15 I didn't judge |
| The checks themselves | 13 bugs I planted in the attention code on purpose | Every one got caught by at least one check |
| llama.cpp itself (`hf-check`) | A small version of the model, against the original PyTorch code | Same token at all 20 steps |

<details>
<summary>What the checks don't cover</summary>

- **The 15 tokens I didn't judge.** Sometimes two tokens are almost equally likely and it comes down to rounding. llama.cpp doesn't even agree with itself on those if you change how it rounds, so I list them and don't count them. If they're ever more than a quarter of the steps, the check fails.
- **Long answers left on their own.** Past 2,048 tokens I compare one step at a time, always continuing from llama.cpp's answer. If each program continues from its own, they can split at one of those near ties, in one case after 5 tokens, and go different ways from there.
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

Don't run llama.cpp next to it while you time either one. It's text only, and it goes up to 32,768 tokens if you pass `--length 32768`.

<details>
<summary>Repeat the speed test</summary>

Both programs print their speed at the end. Take turns between them a few times and throw out the first round.

```bash
# get the llama.cpp version I compared against and build it
git clone https://github.com/ggml-org/llama.cpp ~/Projects/llama.cpp-latest
git -C ~/Projects/llama.cpp-latest checkout 5090ef2
cmake -S ~/Projects/llama.cpp-latest -B ~/Projects/llama.cpp-latest/build -DCMAKE_BUILD_TYPE=Release
cmake --build ~/Projects/llama.cpp-latest/build --target llama-simple -j 8

# my engine reads an 8,094-token text and writes 64 tokens
build/release/bin/generate models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
    - -n 64 < reference/prompts/long8000.txt

# llama.cpp does the same
~/Projects/llama.cpp-latest/build/bin/llama-simple \
    -m models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -n 64 -ngl 99 \
    "$(cat reference/prompts/long8000.txt)"
```

</details>

If you want to check the answers too, the steps are in [docs/checks.md](docs/checks.md).

## License

[MIT](LICENSE). Parts of the code follow llama.cpp, which is also MIT ([notice](licenses/LICENSE-llama.cpp)).
