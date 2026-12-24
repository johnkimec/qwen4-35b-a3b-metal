# Checking the answers

These are the steps to check that my engine gives the same answers as llama.cpp. You'll need the engine and the model from the [README](../README.md#run-it), about 32 GB of disk space for the test files, and about half an hour.

Run everything from the repo's folder.

## 1. Get llama.cpp

If you already did this for the speed test, you only need the last command.

```bash
git clone https://github.com/ggml-org/llama.cpp ~/Projects/llama.cpp
git -C ~/Projects/llama.cpp checkout b344b48b1
cmake -S ~/Projects/llama.cpp -B ~/Projects/llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build ~/Projects/llama.cpp/build --target llama-quantize llama-cli -j 8
```

If your llama.cpp is in another folder, set `LLAMA_CPP` when you run `build_tiny.sh` and pass `-DLLAMA_CPP_DIR=` to the first `cmake` in step 3.

## 2. Make a tiny model

It has the same kinds of layers as the real one, but only 4 of them, with random weights. That makes it small enough to compare every step.

```bash
uv run python reference/make_tiny.py
reference/build_tiny.sh
```

## 3. Save llama.cpp's results

`dump_llama` runs a model through llama.cpp and saves what every step gives.

```bash
# build it
cmake -S reference/dump_llama -B build/dump_llama -DCMAKE_BUILD_TYPE=Release
cmake --build build/dump_llama -j 8
mkdir -p out

# let llama.cpp write 16 tokens on the CPU
build/dump_llama/dump_llama -m models/tiny/tiny-Q4_K_M.gguf \
    -o refs/tiny -p "The capital of France is" -n 16 -ngl 0

# put those tokens in a file
uv run python -c "import json; m = json.load(open('refs/tiny/manifest.json')); \
    print(*m['prompt_tokens'], *m['generated_tokens'][:-1])" > out/tiny-tokens.txt

# run the same tokens on the GPU, these are the results I compare with
build/dump_llama/dump_llama -m models/tiny/tiny-Q4_K_M.gguf \
    -o refs/tiny-metal --tokens out/tiny-tokens.txt -n 0 -ngl 99
```

## 4. Run the checks

```bash
make tiny-check real-check long-check blocks-check batch-check past-2048-check
```

| Check | What it compares |
|---|---|
| `tiny-check` | Every step of the tiny model |
| `real-check` | 64 tokens of the real model after 3 short prompts |
| `long-check` | 64 tokens after a prompt of 1,898 tokens |
| `blocks-check` | Every step of the tiny model on texts that go past 2,048 tokens |
| `batch-check` | Reading a prompt in batches against one token at a time |
| `past-2048-check` | The real model after 2,916 and 8,094 tokens |

The two longest texts take about an hour the first time, so they only run if you ask for them:

```bash
make past-2048-check LONG_REFS="long16000 long32000"
```

`make check` (format, lint and types) and `make router-check` (how experts get picked) don't need llama.cpp or any of the steps above.
