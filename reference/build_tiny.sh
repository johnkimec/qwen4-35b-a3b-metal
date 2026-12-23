#!/usr/bin/env bash
# HF tiny model -> BF16 GGUF -> Q4_K_M GGUF, same pipeline as the real file.
# Run reference/make_tiny.py first. LLAMA_CPP overrides the llama.cpp checkout path.
#   reference/build_tiny.sh [folder]    models/tiny if not given. The files get the folder's name.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA="${LLAMA_CPP:-$HOME/Projects/llama.cpp}"
TINY="${1:-$ROOT/models/tiny}"
NAME="$(basename "$TINY")"

# note(johnkimec): --no-mtp. the tiny model has no MTP head, and the real GGUF has none either
# (block_count 40, no nextn tensors). without it the converter asserts on a missing MTP layer count.
uv run python "$LLAMA/convert_hf_to_gguf.py" "$TINY/hf" --outtype bf16 --no-mtp --outfile "$TINY/$NAME-bf16.gguf"
# note(johnkimec): the official file is NOT the stock Q4_K_M mix. stock gives q4_K/q6_K everywhere,
# q4_K token_embd, q5_0 ple table. tensor_types.txt pins every tensor to the real file's type
# (copied from background/gguf-part*.txt): experts q4_K, projections q8_0, hc_ffn bf16, ple iq4_nl.
"$LLAMA/build/bin/llama-quantize" \
    --tensor-type-file "$ROOT/reference/tensor_types.txt" \
    --output-tensor-type q8_0 --token-embedding-type q8_0 \
    "$TINY/$NAME-bf16.gguf" "$TINY/$NAME-Q4_K_M.gguf" Q4_K_M

# note(johnkimec): one line per (tensor role, type). must match the real file's mix exactly.
uv run gguf-dump "$TINY/$NAME-Q4_K_M.gguf" > "$TINY/$NAME-Q4_K_M.dump.txt"
grep -E "^ +[0-9]+:" "$TINY/$NAME-Q4_K_M.dump.txt" \
    | awk -F'|' '{t=$3; n=$4; gsub(/ /,"",t); gsub(/ /,"",n); sub(/^blk\.[0-9]+\./,"",n); print n, t}' | sort -u

# note(johnkimec): smoke test. random weights -> gibberish, that's fine, it just has to run.
# -no-cnv is llama-completion only. llama-cli is always a chat. -st exits after the one -p turn.
# -c 512: the GGUF advertises 1048576, which this check does not need.
"$LLAMA/build/bin/llama-cli" -m "$TINY/$NAME-Q4_K_M.gguf" -p "Hello" -n 16 --temp 0 -st -c 512
