UV := uv run --frozen
BUILD_DIR := build/debug
PYTHON_DIRS := src tests background

.PHONY: check format-check lint typecheck build format lint-fix \
	format-check-python format-check-cpp lint-python lint-cpp release clean hf-check tiny-check \
	router-check real-check long-check batch-check token-check \
	chat-format-check chat-check sampler-check

check: format-check lint typecheck

format-check: format-check-python format-check-cpp

lint: lint-python lint-cpp

typecheck:
	$(UV) pyright

build:
	cmake --preset debug
	cmake --build --preset debug

release:
	cmake --preset release
	cmake --build --preset release

clean:
	@for preset in debug release; do \
	  if [ -f build/$$preset/CMakeCache.txt ]; then \
	    cmake --build --preset $$preset --target clean; \
	  fi; \
	done

format-check-python:
	$(UV) ruff format --check $(PYTHON_DIRS)

lint-python:
	$(UV) ruff check $(PYTHON_DIRS)

format-check-cpp:
	@files="$$(find src tests tools \( -name '*.cpp' -o -name '*.cc' -o -name '*.cxx' -o -name '*.h' -o -name '*.hpp' -o -name '*.hh' -o -name '*.mm' \) -type f)"; \
	if [ -z "$$files" ]; then \
		echo "clang-format: no C++ files"; \
	else \
		$(UV) clang-format --dry-run --Werror $$files; \
	fi

lint-cpp: build
	@files="$$(find src tests tools \( -name '*.cpp' -o -name '*.cc' -o -name '*.cxx' \) -type f)"; \
	if [ -z "$$files" ]; then \
		echo "clang-tidy: no C++ files"; \
	else \
		$(UV) clang-tidy -p $(BUILD_DIR) --warnings-as-errors='*' $$files; \
	fi

format:
	$(UV) ruff format $(PYTHON_DIRS)
	@files="$$(find src tests tools \( -name '*.cpp' -o -name '*.cc' -o -name '*.cxx' -o -name '*.h' -o -name '*.hpp' -o -name '*.hh' -o -name '*.mm' \) -type f)"; \
	if [ -n "$$files" ]; then \
		$(UV) clang-format -i $$files; \
	fi

lint-fix:
	$(UV) ruff check --fix $(PYTHON_DIRS)

DUMP_LLAMA := build/dump_llama/dump_llama

# note(johnkimec): -ngl 99, since llama.cpp's Metal backend keeps x in fp32 as HF does. its CPU
# backend rounds x to BF16, which flips the top token on near ties.
hf-check:
	CC=clang CXX=clang++ cmake -S reference/dump_llama -B build/dump_llama -DCMAKE_BUILD_TYPE=Release
	cmake --build build/dump_llama --target dump_llama -j
	$(DUMP_LLAMA) -m models/tiny/tiny-bf16.gguf -o refs/tiny-bf16 --tokens refs/tiny/tokens.txt -n 16 -ngl 99
	$(UV) python reference/dump_hf.py --ref refs/tiny-bf16 -o refs/tiny-hf
	$(UV) python reference/compare.py refs/tiny-hf refs/tiny-bf16

BRINGUP := build/release/bin/bringup
TINY := models/tiny/tiny-Q4_K_M.gguf

# llama.cpp's own greedy tokens on the metal backend, for bringup --generate. refs/tiny-metal is fed
# the CPU run's tokens instead. No tensors are kept, only the logits.
refs/tiny-metal-greedy/manifest.json:
	$(DUMP_LLAMA) -m $(TINY) -o refs/tiny-metal-greedy --tokens refs/tiny/tokens.txt -n 16 -ngl 99 --filter '^$$'

# The regression test. All 4720 tensors of the tiny model within the limits, with the reference's
# values at the f16 roundings, then 16 greedy tokens from the engine on its own.
# note(johnkimec): the dumps go to folders of their own, removed first, so a tensor the engine no
# longer writes cannot be graded from an older run.
tiny-check: release refs/tiny-metal-greedy/manifest.json
	rm -rf out/tiny-ref-f16 out/tiny-greedy
	$(BRINGUP) $(TINY) refs/tiny-metal out/tiny-ref-f16 --ref-f16-inputs
	$(UV) python reference/compare_dump.py out/tiny-ref-f16 refs/tiny-metal --all
	$(BRINGUP) $(TINY) refs/tiny-metal-greedy out/tiny-greedy --generate --no-batch

router-check: release
	$(UV) python tests/moe_router.py build/release/bin/moe_router

# The tokenizer against llama.cpp's own, every id and every decoded byte. The tiny model has the real
# one's vocab.
DUMP_TOKENS := build/dump_llama/dump_tokens
token-check: release
	CC=clang CXX=clang++ cmake -S reference/dump_llama -B build/dump_llama -DCMAKE_BUILD_TYPE=Release
	cmake --build build/dump_llama --target dump_tokens -j
	$(UV) python tests/tokenizer.py $(TINY) build/release/bin/tokenizer $(DUMP_TOKENS)

# The formatted conversations against llama.cpp's own templates, id for id. No reference needed.
DUMP_CHAT := build/dump_llama/dump_chat
chat-format-check: release
	CC=clang CXX=clang++ cmake -S reference/dump_llama -B build/dump_llama -DCMAKE_BUILD_TYPE=Release
	cmake --build build/dump_llama --target dump_chat -j
	$(UV) python tests/chat_format.py $(TINY) build/release/bin/chat_format $(DUMP_CHAT)

REAL := models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
PROMPTS := prose code korean
# The one-token path. batch-check runs the same prompts in batches.
BRINGUP_FLAGS := --no-batch

# The real model against llama.cpp on metal, 64 greedy tokens for each prompt in reference/prompts.
# A missing reference is made first.
# note(johnkimec): one recipe, so the programs run one after the other even with make -j. each
# needs about 33 GB.
real-check: release
	@set -e; for p in $(PROMPTS); do \
	  if [ ! -f refs/real-$$p/manifest.json ]; then \
	    $(DUMP_LLAMA) -m $(REAL) -o refs/real-$$p -p "$$(cat reference/prompts/$$p.txt)" \
	      -n 64 -ngl 99 --filter '^$$'; \
	  fi; \
	  $(BRINGUP) $(REAL) refs/real-$$p out/real-$$p --generate $(BRINGUP_FLAGS); \
	done

# The same with one prompt of 1898 tokens, so the caches fill up to 1961 of their 2047 tokens. This
# reads the prompt one token at a time, so it takes about a minute.
long-check:
	$(MAKE) real-check PROMPTS=long

# The tiny model with 8 layers, attention in layers 3 and 7. Only batch-check uses it.
TINY8 := models/tiny8/tiny8-Q4_K_M.gguf
$(TINY8):
	$(UV) python reference/make_tiny.py --layers 8 --out models/tiny8
	reference/build_tiny.sh models/tiny8

# Reading the prompt in batches (the default) against one token at a time, on both tiny models.
# Everything judged must be within rel 1e-4. Prompts of 127, 128, 159 and 161 tokens for the switch
# between matmul and matmul_wide in the large matrices (127 matmul only, 128 matmul_wide only, 159
# leaves matmul 31 tokens, 161 leaves none). 259, 266, 267, 271, 288, 299 and 300 in one batch (all
# but 288 and 300 leave an indexer block open), 515 (512 in a batch, 3 on their own) and 525 (512
# and 13).
# Then the real model must still give llama.cpp's tokens on all 4 prompts.
# note(johnkimec): against our own one-token path, since llama.cpp rounds differently in batches.
# note(johnkimec): the indexer's pooled keys are compared too, as the first generated token reads
# them. the logits cannot show an error there while the mask keeps every block.
# note(johnkimec): the last layer runs the attention for one token only, so with 4 layers no
# attention of many tokens is tested. the 8-layer model is there for that, and only its layer 3 is
# judged, by the attention output of every token (prompt_attn_pregate-3), the indexer's keys and the
# K and V caches. layer 7, the logits and the tokens are printed but not judged. four more layers of
# random weights grow the last bits past 1e-4 there, and at 267 tokens the top two logits nearly tie.
# note(johnkimec): every length runs even after a failure. the last line lists what failed.
BATCH_LENGTHS := 127 128 159 161 259 266 267 271 288 299 300 515 525
batch-check: release $(TINY8)
	$(MAKE) real-check PROMPTS="$(PROMPTS) long" BRINGUP_FLAGS=
	@set -e; bad=; info=; for m in tiny tiny8; do for n in $(BATCH_LENGTHS); do \
	  model=models/$$m/$$m-Q4_K_M.gguf; ref=refs/$$m-batch-$$n; out=out/$$m-batch-$$n; \
	  layers=0,1,2,3; if [ $$m = tiny8 ]; then layers=3,7; fi; \
	  if [ ! -f $$ref/manifest.json ]; then \
	    head -n $$n refs/real-long/tokens.txt > out/tokens-$$n.txt; \
	    $(DUMP_LLAMA) -m $$model -o $$ref --tokens out/tokens-$$n.txt -n 8 -ngl 99 \
	      --filter '^$$'; \
	  fi; \
	  rm -rf $$out-one $$out; \
	  differ=; last=step$$((n + 6))/logits.npy; \
	  $(BRINGUP) $$model $$ref $$out-one --generate --no-batch --dump-layers=$$layers \
	    --dump-generated || differ="$$differ $$m-$$n-one-tokens"; \
	  $(BRINGUP) $$model $$ref $$out --generate --dump-layers=$$layers --dump-generated \
	    || differ="$$differ $$m-$$n-tokens"; \
	  if [ ! -f $$out-one/$$last ] || [ ! -f $$out/$$last ]; then bad="$$bad $$m-$$n-stopped"; fi; \
	  $(UV) python reference/compare_dump.py $$out $$out-one --step $$n --only '^indexer_k-3$$' \
	    || bad="$$bad $$m-$$n-keys"; \
	  if [ $$m = tiny ]; then \
	    bad="$$bad$$differ"; \
	    $(UV) python reference/compare_dump.py $$out $$out-one --only '^logits$$' \
	      || bad="$$bad $$m-$$n-logits"; \
	  else \
	    info="$$info$$differ"; \
	    $(UV) python reference/compare_dump.py $$out $$out-one --step $$((n - 1)) \
	      --only '^prompt_attn_pregate-3$$' || bad="$$bad $$m-$$n-attention"; \
	    $(UV) python reference/compare_dump.py $$out $$out-one --step $$((n - 1)) \
	      --only '^cache_[kv]_l3$$' || bad="$$bad $$m-$$n-caches"; \
	    { $(UV) python reference/compare_dump.py $$out $$out-one --only '^logits$$' || true; \
	      $(UV) python reference/compare_dump.py $$out $$out-one --step $$n \
	        --only '^indexer_k-7$$' || true; \
	      $(UV) python reference/compare_dump.py $$out $$out-one --step $$((n - 1)) \
	        --only '^cache_[kv]_l7$$' || true; } | sed 's/^/not judged  /'; \
	  fi; \
	done; done; \
	if [ -n "$$info" ]; then echo "not judged, tokens differ from llama.cpp's:$$info"; fi; \
	if [ -n "$$bad" ]; then echo "batch-check FAILED:$$bad"; exit 1; fi; echo "batch-check PASS"

# Tokens drawn from the same logits as llama.cpp's samplers. Needs the logits of make real-check.
sampler-check: release
	CC=clang CXX=clang++ cmake -S reference/dump_llama -B build/dump_llama -DCMAKE_BUILD_TYPE=Release
	cmake --build build/dump_llama --target dump_samples -j
	$(UV) python tests/sampler.py build/release/bin/sampler build/dump_llama/dump_samples refs

# The chat program in a terminal with the tiny model. Then two conversations of 3 turns with the real
# one, against llama.cpp on the same messages and against a new engine per turn.
chat-check: release
	CC=clang CXX=clang++ cmake -S reference/dump_llama -B build/dump_llama -DCMAKE_BUILD_TYPE=Release
	cmake --build build/dump_llama --target dump_chat -j
	$(UV) python tests/chat_terminal.py $(TINY) build/release/bin/chat $(DUMP_CHAT)
	$(UV) python tests/chat_turns.py $(REAL) build/release/bin/chat_turns $(DUMP_CHAT) refs/chat
