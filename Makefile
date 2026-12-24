UV := uv run --frozen
BUILD_DIR := build/debug
PYTHON_DIRS := src tests background

.PHONY: check format-check lint typecheck build format lint-fix \
	format-check-python format-check-cpp lint-python lint-cpp release clean hf-check tiny-check \
	router-check real-check long-check batch-check token-check \
	blocks-check past-2048-check \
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

# The steps after 2048 tokens, where the indexer picks 512 blocks for each token. First the kernel
# that picks them alone, against NumPy. Then every tensor of the tiny model at 16 steps from 2046
# tokens on (where the first block is dropped) and at 16 steps from 4101 on, within the same limits
# as in tiny-check and also with the reference's values at the f16 roundings.
# note(johnkimec): with the engine's own values an input that is 1e-6 off can become another f16
# number, and at 2064 tokens that decides between two blocks that llama.cpp scores as exactly 0.
F16_INPUTS := ^(Qcur|Kcur|Vcur|indexer_k_raw|indexer_pool_k_new|indexer_q)-
blocks-check: release refs/real-long8000/manifest.json
	$(UV) python tests/top_blocks.py build/release/bin/top_blocks
	@set -e; for n in 2046 4101; do \
	  ref=refs/tiny-metal-$$n; out=out/tiny-ref-f16-$$n; \
	  if [ ! -f $$ref/manifest.json ]; then \
	    head -n $$n refs/real-long8000/tokens.txt > out/tokens-$$n.txt; \
	    $(DUMP_LLAMA) -m $(TINY) -o $$ref --tokens out/tokens-$$n.txt -n 16 -ngl 99 \
	      --last 1 --always '$(F16_INPUTS)'; \
	  fi; \
	  $(BRINGUP) $(TINY) $$ref $$out --ref-f16-inputs --dump-generated; \
	  $(UV) python reference/compare_dump.py $$out $$ref --all; \
	done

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

# The same with one prompt of 1898 tokens, up to 1961 tokens, where every block is still kept. This
# reads the prompt one token at a time, so it takes about a minute.
long-check:
	$(MAKE) real-check PROMPTS=long

# References of long texts, 2916 and 8094 tokens. They hold the indexer's scores and blocks and the
# logits of 64 steps. The second one of each is fed the same tokens, with llama.cpp's fusion off.
# note(johnkimec): that only changes how llama.cpp rounds, by 2e-5 in the logits of the tiny model. in
# the real one it is enough for another top token at 2 of 64 steps at 2916 tokens and 4 at 8094.
# Two more prompts have 16137 and 31765 tokens. They are chapters of Sailing Alone Around the World
# (Joshua Slocum, 1900) and Unbeaten Tracks in Japan (Isabella Bird, 1880), Project Gutenberg eBooks
# 6317 and 2184. The first run makes their references and takes about an hour, a later one 15
# minutes, so they only run when asked for
#   make past-2048-check LONG_REFS="long16000 long32000"
LONG_REFS := long3000 long8000
$(LONG_REFS:%=refs/real-%/manifest.json): refs/real-%/manifest.json:
	$(DUMP_LLAMA) -m $(REAL) -o refs/real-$* -p "$$(cat reference/prompts/$*.txt)" -n 64 -ngl 99 \
	  --last 1 --filter '^indexer_(score|sel)-'

$(LONG_REFS:%=refs/real-%-again/manifest.json): refs/real-%-again/manifest.json: \
	refs/real-%/manifest.json
	$(UV) python -c "import json; m = json.load(open('$<')); \
	  print(*m['prompt_tokens'], *m['generated_tokens'][:-1])" > out/tokens-$*-again.txt
	GGML_METAL_FUSION_DISABLE=1 $(DUMP_LLAMA) -m $(REAL) -o refs/real-$*-again \
	  --tokens out/tokens-$*-again.txt -n 1 -ngl 99 --last 64 --filter '^$$'

# The real model after 2048 tokens against llama.cpp, one token at a time and in batches. Judged are
# the blocks each side picks from its own scores, layer 3's scores, and the top token of the steps
# where llama.cpp's two best tokens are further apart than its own rounding moves them (the rule is
# in compare_blocks.py). Takes about 4 minutes.
# note(johnkimec): every run happens even after a failure. the last line lists what failed.
past-2048-check: release $(LONG_REFS:%=refs/real-%/manifest.json) \
	$(LONG_REFS:%=refs/real-%-again/manifest.json)
	@set -e; bad=; for p in $(LONG_REFS); do for way in --no-batch ""; do \
	  out=out/real-$$p$$way; \
	  $(BRINGUP) $(REAL) refs/real-$$p $$out --generate --follow $$way --length=32768 \
	    --dump-layers=3,7,23,39 --dump-generated; \
	  $(UV) python reference/compare_blocks.py $$out refs/real-$$p --again refs/real-$$p-again \
	    --judge 3 || bad="$$bad $$p$$way"; \
	done; done; \
	if [ -n "$$bad" ]; then echo "past-2048-check FAILED:$$bad"; exit 1; fi; \
	echo "past-2048-check PASS"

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
# and 13). 2050 and 2054 are just below and above 2052, from where the indexer drops blocks. 4101 has
# 2048 tokens in batches where every token picks its own 512 of up to 1024 blocks.
# Then the real model must still give llama.cpp's tokens on all 4 prompts.
# note(johnkimec): against our own one-token path, since llama.cpp rounds differently in batches.
# note(johnkimec): the indexer's pooled keys are compared too, as the first generated token reads
# them. the logits cannot show an error there while the mask keeps every block.
# note(johnkimec): the last layer runs the attention for one token only, so with 4 layers no
# attention of many tokens is tested. the 8-layer model is there for that, and only its layer 3 is
# judged, by the attention output of every token (prompt_attn_pregate-3), the indexer's keys and the
# K and V caches. layer 7, the logits and the tokens are printed but not judged. four more layers of
# random weights grow the last bits past 1e-4 there, and at 267 tokens the top two logits nearly tie.
# note(johnkimec): past 2048 tokens the two paths can pick another block where two scores nearly tie
# at the cut, 19 of 2053 tokens at 4101. one other block moves a token's attention by up to 7e-2, so
# there compare_blocks.py judges the attention of the tokens with the same blocks. it also checks that
# every token on both sides reads the best blocks of its own scores, and lists the near ties.
# note(johnkimec): every length runs even after a failure. the last line lists what failed.
BATCH_LENGTHS := 127 128 159 161 259 266 267 271 288 299 300 515 525 2050 2054 4101
batch-check: release $(TINY8) refs/real-long8000/manifest.json
	$(MAKE) real-check PROMPTS="$(PROMPTS) long" BRINGUP_FLAGS=
	@set -e; bad=; info=; for m in tiny tiny8; do for n in $(BATCH_LENGTHS); do \
	  model=models/$$m/$$m-Q4_K_M.gguf; ref=refs/$$m-batch-$$n; out=out/$$m-batch-$$n; \
	  layers=0,1,2,3; if [ $$m = tiny8 ]; then layers=3,7; fi; \
	  if [ ! -f $$ref/manifest.json ]; then \
	    from=long; if [ $$n -gt 1898 ]; then from=long8000; fi; \
	    head -n $$n refs/real-$$from/tokens.txt > out/tokens-$$n.txt; \
	    $(DUMP_LLAMA) -m $$model -o $$ref --tokens out/tokens-$$n.txt -n 8 -ngl 99 \
	      --last 1 --filter '^$$'; \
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
	    if [ $$n -le 2048 ]; then \
	      $(UV) python reference/compare_dump.py $$out $$out-one --step $$((n - 1)) \
	        --only '^prompt_attn_pregate-3$$' || bad="$$bad $$m-$$n-attention"; \
	    else \
	      $(UV) python reference/compare_blocks.py $$out $$out-one --judge 3 \
	        || bad="$$bad $$m-$$n-blocks"; \
	    fi; \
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
# Then --temp and --seed of generate with the tiny model.
sampler-check: release
	CC=clang CXX=clang++ cmake -S reference/dump_llama -B build/dump_llama -DCMAKE_BUILD_TYPE=Release
	cmake --build build/dump_llama --target dump_samples -j
	$(UV) python tests/sampler.py build/release/bin/sampler build/dump_llama/dump_samples refs
	$(UV) python tests/generate.py $(TINY) build/release/bin/generate

# The chat program in a terminal with the tiny model. Then three conversations of 3 turns with the
# real one, against llama.cpp on the same messages and against a new engine per turn. Then going on
# from the last turn, with both models. Every turn has to give the tokens of a new engine that reads
# everything, and the same bytes in all states and caches. Takes about 7 minutes.
chat-check: release
	CC=clang CXX=clang++ cmake -S reference/dump_llama -B build/dump_llama -DCMAKE_BUILD_TYPE=Release
	cmake --build build/dump_llama --target dump_chat -j
	$(UV) python tests/chat_terminal.py $(TINY) build/release/bin/chat $(DUMP_CHAT)
	$(UV) python tests/chat_turns.py $(REAL) build/release/bin/chat_turns $(DUMP_CHAT) refs/chat
	build/release/bin/chat_go_on $(TINY) reference/prompts/long8000.txt
	build/release/bin/chat_go_on $(REAL) reference/prompts/long8000.txt
