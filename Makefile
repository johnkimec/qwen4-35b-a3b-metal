UV := uv run --frozen
BUILD_DIR := build/debug
PYTHON_DIRS := src tests background

.PHONY: check format-check lint typecheck build format lint-fix \
	format-check-python format-check-cpp lint-python lint-cpp release clean hf-check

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
