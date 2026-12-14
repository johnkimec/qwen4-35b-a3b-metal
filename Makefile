UV := uv run --frozen
BUILD_DIR := build
PYTHON_DIRS := src tests background

.PHONY: check format-check lint typecheck build format lint-fix \
	format-check-python format-check-cpp lint-python lint-cpp

check: format-check lint typecheck

format-check: format-check-python format-check-cpp

lint: lint-python lint-cpp

typecheck:
	$(UV) pyright

build:
	cmake -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
	cmake --build $(BUILD_DIR)

format-check-python:
	$(UV) ruff format --check $(PYTHON_DIRS)

lint-python:
	$(UV) ruff check $(PYTHON_DIRS)

format-check-cpp:
	@files="$$(find src tests \( -name '*.cpp' -o -name '*.cc' -o -name '*.cxx' -o -name '*.h' -o -name '*.hpp' -o -name '*.hh' -o -name '*.mm' \) -type f)"; \
	if [ -z "$$files" ]; then \
		echo "clang-format: no C++ files"; \
	else \
		$(UV) clang-format --dry-run --Werror $$files; \
	fi

lint-cpp: build
	@files="$$(find src tests \( -name '*.cpp' -o -name '*.cc' -o -name '*.cxx' \) -type f)"; \
	if [ -z "$$files" ]; then \
		echo "clang-tidy: no C++ files"; \
	else \
		$(UV) clang-tidy -p $(BUILD_DIR) --warnings-as-errors='*' $$files; \
	fi

format:
	$(UV) ruff format $(PYTHON_DIRS)
	@files="$$(find src tests \( -name '*.cpp' -o -name '*.cc' -o -name '*.cxx' -o -name '*.h' -o -name '*.hpp' -o -name '*.hh' -o -name '*.mm' \) -type f)"; \
	if [ -n "$$files" ]; then \
		$(UV) clang-format -i $$files; \
	fi

lint-fix:
	$(UV) ruff check --fix $(PYTHON_DIRS)
