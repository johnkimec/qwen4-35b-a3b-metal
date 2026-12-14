#!/bin/sh
uv run --frozen ruff check "$@"
status=$?
if [ "$status" -ne 0 ]; then
  echo "Fix with: make lint-fix" >&2
  exit "$status"
fi
