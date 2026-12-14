#!/bin/sh
uv run --frozen clang-format --dry-run --Werror "$@"
status=$?
if [ "$status" -ne 0 ]; then
  echo "Fix with: make format" >&2
  exit "$status"
fi
