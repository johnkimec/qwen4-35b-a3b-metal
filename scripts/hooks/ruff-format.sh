#!/bin/sh
uv run --frozen ruff format --check "$@"
status=$?
if [ "$status" -ne 0 ]; then
  echo "Fix with: make format" >&2
  exit "$status"
fi
