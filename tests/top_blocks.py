"""Check the kernel that picks a token's 512 blocks alone, against NumPy.

uv run python tests/top_blocks.py build/release/bin/top_blocks

The scores are random, all 0, all equal, whole numbers (every rank is a tie), mostly 0 with the cut
inside the ties, apart by one step of fp32 only, and rising or falling with the block number. Of
blocks that tie at the cut the lowest numbers have to win, as in llama.cpp.
"""

import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

TOP = 512
BLOCK = 4  # tokens
TOKENS = 32  # per kind of scores
# The first token's position. The first one that needs a choice is 2051, where block 512 is full.
POSITIONS = (2048, 3000, 4095, 8191, 16383, 32768 - TOKENS)

Rows = Callable[[np.random.Generator, int], np.ndarray]
KINDS: dict[str, Rows] = {
    "random": lambda r, n: r.gamma(2.0, 0.5, (TOKENS, n)),
    "all 0": lambda _, n: np.zeros((TOKENS, n)),
    "all equal": lambda _, n: np.full((TOKENS, n), 1.5),
    "whole numbers": lambda r, n: r.integers(0, 5, (TOKENS, n)),
    "mostly 0": lambda r, n: np.maximum(r.normal(-1, 1, (TOKENS, n)), 0) * (n > 2 * TOP or 0.5),
    "one step apart": lambda r, n: 1.5 + r.integers(0, 3, (TOKENS, n)) * 2.0**-23,
    "rising": lambda _, n: np.tile(np.arange(n) / n, (TOKENS, 1)),
    "falling": lambda _, n: np.tile(1 - np.arange(n) / n, (TOKENS, 1)),
}


def top_blocks(scores: np.ndarray) -> np.ndarray:
    """The TOP largest of one token's scores, the lowest block first in a tie, then sorted."""
    return np.sort(np.argsort(-scores, kind="stable")[:TOP])


def run(binary: str, pos: int, scores: np.ndarray) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        scores.tofile(d / "scores.f32")
        args = [binary, str(pos), str(scores.shape[1]), str(d / "scores.f32"), str(d / "out.u32")]
        subprocess.run(args, check=True)
        return np.fromfile(d / "out.u32", np.uint32).reshape(-1, TOP)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    rng = np.random.default_rng(0)
    ok = True
    for pos in POSITIONS:
        n_blocks = [(pos + t + 1) // BLOCK for t in range(TOKENS)]
        rows = [kind(rng, n_blocks[-1]).astype(np.float32) for kind in KINDS.values()]
        wrong = []
        ties = 0
        for name, scores in zip(KINDS, rows, strict=True):
            # A block that is not full yet must not be read, so it gets a score that would win.
            for t, n in enumerate(n_blocks):
                scores[t, n:] = 1e9
            got = run(sys.argv[1], pos, scores)
            want = np.stack([top_blocks(s[:n]) for s, n in zip(scores, n_blocks, strict=True)])
            if not np.array_equal(got, want):
                wrong.append(f"{name} ({int((got != want).any(axis=1).sum())} tokens)")
            for s, n in zip(scores, n_blocks, strict=True):
                order = np.sort(s[:n])[::-1]
                ties += int(n > TOP and order[TOP - 1] == order[TOP])
        ok = ok and not wrong
        print(
            f"position {pos:5d}, {n_blocks[0]} blocks: {len(KINDS) * TOKENS} tokens, {ties} with a "
            f"tie at the cut  {'FAIL: ' + ', '.join(wrong) if wrong else 'ok'}"
        )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
