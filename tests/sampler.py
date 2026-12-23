"""Compare the engine's sampler with llama.cpp's, token for token.

uv run python tests/sampler.py build/release/bin/sampler build/dump_llama/dump_samples refs

Both draw from the same logits with the same seeds. The logits are the real model's after some of
the tokens in refs/real-*, which make real-check writes, and small made-up ones, flat, steep and
with many equal values.
"""

import argparse
import struct
import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path

import numpy as np

Array = np.ndarray
TEMPERATURES = [0.2, 0.7, 1.0, 1.5]
# Top-k (0 for all tokens) with top-p. llama.cpp sorts in another way above 128.
CUTS = [(0, 0.3), (0, 0.8), (0, 0.95), (0, 1.0), (1, 0.95), (20, 0.95), (20, 1.0), (128, 0.95)]


def real_logits(refs: Path) -> list[tuple[str, Array]]:
    out = []
    for prompt in ("prose", "code", "korean"):
        steps = sorted((refs / f"real-{prompt}").glob("step*/logits.npy"))
        if not steps:
            sys.exit(f"no logits in {refs}/real-{prompt}, run make real-check first")
        out += [("real", np.load(p)) for p in steps[5 :: len(steps) // 6]]
    return out


def made_up_logits() -> list[tuple[str, Array]]:
    rng = np.random.default_rng(1)
    return [
        ("one token", np.zeros(1)),
        ("flat", rng.normal(0, 0.1, 5000)),
        ("steep", rng.normal(0, 8, 5000)),
        ("equal in pairs", np.repeat(np.arange(500) / 50, 2)),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", help="build/release/bin/sampler")
    ap.add_argument("llama", help="build/dump_llama/dump_samples")
    ap.add_argument("refs", type=Path)
    args = ap.parse_args()

    groups = real_logits(args.refs) + made_up_logits()
    settings = list(product(TEMPERATURES, CUTS))
    draws = 40
    blob, names = [], []
    for g, (name, logits) in enumerate(groups):
        blob += [struct.pack("<I", logits.size), logits.astype("<f4").tobytes()]
        blob.append(struct.pack("<I", len(settings)))
        for s, (temp, (top_k, top_p)) in enumerate(settings):
            blob.append(struct.pack("<fIfII", temp, top_k, top_p, 1000 * g + s, draws))
            names.append((name, temp, top_k, top_p))

    with tempfile.TemporaryDirectory() as tmp:
        cases = Path(tmp) / "cases.bin"
        cases.write_bytes(b"".join(blob))
        outs = [Path(tmp) / "engine.txt", Path(tmp) / "llama.txt"]
        programs = [
            subprocess.Popen([program, cases, out], stdout=subprocess.PIPE, text=True)
            for program, out in zip((args.engine, args.llama), outs, strict=True)
        ]
        times = [p.communicate()[0].strip() for p in programs]
        if any(p.returncode for p in programs):
            sys.exit("sampler-check FAILED: a program failed")
        ours, theirs = ([line.split() for line in out.read_text().splitlines()] for out in outs)

    if not len(ours) == len(theirs) == len(names):
        sys.exit("sampler-check FAILED: a line is missing")
    totals: dict[str, list[int]] = {}
    for (name, temp, top_k, top_p), a, b in zip(names, ours, theirs, strict=True):
        differ = sum(x != y for x, y in zip(a, b, strict=True))
        total = totals.setdefault(name, [0, 0, 0])
        total[0] += len(a)
        total[1] += differ
        total[2] += len(set(a))
        if differ:
            print(
                f"DIFFERS {name}, temperature {temp}, top-k {top_k}, top-p {top_p}, {differ} of {len(a)}"
            )
    for name, (n, differ, distinct) in totals.items():
        print(f"{name:16} {n:6} tokens drawn, {differ} differ, {distinct} different ones")
    if any(t[1] for t in totals.values()):
        sys.exit("sampler-check FAILED")
    print(f"sampler-check PASS: every token is llama.cpp's, {times[0]}")


if __name__ == "__main__":
    main()
