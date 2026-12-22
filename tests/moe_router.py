"""Check the moe_router kernel alone against NumPy, with 16, 128 and 256 experts.

uv run python tests/moe_router.py build/release/bin/moe_router

The rows are random logits, logits whose 8 largest all sit above expert 127, one winner at each
expert in turn, exact ties across the two halves, and one expert that takes all the weight.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

N_USED = 8
MIN_SUM = 6.103515625e-5
# note(johnkimec): exp and the sums are fp32 on the GPU and fp64 here. fp32 steps are 6e-8.
MAX_REL = 1e-6


def rows(n: int) -> np.ndarray:
    rng = np.random.default_rng(n)
    out = [rng.normal(0, 3, (500, n))]
    high = rng.normal(0, 1, (200, n))
    high[:, n // 2 :] += 12
    out.append(high)
    winner = rng.normal(0, 1, (n, n))
    winner[np.arange(n), np.arange(n)] = 9
    out.append(winner)
    # Whole numbers from 0 to 4, so every rank is a tie. The last row is all equal.
    ties = rng.integers(0, 5, (200, n)).astype(np.float64)
    ties[-1] = 1
    out.append(ties)
    alone = np.full((1, n), -200.0)
    alone[0, n - 1] = 50
    out.append(alone)
    return np.concatenate(out).astype(np.float32)


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float((np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)).max())


def check(binary: str, n: int) -> bool:
    x = rows(n)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        x.tofile(d / "logits.f32")
        args = [binary, str(n), str(N_USED), str(MIN_SUM), str(d / "logits.f32"), tmp]
        subprocess.run(args, check=True)
        probs = np.fromfile(d / "probs.f32", np.float32).reshape(-1, n)
        ids = np.fromfile(d / "ids.u32", np.uint32).reshape(-1, N_USED)
        w = np.fromfile(d / "weights.f32", np.float32).reshape(-1, 2 * N_USED + 2)

    x64 = x.astype(np.float64)
    e = np.exp(x64 - x64.max(axis=1, keepdims=True))
    p = e / e.sum(axis=1, keepdims=True)
    # A stable sort of the logits puts the lower expert first in a tie, as the kernel does.
    want = np.argsort(-x64, axis=1, kind="stable")[:, :N_USED]
    chosen = np.take_along_axis(p, want, axis=1)
    total = chosen.sum(axis=1, keepdims=True)
    clamped = np.maximum(total, MIN_SUM)
    want_w = np.concatenate([chosen, total, clamped, chosen / clamped], axis=1)

    same = int((ids == want).all(axis=1).sum())
    rel_p, rel_w = rel(probs, p), rel(w, want_w)
    above = int((want > 127).sum())
    ok = same == len(x) and rel_p <= MAX_REL and rel_w <= MAX_REL
    print(
        f"{n:3d} experts: {same}/{len(x)} rows pick the same {N_USED} in the same order "
        f"({above} picks above 127), worst rel probs {rel_p:.1e}, weights {rel_w:.1e}"
        f"  {'ok' if ok else 'FAIL'}"
    )
    return ok


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    results = [check(sys.argv[1], n) for n in (16, 128, 256)]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
