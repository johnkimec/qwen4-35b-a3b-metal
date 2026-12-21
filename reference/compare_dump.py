"""Compare an engine dump with a llama.cpp reference dump, tensor by tensor.

Both dirs hold stepNNN/<name>.npy in dump_llama's layout (src/dump.h writes the engine side).
Only tensors the engine wrote are compared, in the order llama.cpp computed them, so the first
FAIL is where the engine first goes wrong. A tensor passes when its relative error
|a - b| / |b| is at most --max-rel (1e-4 by default).

The reference is refs/tiny-metal, dumped from llama.cpp's Metal backend, which keeps x in fp32
inside matvecs as the engine does. refs/tiny (CPU backend) rounds x to Q8_0 or BF16 inside those
dots and differs by up to ~1e-2, so against it only a loose --max-rel makes sense.

Once the engine picks different experts than llama.cpp (ffn_moe_logits-*), everything after it
differs by design. Those tensors are shown but only judged with --strict.

The engine must run the same tokens as the reference (refs/tiny-metal/manifest.json): step N
feeds input token N.

uv run python reference/compare_dump.py out/tiny refs/tiny-metal
uv run python reference/compare_dump.py out/tiny refs/tiny-metal --step 0 --only 'norm|hc_'
uv run python reference/compare_dump.py out/tiny refs/tiny --max-rel 1e-2
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np


def graph_order(step_dir: Path) -> list[str]:
    """Tensor names in the order llama.cpp computed them."""
    # note(johnkimec): dump_llama writes each file as the graph computes it, so file times give
    # the order. a copy that lost the times falls back to sorting by name.
    files = sorted(step_dir.glob("*.npy"), key=lambda f: (f.stat().st_mtime_ns, f.name))
    return [f.stem for f in files]


def top_k_gap(logits: np.ndarray, k: int) -> float:
    """How far apart the k-th and (k+1)-th router logits are."""
    s = np.sort(logits)[::-1]
    return float(s[k - 1] - s[k]) if s.size > k else float("inf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path, help="engine dump dir")
    ap.add_argument("b", type=Path, help="reference dump dir (refs/tiny-metal)")
    ap.add_argument("--step", type=int, help="compare one step only")
    ap.add_argument("--only", help="regex on tensor names")
    # note(johnkimec): 1e-4 since Dec 20. the engine matches refs/tiny-metal to 4.9e-7 on layer 0,
    # so 1e-4 leaves about 200x headroom and still catches real bugs that 1e-2 let through.
    ap.add_argument("--max-rel", type=float, default=1e-4)
    ap.add_argument("--experts-k", type=int, default=8, help="experts per token")
    ap.add_argument("--strict", action="store_true", help="judge tensors after a routing flip too")
    args = ap.parse_args()

    steps = sorted(int(d.name[4:]) for d in args.a.glob("step[0-9][0-9][0-9]") if d.is_dir())
    if args.step is not None:
        steps = [s for s in steps if s == args.step]
    if not steps:
        sys.exit(f"no steps to compare in {args.a}")
    only = re.compile(args.only) if args.only else None

    print(f"a = {args.a}\nb = {args.b} (reference)\n")
    print(f"{'step':>4}  {'tensor':<32} {'shape':<16} {'rel':>9} {'cos':>9} {'max|a-b|':>9}")
    flipped = False  # experts differed earlier, so later tensors are expected to differ
    n_ok, fails, extra = 0, [], []
    worst_rel = 0.0
    for step in steps:
        a_dir, b_dir = args.a / f"step{step:03d}", args.b / f"step{step:03d}"
        if not b_dir.is_dir():
            sys.exit(f"step {step}: no reference dir {b_dir}")
        mine = {f.stem for f in a_dir.glob("*.npy")}
        order = graph_order(b_dir)
        extra += [f"step {step}: {n}" for n in sorted(mine - set(order))]
        for name in order:
            if name not in mine or (only and not only.search(name)):
                continue
            a = np.load(a_dir / f"{name}.npy").astype(np.float64)
            b = np.load(b_dir / f"{name}.npy").astype(np.float64)
            shape = "x".join(map(str, b.shape))
            if a.size != b.size:
                fails.append(f"step {step} {name}")
                print(f"{step:4d}  {name:<32} {shape:<16} FAIL: engine shape {a.shape}")
                continue
            note = "" if a.shape == b.shape else f"  (engine shape {a.shape})"
            a, b = a.ravel(), b.ravel()
            # note(johnkimec): masked attention scores hold -inf. both sides must have the same
            # non-finite values in the same places, then only the finite ones are measured.
            fin = np.isfinite(b)
            same_nonfinite = np.array_equal(np.isfinite(a), fin) and np.array_equal(
                a[~fin], b[~fin], equal_nan=True
            )
            if not same_nonfinite:
                fails.append(f"step {step} {name}")
                print(f"{step:4d}  {name:<32} {shape:<16} FAIL: inf or nan in different places")
                continue
            a, b = a[fin], b[fin]
            nb = np.linalg.norm(b)
            if nb > 0:
                rel = float(np.linalg.norm(a - b) / nb)
            else:
                rel = float(np.abs(a).max()) if a.size else 0.0
            na = np.linalg.norm(a)
            cos = float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")
            diff = float(np.abs(a - b).max()) if a.size else 0.0

            judged = args.strict or not flipped
            ok = rel <= args.max_rel or not judged
            if judged:
                worst_rel = max(worst_rel, rel)
            if not ok:
                fails.append(f"step {step} {name}")
                note += "  FAIL"
            elif not judged:
                note += "  (after routing flip)"
            else:
                n_ok += 1

            if name.startswith("ffn_moe_logits"):
                k = args.experts_k
                sa, sb = set(np.argsort(a)[-k:].tolist()), set(np.argsort(b)[-k:].tolist())
                if sa != sb:
                    flipped = True
                    note += (
                        f"  EXPERTS DIFFER: only engine {sorted(sa - sb)}, only ref "
                        f"{sorted(sb - sa)}, ref gap {top_k_gap(b, k):.5f}"
                    )
            print(f"{step:4d}  {name:<32} {shape:<16} {rel:9.2e} {cos:9.6f} {diff:9.2e}{note}")

    if extra:
        print("\nno reference for (check the name): " + ", ".join(extra))
    print(f"\n{n_ok} passed, {len(fails)} failed, worst judged rel {worst_rel:.2e}")
    if flipped and not args.strict:
        print("experts differed at some point: later tensors not judged (--strict to judge them)")
    if fails:
        print(f"first failure: {fails[0]} (look at what feeds it)")
        sys.exit(1)
    if n_ok == 0:
        sys.exit("nothing compared: did the engine write any tensors the reference has?")
    print(f"PASS: every compared tensor within rel {args.max_rel:g}")


if __name__ == "__main__":
    main()
