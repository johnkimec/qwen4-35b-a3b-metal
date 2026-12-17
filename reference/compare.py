"""Compare logits from two runs until their input tokens differ. The second run is the reference.

The top token must match at every compared step. Cosine similarity must meet --min-cos
until the runs first select different experts. Use --strict to enforce it at every step.

uv run python reference/compare.py refs/tiny-hf refs/tiny-bf16
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def input_tokens(d: Path) -> list[int]:
    m = json.loads((d / "manifest.json").read_text())
    if "input_tokens" in m:  # dump_hf.py
        return m["input_tokens"]
    prompt, gen = m["prompt_tokens"], m["generated_tokens"]  # dump_llama
    return (prompt + gen)[: len(prompt) + max(0, len(gen) - 1)]


def load(d: Path, step: int) -> np.ndarray:
    return np.load(d / f"step{step:03d}" / "logits.npy").astype(np.float64)


def experts(d: Path, step: int, layer: int) -> np.ndarray | None:
    f = d / f"step{step:03d}" / f"ffn_moe_logits-{layer}.npy"
    return np.load(f).astype(np.float64).ravel() if f.exists() else None


def routing_diffs(a_dir: Path, b_dir: Path, step: int, k: int) -> list[str] | None:
    """One line per layer whose top-k experts differ. None if router logits are missing."""
    out: list[str] = []
    layer = 0
    while (ra := experts(a_dir, step, layer)) is not None:
        rb = experts(b_dir, step, layer)
        if rb is None:
            return None
        sa, sb = set(np.argsort(ra)[-k:].tolist()), set(np.argsort(rb)[-k:].tolist())
        if sa != sb:
            ob = np.sort(rb)[::-1]
            out.append(
                f"step {step} layer {layer}: only a {sorted(sa - sb)}, only b {sorted(sb - sa)}, "
                f"b's gap between expert {k} and {k + 1}: {ob[k - 1] - ob[k]:.5f}"
            )
        layer += 1
    return out if layer > 0 else None


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path, help="dump dir under test")
    ap.add_argument("b", type=Path, help="reference dump dir")
    ap.add_argument("--min-cos", type=float, default=0.999)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--experts-k", type=int, default=8, help="experts per token")
    ap.add_argument("--strict", action="store_true", help="judge cos after a routing flip too")
    args = ap.parse_args()

    ta, tb = input_tokens(args.a), input_tokens(args.b)
    n = 0
    while n < min(len(ta), len(tb)) and ta[n] == tb[n]:
        n += 1
    if n < max(len(ta), len(tb)):
        print(f"inputs match for steps 0..{n - 1} of {len(ta)} / {len(tb)}; comparing those")
    if n == 0:
        sys.exit("no common steps")

    k = args.topk
    flip = n  # first step whose expert choice differs
    have_router = True
    for i in range(n):
        d = routing_diffs(args.a, args.b, i, args.experts_k)
        if d is None:
            have_router = False
            break
        if d:
            flip = min(flip, i)
            print("\n".join(d))
    if have_router and flip == n:
        print("routing: same experts at every step and layer")
    elif have_router:
        print(f"routing: first difference at step {flip}")
    print()
    print(f"a = {args.a}\nb = {args.b} (reference)\n")
    print(
        f"{'step':>4} {'in':>7} {'top a':>7} {'top b':>7} {'margin b':>9} {'max|a-b|':>9} "
        f"{'rel':>8} {'cos':>9} {'KL(b||a)':>9} {f'top{k}':>5}"
    )
    fails = []
    worst_cos, worst_rel = 1.0, 0.0
    for i in range(n):
        a, b = load(args.a, i), load(args.b, i)
        if a.shape != b.shape:
            sys.exit(f"step {i}: shape {a.shape} vs {b.shape}")
        top_a, top_b = int(a.argmax()), int(b.argmax())
        sb = np.sort(b)
        margin = sb[-1] - sb[-2]  # how close the reference's top-2 are
        diff = np.abs(a - b).max()
        rel = diff / np.abs(b).max()
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        lb = log_softmax(b)
        kl = float((np.exp(lb) * (lb - log_softmax(a))).sum())
        overlap = len(set(np.argsort(a)[-k:]) & set(np.argsort(b)[-k:]))
        judged = args.strict or i < flip
        ok = top_a == top_b and (cos >= args.min_cos or not judged)
        if not ok:
            fails.append(i)
        if judged:
            worst_cos, worst_rel = min(worst_cos, cos), max(worst_rel, rel)
        flag = "" if ok else "  FAIL" + ("  (near tie)" if top_a != top_b and margin < diff else "")
        if ok and not judged and cos < args.min_cos:
            flag = "  (after routing flip)"
        print(
            f"{i:4d} {ta[i]:7d} {top_a:7d} {top_b:7d} {margin:9.4f} {diff:9.4f} "
            f"{rel:8.2e} {cos:9.6f} {kl:9.2e} {overlap:>3}/{k}{flag}"
        )

    scope = "all steps" if args.strict or flip == n else f"steps 0..{flip - 1}"
    print(f"\nworst cos {worst_cos:.6f}, worst rel {worst_rel:.2e} ({scope})")
    if fails:
        print(f"FAIL at steps {fails} (top token must match; cos >= {args.min_cos} on {scope})")
        sys.exit(1)
    print(f"PASS: same top token at all {n} steps, cos >= {args.min_cos} on {scope}")


if __name__ == "__main__":
    main()
