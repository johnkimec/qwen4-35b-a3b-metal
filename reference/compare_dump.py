"""Compare an engine dump with a llama.cpp reference dump, tensor by tensor.

Both dirs hold stepNNN/<name>.npy in dump_llama's layout (src/dump.h writes the engine side).
Only tensors the engine wrote are compared, in the order llama.cpp computed them, so the first
FAIL is where the engine first goes wrong. A tensor passes when its relative error
|a - b| / |b| is at most --max-rel (1e-4 by default). shared_expert_gate-N is the one exception,
judged by |a - b| / sum|w x| with a limit of 1e-6 (gate_terms_sum). Its line and the summary say so.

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
import json
import re
import sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader

GATE_NAME = re.compile(r"shared_expert_gate-(\d+)")
GATE_LIMIT = 1e-6  # on |a - b| / sum|w x|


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


def gate_weights(b: Path) -> dict[int, np.ndarray]:
    """Each layer's shared expert gate row, from the GGUF the reference was made from."""
    manifest = b / "manifest.json"
    if not manifest.is_file():
        return {}
    model = Path(json.loads(manifest.read_text()).get("model", ""))
    if not model.is_file():
        return {}
    out = {}
    for t in GGUFReader(model).tensors:
        m = re.fullmatch(r"blk\.(\d+)\.ffn_gate_inp_shexp\.weight", t.name)
        if m and t.tensor_type.name == "F32":
            out[int(m[1])] = np.asarray(t.data, dtype=np.float64).ravel()
    return out


def gate_terms_sum(w: np.ndarray | None, x_file: Path) -> float | None:
    """sum|w x| of a shared expert gate, x from the reference. None if it cannot be computed."""
    # note(johnkimec): the gate is one dot product whose terms can cancel, so rel blows up near 0.
    # at layer 1 step 10 it is 0.000446 from products summing to 15.0 in size, and llama.cpp's own
    # value is rel 1.85e-4 from an fp64 dot on its own input. rounding grows with the terms, not
    # with what is left of them, so the error is measured against the terms.
    if w is None or not x_file.is_file():
        return None
    x = np.load(x_file).astype(np.float64).ravel()
    if x.size != w.size:
        return None
    total = float(np.abs(w * x).sum())
    return total if np.isfinite(total) and total > 0 else None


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
    # note(johnkimec): without it a tensor the engine stopped writing, or one after a routing flip,
    # is left out and the run can still pass.
    ap.add_argument(
        "--all", action="store_true", help="fail unless every reference tensor is judged"
    )
    args = ap.parse_args()

    steps = sorted(int(d.name[4:]) for d in args.a.glob("step[0-9]*") if d.is_dir())
    if args.step is not None:
        steps = [s for s in steps if s == args.step]
    if not steps:
        sys.exit(f"no steps to compare in {args.a}")
    only = re.compile(args.only) if args.only else None
    gate_w = gate_weights(args.b)

    print(f"a = {args.a}\nb = {args.b} (reference)\n")
    print(f"{'step':>4}  {'tensor':<32} {'shape':<16} {'rel':>9} {'cos':>9} {'max|a-b|':>9}")
    flipped = False  # experts differed earlier, so later tensors are expected to differ
    n_ok, fails, extra = 0, [], []
    worst_rel = 0.0
    n_gate, worst_gate = 0, 0.0
    # note(johnkimec): dump_llama --always leaves steps with a few inputs only. a whole step has logits.
    n_ref = sum(1 for f in args.b.glob("step[0-9]*/*.npy") if (f.parent / "logits.npy").is_file())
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
            within = rel <= args.max_rel
            gate = GATE_NAME.fullmatch(name)
            terms = None
            if gate:
                x_file = b_dir / f"hc_mixed-{gate[1]}.1.npy"
                terms = gate_terms_sum(gate_w.get(int(gate[1])), x_file)
                if terms is None:
                    note += "  (no weight or input for sum|w x|, judged by rel)"
            if terms is not None:
                err = diff / terms
                within = err <= GATE_LIMIT
                note += f"  [judged by |a-b|/sum|w x| = {err:.2e}, limit {GATE_LIMIT:g}, not rel]"
                if judged:
                    n_gate += 1
                    worst_gate = max(worst_gate, err)
            elif judged:
                worst_rel = max(worst_rel, rel)
            ok = within or not judged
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
    if n_gate:
        print(
            f"{n_gate} of them shared_expert_gate, judged by |a-b|/sum|w x| instead of rel: "
            f"worst {worst_gate:.2e}, limit {GATE_LIMIT:g}"
        )
    if flipped and not args.strict:
        print("experts differed at some point: later tensors not judged (--strict to judge them)")
    if fails:
        print(f"first failure: {fails[0]} (look at what feeds it)")
        sys.exit(1)
    if args.all and n_ok != n_ref:
        sys.exit(f"--all: only {n_ok} of the {n_ref} reference tensors were judged")
    if n_ok == 0:
        sys.exit("nothing compared: did the engine write any tensors the reference has?")
    other = f", shared_expert_gate within {GATE_LIMIT:g} of sum|w x|" if n_gate else ""
    print(f"PASS: every compared tensor within rel {args.max_rel:g}{other}")


if __name__ == "__main__":
    main()
