r"""Compare the blocks the indexer picks past 2048 tokens, in two dumps of the same tokens.

a is a dump of the engine. b is another one, or a reference from dump_llama with indexer_score and
indexer_sel. Compared are the prompt's tokens (prompt_indexer_score-N, prompt_indexer_blocks-N and
prompt_attn_pregate-N, if both dumps have them) and the steps after it.

Always judged, on both sides: a token's blocks have to be the 512 with the largest of its own
scores, the lowest numbers first in a tie. That is exact. So where the two sides pick other blocks
their scores differ, and by at least the gap between the scores around the cut. Those near ties are
listed with their gap, apart from everything else.

With --judge 3 the scores of layer 3 have to be within rel 1e-4, and so does the attention of the
prompt's tokens that have the same blocks on both sides.

With --again the top token of every step is judged too. again is the reference made once more with
GGML_METAL_FUSION_DISABLE=1, which only changes how llama.cpp rounds. The rule, for each step:
  gap    how far llama.cpp's best token is above its second best
  moves  how much the gap of the same two tokens differs in again
A step is judged if gap > moves and again has the same best token. Otherwise llama.cpp's rounding
decides it, and it is listed with what the engine picks. The check fails if more than a quarter of
the steps are not judged.

uv run python reference/compare_blocks.py out/tiny8-batch-4101 out/tiny8-batch-4101-one --judge 3
uv run python reference/compare_blocks.py out/real-long3000 refs/real-long3000 \
    --again refs/real-long3000-again
"""

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TOP = 512  # blocks
BLOCK = 4  # tokens
KEEP_ALL = 2048  # tokens. up to there every block is read
MAX_REL = 1e-4
MAX_NOT_JUDGED = 0.25  # of the steps


@dataclass
class Token:
    """One token on one side. blocks are the ones it reads, rising."""

    scores: np.ndarray
    blocks: np.ndarray


@dataclass
class Rows:
    """The same tokens of one layer on both sides."""

    pos: list[int]
    a: list[Token]
    b: list[Token]
    attention: tuple[np.ndarray, np.ndarray] | None = None


def load(dump: Path, step: int, name: str) -> np.ndarray:
    return np.load(dump / f"step{step:03d}" / f"{name}.npy")


def step_token(dump: Path, step: int, layer: int) -> Token:
    n = (step + 1) // BLOCK
    sel = load(dump, step, f"indexer_sel-{layer}").ravel()[: n * BLOCK : BLOCK]
    scores = load(dump, step, f"indexer_score-{layer}").ravel()[:n]
    return Token(scores, np.flatnonzero(sel == 0))


def prompt_tokens(dump: Path, step: int, layer: int) -> list[Token]:
    scores = load(dump, step, f"prompt_indexer_score-{layer}")
    blocks = load(dump, step, f"prompt_indexer_blocks-{layer}").astype(np.int64)
    first = step + 1 - len(scores)
    return [
        Token(s[: (first + t + 1) // BLOCK], k)
        for t, (s, k) in enumerate(zip(scores, blocks, strict=True))
    ]


def own_choice(t: Token) -> bool:
    best = np.argsort(-t.scores, kind="stable")[:TOP]
    return np.array_equal(np.sort(best), t.blocks)


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a.astype(np.float64) - b) / np.linalg.norm(b.astype(np.float64)))


def compare(what: str, rows: Rows, judged: bool, show: int) -> list[str]:
    """Prints the comparison of one layer. Returns what failed."""
    fails = []
    for side, tokens in (("a", rows.a), ("b", rows.b)):
        wrong = [p for p, t in zip(rows.pos, tokens, strict=True) if not own_choice(t)]
        if wrong:
            fails.append(
                f"{what}: {side} does not read the best blocks of its own scores at "
                f"{len(wrong)} tokens, first at position {wrong[0]}"
            )
    scores = rel(
        np.concatenate([t.scores for t in rows.a]), np.concatenate([t.scores for t in rows.b])
    )
    if judged and scores > MAX_REL:
        fails.append(f"{what}: scores rel {scores:.2e}")

    same = np.array(
        [np.array_equal(x.blocks, y.blocks) for x, y in zip(rows.a, rows.b, strict=True)]
    )
    lines, gaps, swapped = [], [], 0
    for i in np.flatnonzero(~same):
        x, y = rows.a[i], rows.b[i]
        only_a, only_b = np.setdiff1d(x.blocks, y.blocks), np.setdiff1d(y.blocks, x.blocks)
        moved = np.concatenate([only_a, only_b])
        cut = np.sort(y.scores)[::-1][TOP - 1 : TOP + 1]
        gaps.append(float(cut[0] - cut[1]))
        swapped += len(only_a)
        off = np.abs(x.scores[moved] - y.scores[moved]).max()
        lines.append(
            f"    position {rows.pos[i]}: only a {only_a.tolist()}, only b {only_b.tolist()}, "
            f"b's scores around the cut {cut[0]:.6f} and {cut[1]:.6f}, gap {gaps[-1]:.1e}, "
            f"these blocks' scores differ by up to {off:.1e}"
        )
    text = f"{what}: {len(same)} tokens, scores rel {scores:.1e}, same blocks in {same.sum()}"
    if gaps:
        text += (
            f". Near ties in {len(gaps)}, {swapped / len(gaps):.1f} of {TOP} blocks each, "
            f"gap median {np.median(gaps):.1e}, largest {max(gaps):.1e}"
        )
    if rows.attention is not None:
        x, y = rows.attention
        r = rel(x[same], y[same]) if same.any() else 0.0
        text += f". Attention of the tokens with the same blocks rel {r:.1e}"
        if gaps:
            text += f", of the others {rel(x[~same], y[~same]):.1e}"
        if judged and r > MAX_REL:
            fails.append(f"{what}: attention rel {r:.2e}")
    print(text)
    print("\n".join(lines[:show] + ([f"    and {len(lines) - show} more"] * (len(lines) > show))))
    return fails


def compare_tokens(a: Path, b: Path, again: Path) -> list[str]:
    """Prints the steps that are not judged. Returns what failed."""
    steps = sorted(int(f.parent.name[4:]) for f in b.glob("step[0-9]*/logits.npy"))
    if not steps:
        return ["no steps with logits to judge"]
    fails, not_judged, all_gaps, all_moves = [], 0, [], []
    for step in steps:
        ours, theirs, repeat = (load(d, step, "logits").ravel() for d in (a, b, again))
        second, best = (int(i) for i in np.argsort(theirs)[-2:])
        gap = float(theirs[best] - theirs[second])
        moves = abs(float(repeat[best] - repeat[second]) - gap)
        all_gaps.append(gap)
        all_moves.append(moves)
        x, z = int(ours.argmax()), int(repeat.argmax())
        text = (
            f"position {step}: llama.cpp picks {best}, {gap:.3f} above {second}, moves {moves:.3f}"
        )
        picks = f"the engine picks {x}"
        if x != best:
            picks += f", {ours[x] - ours[best]:.3f} above {best}"
        if gap <= moves or z != best:
            not_judged += 1
            print(f"    not judged, {text}, picks {z} without fusion. {picks}")
        elif x != best:
            fails.append(f"{text}, picks {z} without fusion too. {picks}")
    n = len(steps) - not_judged
    print(f"tokens: {n - len(fails)} of {n} judged steps the same, {not_judged} not judged")
    # For information, the same rule with one number for the whole text.
    largest = max(all_moves)
    print(
        f"    the largest move of all steps is {largest:.3f}, "
        f"{sum(g <= largest for g in all_gaps)} gaps are not above it"
    )
    if not_judged > MAX_NOT_JUDGED * len(steps):
        fails.append(f"{not_judged} of {len(steps)} steps are not judged, more than a quarter")
    return fails


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--judge", type=int, action="append", default=[], help="a layer, see above")
    ap.add_argument("--again", type=Path, help="the reference without fusion, see above")
    ap.add_argument("--show", type=int, default=3, help="near ties to list per layer")
    args = ap.parse_args()

    steps: dict[int, list[int]] = {}  # per layer
    prompts: dict[int, int] = {}
    for f in sorted(args.a.glob("step[0-9]*/*indexer_score-*.npy")):
        m = re.fullmatch(r"(prompt_)?indexer_score-(\d+)", f.stem)
        step = int(f.parent.name[4:])
        if not m or step < KEEP_ALL or not (args.b / f.parent.name / f.name).is_file():
            continue
        if m[1]:
            prompts[int(m[2])] = step
        else:
            steps.setdefault(int(m[2]), []).append(step)
    fails = []
    for layer, step in sorted(prompts.items()):
        a, b = (prompt_tokens(d, step, layer) for d in (args.a, args.b))
        n = len(a)
        attention = [load(d, step, f"prompt_attn_pregate-{layer}")[-n:] for d in (args.a, args.b)]
        pos = list(range(step + 1 - n, step + 1))
        rows = Rows(pos, a, b, (attention[0], attention[1]))
        fails += compare(f"layer {layer}, prompt", rows, layer in args.judge, args.show)
    for layer, at in sorted(steps.items()):
        at.sort()
        a, b = ([step_token(d, s, layer) for s in at] for d in (args.a, args.b))
        fails += compare(f"layer {layer}, steps", Rows(at, a, b), layer in args.judge, args.show)
    missing = set(args.judge) - prompts.keys() - steps.keys()
    if missing or not (prompts or steps):
        fails.append(f"no blocks past {KEEP_ALL} tokens to compare in layers {sorted(missing)}")
    if args.again:
        fails += compare_tokens(args.a, args.b, args.again)
    if fails:
        sys.exit("blocks FAILED\n" + "\n".join(fails))
    print("blocks PASS")


if __name__ == "__main__":
    main()
