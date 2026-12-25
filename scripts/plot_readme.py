"""Draw the graphs of the README and the journal with matplotlib, into docs/images/.

The speeds come from baseline/benchmark.csv. The other numbers were measured once per change
and are listed below with the commits they belong to.

    uv run --with matplotlib python scripts/plot_readme.py
"""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "images"
BENCHMARK = ROOT / "baseline" / "benchmark.csv"
COMPARED = "llama.cpp-5090ef2"  # the older llama.cpp in the file is not drawn

ENGINE, LLAMA, OLD = "tab:blue", "tab:orange", "tab:gray"

# de51bfb, the first version with llama.cpp's tokens on the real model.
FIRST_TOK_S = 35.9
FIRST_MS = 27.8
READ_GB_S = 357  # the most tools/bandwidth could read
MEMORY_LIMIT_TOK_S = READ_GB_S / 3.27  # GB of weights read per token

# ms saved per answer token, each against the version before it.
ANSWER_STEPS = [
    ("Experts", 4.9),  # 67b850c, bd2ddd7
    ("Waiting between steps", 3.3),  # 7d23c91, abb5a65, e383393, 178583e
    ("Attention", 2.7),  # 19b1634, 14e767f
    ("CPU and GPU taking turns", 2.1),  # abb5a65, 959ed93
    ("Mixing the 4 streams", 0.4),  # afd745b
]
TABLE_MS = 0.4  # ms added per answer token by keeping the PLE table out of GPU memory

# GB read and ms per answer token at 4703917 and at afd745b, each part timed on its own.
ANSWER_PARTS = [
    ("Experts", 0.566, 4.61, 3.45),
    ("DeltaNet matrices", 1.078, 3.85, 3.84),
    ("Mixing the 4 streams", 0.529, 3.43, 2.93),
    ("Attention", 0.316, 2.16, 2.05),
    ("LM head", 0.540, 1.53, 1.55),
    ("Shared expert", 0.134, 1.52, 1.51),
    ("DeltaNet memory update", 0.126, 1.01, 0.82),
    ("Router", 0.084, 0.86, 0.86),
]

# tok/s on a 512-token prompt.
PROMPT_STEPS = [
    ("One token at a time", 57),
    ("32 tokens together", 229),  # ef6e0f7
    ("256 together", 439),  # d2c8f20
    ("512 together, sharing experts", 483),  # 9048c2b, e1e4d92
    ("Six faster GPU programs", 717),  # 56f2e91 to e1f1c96
    ("Faster matrix products", 738),  # 5a1330a, 4703917
]

# GPU ms for the first 512 tokens of a prompt: e1e4d92, 4703917, llama.cpp b344b48b1.
PROMPT_PARTS = [
    ("Experts", 421.5, 283, 292.8),
    ("DeltaNet matrices", 213.7, 178, 141.1),
    ("Mixing the 4 streams", 123.2, 95, 98.4),
    ("Attention", 96.0, 60, 76.2),
    ("DeltaNet memory update", 62.2, 36, 77.4),
    ("Shared expert", 31.8, 26, 23.8),
    ("Router", 19.5, 5, 5.0),
]


def read_benchmark():
    """(program, prompt tokens) -> the rounds' (prompt, answer) tok/s, without the warm-up."""
    runs = defaultdict(list)
    with BENCHMARK.open() as f:
        for r in csv.DictReader(f):
            if r["round"] != "0":
                speeds = (float(r["prompt_tok_s"]), float(r["answer_tok_s"]))
                runs[r["program"], int(r["prompt_tokens"])].append(speeds)
    engine = {n: v for (p, n), v in runs.items() if p == "engine"}
    llama = {n: v for (p, n), v in runs.items() if p == COMPARED}
    return engine, llama


def answer_gaps():
    fig, ax = plt.subplots(figsize=(8, 5.2))
    rows = range(len(ANSWER_PARTS))
    for i, (name, color) in enumerate((("before", OLD), ("after", ENGINE))):
        at = [row + (i - 0.5) * 0.38 for row in rows]
        bars = ax.barh(at, [p[i + 2] for p in ANSWER_PARTS], height=0.38, color=color, label=name)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=8)
    limit = [p[1] / READ_GB_S * 1000 for p in ANSWER_PARTS]
    low, high = [row - 0.42 for row in rows], [row + 0.42 for row in rows]
    ax.vlines(limit, low, high, color="tab:red", linewidth=2.5, label="just reading the weights")
    ax.set_yticks(rows, [p[0] for p in ANSWER_PARTS])
    ax.invert_yaxis()
    ax.set(title="Time for each part of one token", xlabel="milliseconds")
    ax.legend(loc="lower right")
    save(fig, "decode-gaps")


def barh(ax, labels, values, colors, fmt="%.1f"):
    bars = ax.barh(labels, values, color=colors)
    ax.bar_label(bars, fmt=fmt, padding=4)
    ax.invert_yaxis()


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def result(engine, llama):
    n = min(engine)
    values = [FIRST_TOK_S, median(a for _, a in llama[n]), median(a for _, a in engine[n])]
    fig, ax = plt.subplots(figsize=(8, 2.6))
    barh(ax, ["My first version", "llama.cpp", "My engine now"], values, [OLD, LLAMA, ENGINE])
    ax.axvline(MEMORY_LIMIT_TOK_S, color="black", linestyle="--", linewidth=1)
    ax.text(MEMORY_LIMIT_TOK_S - 1, 0, "limit of the\nmemory: 109", ha="right", va="center")
    ax.set(title="Speed of writing an answer", xlabel="tokens per second")
    ax.set_xlim(0, 118)
    save(fig, "result")


def answer_steps(engine):
    now = 1000 / median(a for _, a in engine[min(engine)])
    left = FIRST_MS
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar_label(ax.barh("My first version", FIRST_MS, color=OLD), fmt="%.1f ms", padding=4)
    for label, ms in ANSWER_STEPS:
        left -= ms
        bar = ax.barh(label, ms, left=left, color="tab:green")
        ax.bar_label(bar, labels=[f"-{ms}"], padding=4)
    bar = ax.barh("Saving 12 GB of memory", TABLE_MS, left=left, color="tab:red")
    ax.bar_label(bar, labels=[f"+{TABLE_MS}"], padding=4)
    ax.bar_label(ax.barh("Now", now, color=ENGINE), fmt="%.1f ms", padding=4)
    ax.invert_yaxis()
    ax.set(title="Time to write one token", xlabel="milliseconds", xlim=(0, 32))
    save(fig, "answer-steps")


def answer_left():
    parts = [("fetching weights", 9.2, ENGINE), ("waiting", 3.6, "tab:red"), ("the rest", 1.5, OLD)]
    fig, ax = plt.subplots(figsize=(8, 1.9))
    left = 0.0
    for label, ms, color in parts:
        bar = ax.barh("Now", ms, left=left, color=color)
        ax.bar_label(bar, labels=[f"{label}\n{ms} ms"], label_type="center", color="white")
        left += ms
    ax.set(title="Where 14.3 ms went, before the memory change", xlabel="milliseconds per token", xlim=(0, 14.3), yticks=[])
    save(fig, "answer-left")


def prompt_steps(engine, llama):
    now, other = (median(p for p, _ in runs[512]) for runs in (engine, llama))
    labels = [label for label, _ in PROMPT_STEPS] + ["Now", "llama.cpp"]
    values = [v for _, v in PROMPT_STEPS] + [now, other]
    colors = ["tab:green"] * len(PROMPT_STEPS) + [ENGINE, LLAMA]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    barh(ax, labels, values, colors, "%.0f")
    ax.set(title="Speed of reading a 512-token prompt", xlim=(0, 820))
    ax.set_xlabel("tokens per second")
    save(fig, "prompt-steps")


def prompt_parts():
    fig, ax = plt.subplots(figsize=(8, 5.5))
    names = ["before", "after", "llama.cpp"]
    for i, (name, color) in enumerate(zip(names, [OLD, ENGINE, LLAMA], strict=True)):
        at = [row + (i - 1) * 0.27 for row in range(len(PROMPT_PARTS))]
        bars = ax.barh(at, [p[i + 1] for p in PROMPT_PARTS], height=0.27, color=color, label=name)
        ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=8)
    ax.set_yticks(range(len(PROMPT_PARTS)), [p[0] for p in PROMPT_PARTS])
    ax.invert_yaxis()
    ax.set(title="GPU time to read 512 prompt tokens", xlabel="milliseconds")
    ax.set_xlim(0, 460)
    ax.legend(loc="lower right")
    save(fig, "prompt-parts")


def speed(engine, llama):
    lengths = sorted(engine)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, column, title in zip(axes, (1, 0), ("Writing", "Reading"), strict=True):
        for runs, name, color in ((engine, "my engine", ENGINE), (llama, "llama.cpp", LLAMA)):
            speeds = [[r[column] for r in runs[n]] for n in lengths]
            mid = [median(s) for s in speeds]
            low = [m - min(s) for m, s in zip(mid, speeds, strict=True)]
            high = [max(s) - m for m, s in zip(mid, speeds, strict=True)]
            x = range(len(lengths))
            ax.errorbar(x, mid, [low, high], label=name, color=color, marker="o", capsize=3)
        ax.set_xticks(range(len(lengths)), [f"{n:,}" for n in lengths], rotation=45)
        ax.set(title=title, xlabel="prompt length (tokens)", ylabel="tokens per second")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower right")
    save(fig, "speed")


def main():
    plt.rcParams.update(
        {
            "figure.constrained_layout.use": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    OUT.mkdir(parents=True, exist_ok=True)
    engine, llama = read_benchmark()
    result(engine, llama)
    answer_steps(engine)
    answer_left()
    answer_gaps()
    prompt_steps(engine, llama)
    prompt_parts()
    speed(engine, llama)


if __name__ == "__main__":
    main()
