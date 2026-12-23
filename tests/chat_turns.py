"""Compare scripted conversations with llama.cpp, token for token.

uv run python tests/chat_turns.py model.gguf build/release/bin/chat_turns \
    build/dump_llama/dump_chat refs/chat

The engine answers each turn first. llama.cpp then gets the same messages, formats them with the
GGUF's template and answers them itself, always with its most likely token. Its answers are kept in
the last argument, a folder, and used again as long as the messages stay the same.

Where the tokens part, it is a near tie if the engine took llama.cpp's second choice and
llama.cpp's two logits are less than 0.01 apart. Those are reported on their own. Any other
difference fails, and so does a turn that a new engine answers differently.
"""

import argparse
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

NEAR_TIE = 0.01  # between two logits, which are around 20

THINK, DROP_EARLIER = 1, 2  # thinking, and earlier answers lose theirs

# flags, system message, what the user says
SCRIPTS = [
    (
        THINK,
        "",
        [
            "What is the capital of France? Answer in one word.",
            "And of South Korea?",
            "Which of the two is further north?",
        ],
    ),
    (
        0,
        "You are a helpful assistant. Keep every answer under 60 words.",
        [
            "Write a C function that returns the larger of two ints.",
            "이 함수를 한국어로 설명해 주세요. 😀",
            "Now the same in Python, with a type hint.",
        ],
    ),
    (
        THINK | DROP_EARLIER,
        "",
        [
            "Which is larger, 9.9 or 9.11? One line.",
            "By how much?",
            "Say both numbers in Korean.",
        ],
    ),
]


def pack(text: str) -> bytes:
    b = text.encode()
    return struct.pack("<I", len(b)) + b


def run(*command: str | Path) -> None:
    done = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if done.returncode != 0:
        sys.exit(f"{command[0]} failed:\n{done.stderr[-2000:]}")


def fields(path: Path, name: str) -> list[list[str]]:
    lines = [line.split() for line in path.read_text().splitlines()]
    return [line[1:] for line in lines if line[0] == name]


def compare(ours: list[str], theirs: list[str], ends: set[int]) -> tuple[str, str]:
    """What to print about one answer, and "", "near tie" or "differs"."""
    steps = []  # id, second id, gap between their logits
    for step in theirs:
        top, logit, second, second_logit = step.split(":")
        steps.append((int(top), int(second), float(logit) - float(second_logit)))
    want = ["end" if top in ends else str(top) for top, _, _ in steps]
    smallest = min(gap for _, _, gap in steps)
    if ours == want:
        return f"{len(ours)}/{len(want)} tokens, smallest gap {smallest:.4f}", ""
    at = next(
        (i for i, (a, b) in enumerate(zip(ours, want, strict=False)) if a != b),
        min(len(ours), len(want)),
    )
    if at == len(ours) or at == len(want):
        return f"one answer stops after {at} tokens, the other goes on", "differs"
    _, second, gap = steps[at]
    took_second = ours[at] == ("end" if second in ends else str(second))
    what = "near tie" if took_second and gap < NEAR_TIE else "differs"
    return f"{at}/{len(want)} tokens, then {ours[at]} for {want[at]}, gap {gap:.6f}", what


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("engine", help="build/release/bin/chat_turns")
    ap.add_argument("llama", help="build/dump_llama/dump_chat")
    ap.add_argument("refs", type=Path, help="folder for llama.cpp's answers")
    ap.add_argument("--ends", default="248044,248046,248063,248064,248065", help="end tokens")
    args = ap.parse_args()

    kept, llama = args.refs / "cases.bin", args.refs / "llama.txt"
    with tempfile.TemporaryDirectory() as tmp:
        scripts, ours, cases = (Path(tmp) / n for n in ("scripts.bin", "ours.txt", "cases.bin"))
        scripts.write_bytes(
            b"".join(
                struct.pack("<I", flags)
                + pack(system)
                + struct.pack("<I", len(turns))
                + b"".join(pack(t) for t in turns)
                for flags, system, turns in SCRIPTS
            )
        )
        run(args.engine, args.model, scripts, ours, cases)
        if not llama.exists() or kept.read_bytes() != cases.read_bytes():
            args.refs.mkdir(parents=True, exist_ok=True)
            fresh = args.refs / "new.txt"
            run(args.llama, args.model, cases, fresh, "2047")
            fresh.replace(llama)
            kept.write_bytes(cases.read_bytes())
        our_ids, answers = fields(ours, "ids"), fields(ours, "answer")
        read_ms, same_fresh = fields(ours, "read"), fields(ours, "fresh")

    their_ids, their_answers = fields(llama, "ids"), fields(llama, "answer")
    names = [
        f"conversation {c + 1} turn {t + 1}"
        for c, (_, _, turns) in enumerate(SCRIPTS)
        for t in range(len(turns))
    ]
    if not len(names) == len(our_ids) == len(their_ids) == len(their_answers):
        sys.exit("chat-check FAILED: a turn is missing")
    ends = {int(e) for e in args.ends.split(",")}
    bad, ties = [], []
    for i, name in enumerate(names):
        text, what = compare(answers[i], their_answers[i], ends)
        if our_ids[i] != their_ids[i]:
            bad.append(f"{name}, the formatted ids")
        if same_fresh[i] != ["1"]:
            bad.append(f"{name}, against a new engine")
        if what:
            (ties if what == "near tie" else bad).append(f"{name}, {text}")
        fresh = "same" if same_fresh[i] == ["1"] else "DIFFERENT"
        print(
            f"{name}: {len(our_ids[i])} ids read in {float(read_ms[i][0]):.0f} ms, {text}, "
            f"new engine {fresh}"
        )
    for tie in ties:
        print(f"near tie, not judged: {tie}")
    if bad:
        sys.exit("chat-check FAILED: " + "; ".join(bad))
    print("chat-check PASS: the answers are llama.cpp's, and each turn's are a new engine's too")


if __name__ == "__main__":
    main()
