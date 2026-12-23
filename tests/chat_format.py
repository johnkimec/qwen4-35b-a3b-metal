"""Compare the engine's chat format with llama.cpp's, id for id.

uv run python tests/chat_format.py model.gguf build/release/bin/chat_format \
    build/dump_llama/dump_chat

llama.cpp renders the GGUF's own Jinja template. The conversations are one turn, several turns, with
and without a system message, with thinking in earlier answers, and with thinking on and off, plus
random ones built from hard pieces of text (white space at the ends, special tokens, Korean, emoji).

llama.cpp turns the text into ids in two ways. Both sides are compared with special tokens inside a
message as plain text (llama-server --no-chat-input-special). llama-server's default takes them as
tokens and reads format and messages as one string. The conversations without special tokens and
without white space at the start of a message must have the same ids that way too.
"""

import argparse
import random
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path

Message = tuple[str, str, str]  # role, content, thinking


@dataclass
class Case:
    group: str
    messages: list[Message]
    thinking: bool = True
    drop: bool = False  # preserve_thinking false
    # The ids are the same when special tokens in messages count as tokens.
    plain: bool = field(init=False)

    def __post_init__(self) -> None:
        self.plain = not any("<" in c + t or c != c.lstrip() for _, c, t in self.messages)

    def pack(self) -> bytes:
        out = struct.pack("<II", self.thinking + 2 * self.drop, len(self.messages))
        for message in self.messages:
            for text in message:
                b = text.encode()
                out += struct.pack("<I", len(b)) + b
        return out


def user(text: str) -> Message:
    return ("user", text, "")


def system(text: str) -> Message:
    return ("system", text, "")


def answer(text: str, thinking: str = "") -> Message:
    return ("assistant", text, thinking)


TURNS = [
    user("What is the capital of France?"),
    answer("The capital of France is Paris.", "The user asks about France.\nThat is Paris."),
    user("그럼 한국의 수도는?"),
    answer("한국의 수도는 **서울**입니다. 🇰🇷", "Now Korea, in Korean."),
    user("Write a loop in C that prints both."),
    answer("```c\nfor (int i = 0; i < 2; ++i) {\n\tputs(city[i]);\n}\n```\n"),
    user("Thanks!"),
]
PROMPT = system("You are a helpful assistant.\nAnswer in one sentence.")

# Pieces of the random messages. The white space is what Jinja's trim takes off an answer, and some
# characters that it leaves (zero width space, U+180E).
PIECES = [
    *[
        "Hello",
        "the answer is 42",
        "안녕하세요",
        "今天天气很好",
        "👨‍👩‍👧‍👦",
        "é",
        "e\u0301",
        "don't",
        "1234",
    ],
    *["x = a[i];", "**bold**", "```", "{%- if x -%}", "{{ x }}", "\\n", "%s", "A.", "?!"],
    *[" ", "  ", "\n", "\n\n", "\t", "\r\n", "\v", "\f", "\x1c", "\x1f", "\x85", "\xa0"],
    *["\u1680", "\u2003", "\u2028", "\u202f", "\u205f", "\u3000", "\u200b", "\u180e", "\ufeff"],
    *["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "<"],
]


def fixed_cases() -> list[Case]:
    out = []
    for on in (True, False):
        for before, name in (([], ""), ([PROMPT], ", system message")):
            for n in range(1, len(TURNS) + 1, 2):
                turns = "one turn" if n == 1 else "several turns"
                out.append(Case(turns + name, [*before, *TURNS[:n]], on))
        out += [
            Case("no message", [], on),
            Case("only a system message", [PROMPT], on),
            Case("empty texts", [system(""), user(""), answer(""), user("")], on),
            Case("ends with an answer", TURNS[:2], on),
            Case("thinking cut off", [user("Hi"), answer("", "Let me think"), user("Go on")], on),
            Case("system message later", [TURNS[0], TURNS[1], PROMPT, TURNS[2]], on),
            Case("system message last", [*TURNS[:4], PROMPT], on),
            Case("ends with 2 answers", [*TURNS[:4], TURNS[1]], on),
            Case("no user", [PROMPT, TURNS[1], TURNS[3]], on),
        ]
        for piece in PIECES:
            around = f"{piece}a{piece}"
            messages = [system(around), user(around), answer(around, around), user(piece)]
            out.append(Case("each piece", messages, on))
    return out


def random_cases(n: int) -> list[Case]:
    rng = random.Random(1)

    def text() -> str:
        return "".join(rng.choices(PIECES, k=rng.randrange(6)))

    out = []
    for _ in range(n):
        messages = [system(text())] if rng.random() < 0.5 else []
        for _ in range(rng.randrange(4)):
            messages += [user(text()), answer(text(), text() if rng.random() < 0.7 else "")]
        messages.append(user(text()))
        out.append(Case("random", messages, rng.random() < 0.5))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("engine", help="build/release/bin/chat_format")
    ap.add_argument("llama", help="build/dump_llama/dump_chat")
    args = ap.parse_args()

    cases = fixed_cases() + random_cases(3000)
    dropped = [replace(c, group=f"{c.group}, thinking dropped", drop=True) for c in cases]
    # Where no earlier answer has any thinking this would only repeat the same conversation.
    cases += [c for c in dropped if any(thinking for _, _, thinking in c.messages)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cases.bin"
        path.write_bytes(b"".join(c.pack() for c in cases))
        outs = []
        for program in (args.engine, args.llama):
            out = Path(tmp) / "out.txt"
            done = subprocess.run([program, args.model, path, out], capture_output=True, text=True)
            if done.returncode != 0:
                sys.exit(f"{program} failed:\n{done.stderr[-2000:]}")
            outs.append(out.read_text().splitlines())
    ours, theirs = outs
    if len(ours) != 2 * len(cases) or len(theirs) != 3 * len(cases):
        sys.exit(f"{len(cases)} cases, but {len(ours)} and {len(theirs)} lines")

    counts: dict[str, list[int]] = {}
    bad = 0
    for i, case in enumerate(cases):
        text, ids = ours[2 * i : 2 * i + 2]
        want_text, want_ids, default = theirs[3 * i : 3 * i + 3]
        same_default = ids.split()[1:] == default.split()[1:]
        count = counts.setdefault(case.group, [0, 0, 0])
        count[0] += 1
        count[1] += len(ids.split()) - 1
        count[2] += same_default
        if text != want_text or ids != want_ids or (case.plain and not same_default):
            bad += 1
            if bad <= 5:
                print(f"DIFFERS {case}")
                print("  engine   ", bytes.fromhex(text[5:]), ids[4:])
                print("  llama.cpp", bytes.fromhex(want_text[5:]), want_ids[4:], default)
    print(f"{'conversations':42} {'number':>7} {'ids':>8}  same with special tokens parsed")
    for name, (n, ids, same) in counts.items():
        print(f"{name:42} {n:7} {ids:8}  {same}")
    if bad:
        sys.exit(f"chat-format-check FAILED: {bad} conversations differ")
    print("chat-format-check PASS: every id is llama.cpp's")


if __name__ == "__main__":
    main()
