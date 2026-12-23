"""Compare the engine's tokenizer with llama.cpp's, id for id.

uv run python tests/tokenizer.py model.gguf build/release/bin/tokenizer build/dump_llama/dump_tokens

Every case is encoded twice, with special tokens as plain text and as tokens, and decoded again.
The cases are the prompts in reference/prompts, a hard set written out below, the text of every
token of the vocab, every Unicode character on its own between letters and spaces, and random mixes
of the hard set's pieces. Both programs also write the bytes of every token and which tokens end an
answer. The engine's program also streams every case byte by byte and fails if half a character
comes out.
"""

import argparse
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>"]

HARD: dict[str, list[str | bytes]] = {
    "korean": [
        "안녕하세요, 세계!",
        "오늘 서울의 날씨는 맑고 기온은 23도입니다.",
        "각각 다른 자모: ㄱㄴㄷ ㅏㅑㅓ 가각간",
        "한글과 English가 섞인 문장입니다.",
        # The same syllable as one character and as three.
        "한 \u1112\u1161\u11ab",
    ],
    "chinese": [
        "今天天气很好，我们去公园吧。",
        "繁體中文與简体中文混排：電腦、电脑",
        "价格是￥１２３４．５６（全角）",
        "𠮷野家で𩸽を食べる",
    ],
    "emoji": [
        "😀😃😄 ok",
        "👨‍👩‍👧‍👦 family",
        "👍🏽 👍🏿 🇰🇷🇺🇸",
        "1️⃣ 2️⃣ ❤️ ☎️",
        "a🙂b 🙂🙂  🙂",
    ],
    "code": [
        "for (int i = 0; i < 10; ++i) {\n\tsum += a[i];\n}\n",
        "def f(x):\n    return x**2  # square\n\n\nif __name__ == '__main__':\n    print(f(3))\n",
        '{"key": [1, 2.5, -3e10, null, true], "s": "a\\nb"}',
        "SELECT * FROM t WHERE a != 'it''s' AND b >= 0x1F;",
        "\t\tif x:\r\n\t\t\treturn\r\n",
        "https://example.com/a?b=c&d=%20#frag",
        "a->b::c<d>&&e||f??g//h/*i*/",
    ],
    "spaces": [
        " ",
        "  ",
        " a",
        "a ",
        "  a  b   c    d     e ",
        " " * 300,
        "x" + " " * 1000 + "y",
        "\t \t  \t",
        "a\u00a0b\u3000c\u2003d\u2028e\u0085f",
        "a\u200bb",
    ],
    "newlines": [
        "\n",
        "\n\n",
        "\r\n\r\n",
        "a\n\n\nb",
        "a \n b",
        "a  \n  \n   b",
        "!\n\n?",
        "a\n \n",
        "\n" * 200 + "x",
        "\r\r\n\n\r",
    ],
    "digits": [
        "1234567890",
        "3.14159265358979",
        "1,000,000.00",
        "٣٤٥ ४५६ ௧௨௩",
        "x² + y³ = ½ Ⅷ ①",
        "2024-12-22T10:30:00Z",
        "a1b22c333",
    ],
    "words": [
        "I'm you're he'll we've it's I'd don't",
        "I'M YOU'RE HE'LL WE'VE IT'S I'D DON'T",
        "'sofa 'tis ''s '",
        "rock'n'roll l'été d'accord",
        "naïve café Ünïcödé e\u0301",
        "\u0301\u0301a",
        "ſ'ſ 'ſ K'K",
        "supercalifragilisticexpialidocious" * 4,
        "a" * 2000,
        "ab" * 500,
        "नमस्ते दुनिया สวัสดีชาวโลก مرحبا بالعالم שלום עולם",
        "\x00\x01\x02 \x7f \u0080",
    ],
    "special tokens": [
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>",
        "a<|im_end|>b",
        "a <|im_end|> b",
        "<|im_end|><|im_end|>",
        "<|im_end|",
        "<|im_en<|im_end|>d|>",
        "<<|im_start|>>",
        "<|IM_END|>",
        "text <think>\nmore\n</think>\n\nend",
        "<|endoftext|>",
        "[PAD248077] [PAD248319]",
        "<tool_call>{}</tool_call><tool_response></tool_response>",
        "<|fim_prefix|>a<|fim_suffix|>b<|fim_middle|>",
        "<tts_text_bos><tts_text_bos_single>",
    ],
    "invalid utf-8": [
        b"a\xffb",
        b"\x80",
        b"\xed\x95",
        b"abc\xed\x95\x9c\xed\x95",
        b"\xf0\x9f\x98",
        b"\xf0\x9f\x98x",
        b"\xc0\x80",
        b"\xe0\x80\x80",
        b"\xed\xa0\x80",
        b"\xf4\x90\x80\x80",
        b"\xf8\x88\x80\x80\x80",
        b"\xff\xfe\n\n\xfd <|im_end|>\xe2\x82",
        bytes(range(256)),
        bytes(range(255, -1, -1)),
    ],
}


def all_characters() -> list[bytes]:
    """Every code point but the surrogates, 512 to a case, after a letter and after a space."""
    out = []
    for first in range(0, 0x110000, 512):
        chars = [chr(c) for c in range(first, first + 512) if not 0xD800 <= c < 0xE000]
        out.append("".join(f"a{c}b {c}{c}1" for c in chars).encode())
    return [c for c in out if c]


def run(programs: list[str], model: str, cases: Path, outs: list[Path]) -> list[list[str]]:
    """The lines each program writes for the same cases. They run at the same time."""
    runs = [
        subprocess.Popen([program, model, cases, out], stderr=subprocess.PIPE)
        for program, out in zip(programs, outs, strict=True)
    ]
    for r in runs:
        # note(johnkimec): dump_tokens has llama.cpp's own log on stderr.
        _, log = r.communicate()
        if r.returncode != 0:
            sys.exit(f"{r.args} failed:\n{log.decode(errors='replace')[-2000:]}")
    return [out.read_text().splitlines() for out in outs]


def random_mixes(n: int) -> list[bytes]:
    rng = random.Random(1)
    pieces = [p.encode() if isinstance(p, str) else p for group in HARD.values() for p in group]
    pieces += [s.encode() for s in SPECIALS]
    out = []
    for _ in range(n):
        case = b""
        for _ in range(rng.randint(1, 8)):
            p = rng.choice(pieces)
            # Cut anywhere, so also inside a character or a special token.
            i, j = sorted((rng.randint(0, len(p)), rng.randint(0, len(p))))
            case += p[i : min(j, i + 40)]
        out.append(case)
    return out


def check(ours: list[str], theirs: list[str], groups: list[tuple[str, bytes]]) -> bool:
    """Prints one line per group. True if every line of the two outputs is the same."""
    n_vocab = sum(1 for line in theirs if line.startswith("token "))
    if len(ours) != len(theirs):
        print(f"FAIL: {len(ours)} lines from the engine, {len(theirs)} from llama.cpp")
        return False
    bad_tokens = [t for o, t in zip(ours[:n_vocab], theirs[:n_vocab], strict=True) if o != t]
    ends = [line.split()[1] for line in theirs[:n_vocab] if " end " in line]
    print(f"vocab: {n_vocab} tokens, {len(bad_tokens)} differ, end tokens {', '.join(ends)}")

    rows: dict[str, list[int]] = {}
    first_bad = None
    for i, (group, case) in enumerate(groups):
        row = rows.setdefault(group, [0, 0, 0, 0, 0])
        row[0] += 1
        for k in (0, 2):  # plain, then parse
            at = n_vocab + 4 * i + k
            row[1] += len(theirs[at].split()) - 1
            row[2] += ours[at] != theirs[at]
            back = f"decoded {case.hex()}"
            row[3] += theirs[at + 1] == back
            row[4] += ours[at + 1] == back
            if ours[at : at + 2] != theirs[at : at + 2] and first_bad is None:
                first_bad = (group, case, ours[at][:300], theirs[at][:300])
    print(f"{'group':<16} {'cases':>6} {'ids':>8} {'differ':>7}   given back (llama.cpp, engine)")
    for group, (n, ids, differ, back, ours_back) in rows.items():
        print(f"{group:<16} {n:>6} {ids:>8} {differ:>7}   {back} and {ours_back} of {2 * n}")
    if first_bad:
        print("first difference: {} {!r}\n  engine    {}\n  llama.cpp {}".format(*first_bad))
    return not bad_tokens and ours == theirs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("engine", help="build/release/bin/tokenizer")
    ap.add_argument("llama", help="build/dump_llama/dump_tokens")
    args = ap.parse_args()

    groups: list[tuple[str, bytes]] = [("empty", b"")]
    for p in sorted(Path("reference/prompts").glob("*.txt")):
        groups.append(("prompts", p.read_bytes()))
    for name, cases in HARD.items():
        groups += [(name, c.encode() if isinstance(c, str) else c) for c in cases]
    groups += [("all characters", c) for c in all_characters()]
    groups += [("random mixes", c) for c in random_mixes(20000)]

    with tempfile.TemporaryDirectory() as tmp:
        cases = Path(tmp) / "cases.bin"
        outs = [Path(tmp) / "engine.txt", Path(tmp) / "llama.txt"]
        # note(johnkimec): 201 tokens are words that the merges alone would leave in pieces. only
        # their own text shows that a word in the vocab is not split.
        cases.write_bytes(b"")
        (vocab,) = run([args.llama], args.model, cases, outs[1:])
        groups += [
            ("each token", bytes.fromhex(line.split()[-1])) for line in vocab if line[-1] != " "
        ]
        cases.write_bytes(b"".join(struct.pack("<I", len(c)) + c for _, c in groups))
        ours, theirs = run([args.engine, args.llama], args.model, cases, outs)
    if not check(ours, theirs, groups):
        sys.exit("token-check FAILED")
    print("token-check PASS: every id and every decoded byte is llama.cpp's")


if __name__ == "__main__":
    main()
