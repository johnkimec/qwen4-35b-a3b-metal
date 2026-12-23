"""Write src/unicode_table.cpp, the character classes the tokenizer splits text by.

They come from llama.cpp's own table (src/unicode-data.cpp), so both split at the same places
whatever Unicode version Python has. Only what the split of qwen4 looks at is kept.

uv run python reference/make_unicode_table.py ~/Projects/llama.cpp
"""

import argparse
import re
from pathlib import Path

# unicode_cpt_flags in llama.cpp's src/unicode.h
NUMBER, LETTER, ACCENT_MARK = 0x0002, 0x0004, 0x0010
END = 0x110000
PER_LINE = 6


def section(text: str, name: str) -> str:
    """The initializer of the table called name."""
    start = text.index(name)
    return text[start : text.index("};", start)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("llama_cpp", type=Path, help="llama.cpp checkout")
    ap.add_argument("-o", type=Path, default=Path("src/unicode_table.cpp"))
    args = ap.parse_args()
    text = (args.llama_cpp / "src/unicode-data.cpp").read_text()

    pairs = re.findall(
        r"\{0x([0-9A-F]+), 0x([0-9A-F]+)\}", section(text, "unicode_ranges_flags = ")
    )
    ranges = [(int(first, 16), int(flags, 16)) for first, flags in pairs]
    spaces = {
        int(c, 16) for c in re.findall(r"0x([0-9A-F]+)", section(text, "unicode_set_whitespace = "))
    }
    if ranges[0][0] != 0 or ranges[-1][0] != END or not spaces:
        raise SystemExit("unicode-data.cpp does not look as expected")

    def name(c: int, flags: int) -> str:
        if c in spaces:
            return "Space"
        if flags & LETTER:
            return "Letter"
        if flags & ACCENT_MARK:
            return "Mark"
        return "Number" if flags & NUMBER else "Other"

    table: list[tuple[int, str]] = []
    for (first, flags), (end, _) in zip(ranges, ranges[1:], strict=False):
        for c in range(first, end):
            if not table or table[-1][1] != name(c, flags):
                table.append((c, name(c, flags)))

    rows = [f"{{0x{c:06X}, {n[0]}}}" for c, n in table]
    lines = [
        "    " + ", ".join(rows[i : i + PER_LINE]) + "," for i in range(0, len(rows), PER_LINE)
    ]
    letters = "".join(
        f"constexpr CharClass {n[0]} = CharClass::{n};\n"
        for n in ("Letter", "Mark", "Number", "Space", "Other")
    )
    args.o.write_text(
        "// Written by reference/make_unicode_table.py from llama.cpp's src/unicode-data.cpp.\n"
        '#include "unicode.h"\n\n'
        "#include <array>\n\n"
        "namespace qwen4 {\n\nnamespace {\n\n"
        f"{letters}\n"
        "// clang-format off\n"
        f"constexpr std::array<CharRange, {len(rows)}> kTable{{{{\n"
        + "\n".join(lines)
        + "\n}};\n// clang-format on\n\n} // namespace\n\n"
        "std::span<const CharRange> char_table() { return kTable; }\n\n} // namespace qwen4\n"
    )
    print(f"{len(rows)} ranges to {args.o}")


if __name__ == "__main__":
    main()
