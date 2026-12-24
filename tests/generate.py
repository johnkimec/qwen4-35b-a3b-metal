"""Check --temp and --seed of build/release/bin/generate.

uv run python tests/generate.py models/tiny/tiny-Q4_K_M.gguf build/release/bin/generate

tests/sampler.py compares the drawn tokens with llama.cpp's. This one is about the options.
"""

import argparse
import re
import subprocess
import sys

TEXT = "The capital of France is"


def check(ok: bool, what: str) -> None:
    print("ok " if ok else "FAILED", what)
    if not ok:
        sys.exit("generate-check FAILED")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("generate", help="build/release/bin/generate")
    args = ap.parse_args()

    def run(*options: str) -> subprocess.CompletedProcess[bytes]:
        command = [args.generate, args.model, TEXT, "-n", "60", *options]
        return subprocess.run(command, capture_output=True)

    def answer(*options: str) -> bytes:
        done = run(*options)
        check(done.returncode == 0 and len(done.stdout) > 60, f"an answer with {options}")
        return done.stdout

    greedy = answer()
    check(answer("--temp", "0") == greedy, "temperature 0 is the default")
    nearly = answer("--temp", "1e-6", "--seed", "1")
    check(nearly == greedy, "temperature 0.000001 gives the tokens of temperature 0")
    drawn = [answer("--temp", "1", "--seed", seed) for seed in ("1", "1", "2")]
    check(drawn[0] == drawn[1], "the same seed gives the same answer")
    check(len({greedy, drawn[0], drawn[2]}) == 3, "another seed another one")

    first = run("--temp", "1")
    seed = re.search(rb"seed (\d+)", first.stderr)
    check(seed is not None, "without --seed it says which one it took")
    assert seed is not None
    check(answer("--temp", "1", "--seed", seed[1].decode()) == first.stdout, "which gives it again")

    for wrong in (
        ["--seed", "1"],
        ["--temp", "-1"],
        ["--temp", "x"],
        ["--temp", "nan"],
        ["--temp"],
    ):
        check(run(*wrong).returncode == 2, f"{' '.join(wrong)} is refused")
    print("generate-check PASS")


if __name__ == "__main__":
    main()
