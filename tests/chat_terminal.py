"""Use the chat program as a person does, in a terminal.

uv run python tests/chat_terminal.py model.gguf build/release/bin/chat build/dump_llama/dump_chat

Meant for the tiny model, whose answers are random words that go on until they are stopped. Checks
that Ctrl-C ends an answer but not the program, that the commands work, that a long line of Korean
and a paste of many lines arrive whole, that a conversation at the limit ends in a message, that all output is UTF-8, and
that the temperature and the seed do what they say.
llama.cpp's program counts the tokens that a message should have.
"""

import argparse
import os
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LIMIT = 2047  # tokens, small so that an answer reaches it soon
CTRL_C, CTRL_D = b"\x03", b"\x04"
PASTE_START, PASTE_END = b"\x1b[200~", b"\x1b[201~"  # bracketed paste


class Terminal:
    def __init__(self, *command: str) -> None:
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.execv(command[0], command)
        os.set_blocking(self.fd, False)
        self.seen = b""

    def read_until(self, pattern: str, seconds: float = 30) -> str:
        """The output up to and with pattern."""
        end = time.monotonic() + seconds
        while True:
            # Only a whole character at the end can match, so the rest may be cut.
            text = self.seen.decode(errors="ignore")
            if found := re.search(pattern, text):
                self.seen = text[found.end() :].encode()
                return text[: found.end()]
            if not select.select([self.fd], [], [], max(0, end - time.monotonic()))[0]:
                sys.exit(f"chat-terminal-check FAILED: no {pattern!r} after {text[-500:]!r}")
            try:
                self.seen += os.read(self.fd, 65536)
            except OSError:
                sys.exit(f"chat-terminal-check FAILED: it ended before {pattern!r}")

    def say(self, line: str) -> None:
        self.read_until("> ")
        self.send(line)

    def send(self, what: str | bytes) -> None:
        data = what if isinstance(what, bytes) else what.encode() + b"\n"
        # note(johnkimec): reading all the time, as a real terminal does. it holds about 1 KB each
        # way, and the program waits when nobody reads its echo.
        while data:
            can_read, can_write, _ = select.select([self.fd], [self.fd], [], 30)
            if can_read:
                self.seen += os.read(self.fd, 65536)
            elif can_write:
                try:
                    data = data[os.write(self.fd, data[:64]) :]
                except BlockingIOError:  # less than 64 bytes of room
                    time.sleep(0.001)
            else:
                sys.exit("chat-terminal-check FAILED: it does not read its input")

    def read_for(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            if select.select([self.fd], [], [], left)[0]:
                self.seen += os.read(self.fd, 65536)

    def exit_code(self) -> int:
        os.set_blocking(self.fd, True)
        while True:
            try:
                if not os.read(self.fd, 65536):
                    break
            except OSError:
                break
        return os.waitstatus_to_exitcode(os.waitpid(self.pid, 0)[1])


def check(ok: bool, what: str) -> None:
    if not ok:
        sys.exit(f"chat-terminal-check FAILED: {what}")
    print(f"ok  {what}")


def not_sent(t: Terminal) -> int:
    """The tokens of the conversation with the message that was too long for it."""
    found = re.search(r"has (\d+) tokens", t.read_until(r"\[Not sent.*?\]"))
    return int(found[1]) if found else 0


def llama_count(program: str, model: str, message: str) -> int:
    """The tokens of a conversation with this one message, by llama.cpp."""
    with tempfile.TemporaryDirectory() as tmp:
        cases, out = Path(tmp) / "cases.bin", Path(tmp) / "out.txt"
        texts = b"".join(struct.pack("<I", len(t)) + t for t in (b"user", message.encode(), b""))
        cases.write_bytes(struct.pack("<II", 1, 1) + texts)
        subprocess.run([program, model, cases, out], check=True, capture_output=True)
        return len(out.read_text().splitlines()[1].split()) - 1


def piped(chat: str, model: str, message: str, *options: str) -> str:
    """What the program prints for one message from a pipe, after its first line."""
    # note(johnkimec): the tiny model never ends an answer by itself.
    command = [chat, model, "--length", str(LIMIT), *options]
    done = subprocess.run(command, input=message.encode(), capture_output=True, check=True)
    # Throws if a character was cut. The last line has the speed.
    return "\n".join(done.stdout.decode().splitlines()[1:-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("chat", help="build/release/bin/chat")
    ap.add_argument("llama", help="build/dump_llama/dump_chat")
    args = ap.parse_args()

    t = Terminal(args.chat, args.model, "--temp", "0", "--length", str(LIMIT))
    t.say("Hello")
    t.read_for(1)  # random words
    t.send(CTRL_C)
    end = t.read_until(rf"\[(\d+) of {LIMIT} tokens used.*\]")
    check("Stopped" in end, "Ctrl-C stops an answer")
    first = int(re.findall(r"\[(\d+) of", end)[-1])

    t.say("/think")
    t.read_until(r"\[Thinking is off\]")
    t.say("/think ")
    t.read_until(r"\[Thinking is on\]")
    t.say("/wrong")
    t.read_until("/quit   leave")
    check(True, "/think switches, an unknown command prints the help")

    t.read_until("> ")
    t.send(b"half a line" + CTRL_C)
    t.say("More")
    t.read_for(0.5)
    t.send(CTRL_C)
    end = t.read_until(rf"\[(\d+) of {LIMIT} tokens used.*\]")
    check("half a line" not in end.split("\r\n", 1)[1], "Ctrl-C at the prompt empties the line")
    check(int(re.findall(r"\[(\d+) of", end)[-1]) > first, "the conversation goes on")

    t.say("/new")
    t.read_until(r"\[New conversation\]")
    # note(johnkimec): 7200 characters, 17 KB. a plain terminal line would stop at 1024 bytes.
    korean = "안녕 세계 " * 1200
    t.say(korean)
    want = llama_count(args.llama, args.model, korean)
    check(not_sent(t) == want, f"a line of 7200 characters, {want} tokens")

    # 400 lines in one paste, with a word typed before and after it.
    lines = [f"{i}. 한국어 줄\tx = a[{i}]; 🎉" for i in range(400)]
    want = llama_count(args.llama, args.model, "Look: " + "\n".join(lines) + "\n\n!")
    t.read_until("> ")
    t.send(b"Look: " + PASTE_START[:3])
    t.send(PASTE_START[3:] + "\r".join(lines).encode() + b"\r\r" + PASTE_END)
    # Deleting back to a line break must not send it, nor must an arrow key.
    t.send(b"x\x7f\x1b[D\x1b[C!\n")
    check(not_sent(t) == want, f"a paste of 402 lines is one message, {want} tokens")
    t.read_until("> ")
    t.send(b"\x1b[A\n")  # arrow up
    check(not_sent(t) == want, "the same out of the history")
    t.read_until("> ")
    t.send(PASTE_START + b"a\rb\r" + CTRL_C)
    t.say("Hello")
    t.read_for(0.5)
    t.send(PASTE_START + b"c\nd\n" + PASTE_END)  # while it answers
    t.send(CTRL_C)
    end = t.read_until(rf"\[(\d+) of {LIMIT} tokens used.*\]")
    check("Stopped" in end, "Ctrl-C drops half a paste")

    t.say("/new")
    t.read_until(r"\[New conversation\]")
    t.say("one two \\")
    t.send("three")
    end = t.read_until(rf"\[(\d+) of {LIMIT} tokens used.*\]", 60)
    check(f"[{LIMIT} of" in end and "The conversation is full" in end, "an answer to the limit")
    t.say("Still there?")
    t.read_until(r"\[Not sent.*?\]")
    check(True, "a message after that is not sent")

    t.say("/new")
    t.read_until(r"\[New conversation\]")
    t.say("Hello")
    t.read_for(0.5)
    t.send(CTRL_C)
    end = t.read_until(rf"\[(\d+) of {LIMIT} tokens used.*\]")
    check("Stopped" in end, "after /new there is room again")
    t.say("/quit")
    check(t.exit_code() == 0, "/quit ends the program")

    t = Terminal(args.chat, args.model, "--temp", "0")
    t.read_until("temperature 0")
    t.read_until("> ")
    t.send(CTRL_D)
    check(t.exit_code() == 0, "Ctrl-D too")

    # So long that about 90 tokens are left for the answer.
    message = "안녕 " * 1940
    greedy = piped(args.chat, args.model, message, "--temp", "0")
    check("\033" not in greedy and len(greedy) > 100, "piped output is plain UTF-8")
    nearly = piped(args.chat, args.model, message, "--temp", "1e-6", "--seed", "1")
    check(greedy == nearly, "temperature 0.000001 gives the tokens of temperature 0")
    drawn = [piped(args.chat, args.model, message, "--seed", seed) for seed in ("1", "1", "2")]
    check(drawn[0] == drawn[1], "the same seed gives the same answer")
    check(greedy != drawn[0] != drawn[2], "another seed another one")

    # note(johnkimec): more messages wait in the pipe, so a program that only stopped the answer
    # would go on with the next one.
    with subprocess.Popen(
        [args.chat, args.model, "--temp", "0"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as p:
        assert p.stdin is not None and p.stdout is not None
        p.stdin.write(b"Hello\n" * 3)
        p.stdin.flush()
        p.stdout.read(500)
        p.send_signal(signal.SIGINT)
        try:
            code = p.wait(5)
        except subprocess.TimeoutExpired:
            p.kill()
            code = None
        check(code == -signal.SIGINT, "with piped input Ctrl-C ends the program")
    print("chat-terminal-check PASS")


if __name__ == "__main__":
    main()
