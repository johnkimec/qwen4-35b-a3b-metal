// The engine side of make token-check. Writes the ids and the decoded bytes of every case in the
// format of reference/dump_llama/dump_tokens.cpp, so the two files must be equal. Also checks that
// Utf8Stream never gives part of a character.
//
//   build/release/bin/tokenizer model.gguf cases.bin out.txt

#include "tokenizer.h"
#include "gguf.h"
#include "unicode.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using qwen4::Specials;
using qwen4::Tokenizer;

std::string hex(std::string_view bytes) {
    constexpr std::string_view kDigits = "0123456789abcdef";
    std::string out;
    for (const char c : bytes) {
        const std::uint32_t b = static_cast<unsigned char>(c);
        out += kDigits[b / 16];
        out += kDigits[b % 16];
    }
    return out;
}

// The cases of tests/tokenizer.py, each a u32 length and that many bytes.
std::vector<std::string> read_cases(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    const std::string all{std::istreambuf_iterator<char>(f), {}};
    std::vector<std::string> out;
    for (std::size_t at = 0; at < all.size();) {
        std::uint32_t n = 0;
        if (all.size() - at < sizeof(n)) {
            throw std::runtime_error("cut off cases file " + path);
        }
        std::memcpy(&n, &all[at], sizeof(n));
        out.push_back(all.substr(at + sizeof(n), n));
        at += sizeof(n) + n;
    }
    return out;
}

bool is_utf8(std::string_view s) {
    while (!s.empty()) {
        const qwen4::Utf8Char u = qwen4::utf8_char(s);
        if (u.bytes == 0 || (u.c >= 0xD800 && u.c < 0xE000)) {
            return false;
        }
        s.remove_prefix(u.bytes);
    }
    return true;
}

// Streams text one byte at a time. Every piece that comes out must be whole characters, and all of
// them together the text itself if that is valid UTF-8. Throws if not.
void check_stream(std::string_view text) {
    qwen4::Utf8Stream stream;
    std::string all;
    const auto take = [&all](const std::string &piece) {
        if (!is_utf8(piece)) {
            throw std::runtime_error("Utf8Stream gave part of a character");
        }
        all += piece;
    };
    for (std::size_t i = 0; i < text.size(); ++i) {
        take(stream.push(text.substr(i, 1)));
    }
    take(stream.finish());
    if (is_utf8(text) ? all != text : all.find(qwen4::kReplacementUtf8) == std::string::npos) {
        throw std::runtime_error("Utf8Stream changed a text");
    }
}

void run(std::span<char *const> args) {
    const std::string out_path = args[3];
    const auto start = std::chrono::steady_clock::now();
    const auto ms = [](auto from) {
        const std::chrono::duration<double, std::milli> t = std::chrono::steady_clock::now() - from;
        return t.count();
    };
    const auto file = qwen4::gguf::File::open(args[1]);
    const Tokenizer tokenizer(file);
    std::printf("loaded in %.0f ms\n", ms(start));

    std::ofstream out(out_path);
    for (std::uint32_t id = 0; id < tokenizer.size(); ++id) {
        out << "token " << id << (tokenizer.ends_answer(id) ? " end " : " ")
            << hex(tokenizer.piece(id)) << '\n';
    }
    std::size_t bytes = 0;
    double encode_ms = 0;
    for (const std::string &text : read_cases(args[2])) {
        check_stream(text);
        for (const Specials specials : {Specials::Plain, Specials::Parse}) {
            const auto t0 = std::chrono::steady_clock::now();
            const std::vector<std::uint32_t> ids = tokenizer.encode(text, specials);
            encode_ms += ms(t0);
            bytes += text.size();
            out << (specials == Specials::Plain ? "plain" : "parse");
            for (const std::uint32_t id : ids) {
                out << ' ' << id;
            }
            out << "\ndecoded " << hex(tokenizer.decode(ids)) << '\n';
        }
    }
    if (!out.flush()) {
        throw std::runtime_error("cannot write " + out_path);
    }
    std::printf("%.1f MB encoded at %.1f MB/s\n", static_cast<double>(bytes) / 1e6,
                static_cast<double>(bytes) / 1e3 / encode_ms);
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: tokenizer model.gguf cases.bin out.txt\n");
        return 2;
    }
    try {
        run(std::span<char *const>(argv, 4));
        return 0;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
