// generate: continues a text and prints it as it is generated.
//
//   build/release/bin/generate model.gguf "The capital of France is" [-n 100]
//   build/release/bin/generate model.gguf - < prompt.txt
//
// The text goes to the model as it is, without a chat format. Special tokens in it count as such.
// The answer goes to stdout, everything else to stderr.

#include "generate.h"
#include "config.h"
#include "engine.h"
#include "gguf.h"
#include "tokenizer.h"
#include "unicode.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace qwen4;

struct Options {
    std::string model;
    std::string prompt;
    std::size_t max_new = kMaxTokens;
};

// nullopt if the arguments are wrong.
std::optional<Options> parse_options(std::span<char *const> args) {
    Options o;
    std::vector<std::string> texts;
    for (std::size_t i = 1; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a != "-n") {
            texts.emplace_back(a);
            continue;
        }
        const std::string_view n = i + 1 < args.size() ? args[++i] : "";
        const auto [end, err] = std::from_chars(n.data(), n.data() + n.size(), o.max_new);
        if (err != std::errc{} || end != n.data() + n.size() || o.max_new == 0) {
            return std::nullopt;
        }
    }
    if (texts.size() != 2) {
        return std::nullopt;
    }
    o.model = texts[0];
    o.prompt = texts[1];
    if (o.prompt == "-") {
        o.prompt = std::string(std::istreambuf_iterator<char>(std::cin), {});
    }
    return o;
}

void print(std::string_view text) {
    std::fwrite(text.data(), 1, text.size(), stdout);
    std::fflush(stdout);
}

int run(std::span<char *const> args) {
    const std::optional<Options> opts = parse_options(args);
    if (!opts) {
        std::fprintf(stderr, "usage: generate model.gguf \"text\" [-n tokens], or - for stdin\n");
        return 2;
    }
    const gguf::Model f = gguf::Model::open(opts->model);
    const Tokenizer tokenizer(f.meta());
    const std::vector<std::uint32_t> prompt = tokenizer.encode(opts->prompt, Specials::Parse);
    if (prompt.empty() || prompt.size() >= kMaxTokens) {
        std::fprintf(stderr, "the text is %zu tokens long, it can have 1 to %zu\n", prompt.size(),
                     kMaxTokens - 1);
        return 1;
    }
    Engine engine(f, read_config(f.meta()), {});

    Utf8Stream stream;
    const Generated answer =
        generate(engine, tokenizer, prompt,
                 {.max_tokens = prompt.size() + std::min(opts->max_new, kMaxTokens - prompt.size()),
                  .on_token = [&](std::uint32_t id) { print(stream.push(tokenizer.piece(id))); }});
    print(stream.finish() + "\n");
    const std::size_t n = answer.tokens.size();
    std::fprintf(stderr, "prompt: %zu tokens, %.1f tok/s. answer: %zu tokens", prompt.size(),
                 static_cast<double>(prompt.size()) * 1e3 / answer.prompt_ms, n);
    if (n > 1) {
        std::fprintf(stderr, ", %.1f tok/s", static_cast<double>(n - 1) * 1e3 / answer.decode_ms);
    }
    std::fprintf(stderr, ". %s\n", answer.stop == Stop::End ? "The model ended it" : "Cut off");
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    try {
        return run({argv, static_cast<std::size_t>(argc)});
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
