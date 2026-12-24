// generate: continues a text and prints it as it is generated.
//
//   build/release/bin/generate model.gguf "The capital of France is" [-n 100] [--length 8192]
//                              [--temp 0.7 [--seed 1]]
//   build/release/bin/generate model.gguf - < prompt.txt
//
// The text goes to the model as it is, without a chat format. Special tokens in it count as such.
// The answer goes to stdout, everything else to stderr. --length is the most tokens the text and
// the answer can have together. Every token is the most likely one, unless --temp is more than 0.
// Then top-k and top-p are the ones the GGUF recommends, and the seed is a new one if not given.

#include "generate.h"
#include "config.h"
#include "engine.h"
#include "gguf.h"
#include "sampler.h"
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
#include <system_error>
#include <vector>

namespace {

using namespace qwen4;

struct Options {
    std::string model;
    std::string prompt;
    std::uint32_t max_new = kMaxLength;
    std::uint32_t length = kDefaultLength;
    float temperature = 0;
    std::optional<std::uint32_t> seed;
};

// False if s is not all one number.
template <typename T> bool read(std::string_view s, T &to) {
    const auto [end, err] = std::from_chars(s.data(), s.data() + s.size(), to);
    return err == std::errc{} && end == s.data() + s.size();
}

// nullopt if the arguments are wrong.
std::optional<Options> parse_options(std::span<char *const> args) {
    Options o;
    std::vector<std::string> texts;
    for (std::size_t i = 1; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a != "-n" && a != "--length" && a != "--temp" && a != "--seed") {
            texts.emplace_back(a);
            continue;
        }
        const std::string_view value = i + 1 < args.size() ? args[++i] : "";
        bool ok = false;
        if (a == "-n") {
            ok = read(value, o.max_new) && o.max_new > 0;
        } else if (a == "--length") {
            ok = read(value, o.length) && o.length > 0;
        } else if (a == "--temp") {
            ok = read(value, o.temperature) && o.temperature >= 0;
        } else {
            ok = read(value, o.seed.emplace());
        }
        if (!ok) {
            return std::nullopt;
        }
    }
    if (texts.size() != 2 || (o.seed && o.temperature == 0)) {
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
        std::fprintf(stderr, "usage: generate model.gguf \"text\", or - for stdin\n"
                             "                [-n tokens] [--length tokens]\n"
                             "                [--temp 0 or more [--seed number, not at 0]]\n");
        return 2;
    }
    const gguf::Model f = gguf::Model::open(opts->model);
    const Tokenizer tokenizer(f.meta());
    const std::vector<std::uint32_t> prompt = tokenizer.encode(opts->prompt, Specials::Parse);
    if (prompt.empty() || prompt.size() >= opts->length) {
        std::fprintf(stderr, "the text is %zu tokens long, it can have 1 to %u\n", prompt.size(),
                     opts->length - 1);
        return 1;
    }
    EngineOptions engine_options;
    engine_options.max_tokens = opts->length;
    std::optional<Sampler> sampler;
    if (opts->temperature > 0) {
        Sampling sampling = recommended_sampling(f.meta());
        sampling.temperature = opts->temperature;
        sampling.seed = opts->seed.value_or(sampling.seed);
        std::fprintf(stderr, "temperature %g, top-k %u, top-p %g, seed %u\n", sampling.temperature,
                     sampling.top_k, sampling.top_p, sampling.seed);
        sampler.emplace(sampling);
        engine_options.picks = false;
    }
    Engine engine(f, read_config(f.meta()), engine_options);

    Utf8Stream stream;
    const Generated answer =
        generate(engine, tokenizer, prompt,
                 {.max_tokens = prompt.size() + opts->max_new,
                  .sampler = sampler ? &*sampler : nullptr,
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
