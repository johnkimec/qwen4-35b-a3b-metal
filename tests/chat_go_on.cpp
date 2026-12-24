// The part of make chat-check that is about going on from the last turn. Has conversations with one
// engine, then answers every turn once more with a new engine that reads everything. Both have to
// give the same tokens and end with the same bytes in all states and caches.
//
//   build/release/bin/chat_go_on model.gguf text.txt
//
// The messages are pieces of the text. For every turn it is also checked how many tokens were not
// read again, so that an engine that always starts over does not pass.

#include "chat.h"
#include "chat_format.h"
#include "config.h"
#include "engine.h"
#include "generate.h"
#include "gguf.h"
#include "sampler.h"
#include "state_digest.h"
#include "tokenizer.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace qwen4;

// Where a turn has to go on from.
enum class From : std::uint8_t {
    Start, // everything is read again
    Copy,  // the last multiple of kBatch in the last prompt that was read to its end
};

struct TurnOptions {
    std::size_t answer = 40; // tokens, then Ctrl-C
    std::size_t batches = 0; // Ctrl-C after so many batches of the prompt, 0 for not then
};

struct Turn {
    std::string name;
    TurnOptions options;
    std::optional<Sampling> sampling; // without it the most likely tokens
    std::vector<std::uint32_t> ids;   // the formatted conversation
    std::size_t expected = 0;         // tokens that need not be read again
    Generated generated;
    std::uint64_t digest = 0; // after the answer
};

// The batches for n tokens. The last few tokens can be single steps.
std::size_t batches_of(std::size_t n) { return (n / kBatch) + (n % kBatch >= kBatchMin ? 1 : 0); }

// Ctrl-C at the nth question. generate asks after each batch and after each token.
std::function<bool()> cancel_at(std::size_t n) {
    return [n]() mutable { return --n == 0; };
}

// Ctrl-C as the options say, if the first kept tokens are not read.
std::function<bool()> cancel_of(const TurnOptions &o, std::size_t n_tokens, std::size_t kept) {
    return cancel_at(o.batches > 0 ? o.batches : batches_of(n_tokens - kept) + o.answer);
}

// n copies of one short token, for messages of an exact length.
std::string repeated(std::size_t n) {
    std::string s = "a";
    for (std::size_t i = 1; i < n; ++i) {
        s += " a";
    }
    return s;
}

class Conversations {
  public:
    // args are those of the program.
    explicit Conversations(std::span<char *const> args)
        : f_(gguf::Model::open(args[1])), config_(read_config(f_.meta())), tokenizer_(f_.meta()),
          format_(f_.meta(), tokenizer_), text_(args[2]),
          engine_(std::make_unique<Engine>(f_, config_, EngineOptions{})) {
        if (!text_) {
            throw std::runtime_error(std::string("cannot read ") + args[2]);
        }
    }

    // A new conversation with the same engine, and the text from its start again.
    void begin(const std::string &system, Thinking thinking,
               std::optional<Sampling> sampling = std::nullopt) {
        text_.clear();
        text_.seekg(0);
        sampling_ = sampling;
        sampler_.reset();
        if (sampling) {
            sampler_.emplace(*sampling);
        }
        chat_ = std::make_unique<Chat>(*engine_, tokenizer_, format_, system, thinking,
                                       sampler_ ? &*sampler_ : nullptr);
    }
    Chat &chat() { return *chat_; }

    // The next lines of the text, at least n tokens.
    std::string piece(std::size_t n) {
        std::string s;
        std::string line;
        while (tokenizer_.encode(s, Specials::Plain).size() < n && std::getline(text_, line)) {
            s += line + '\n';
        }
        return s;
    }

    // A message that makes a conversation of exactly n tokens, as its first one.
    std::string exact(std::size_t n) {
        const std::size_t rest = chat_->prompt("a").size() - 1;
        std::string s = repeated(n - rest);
        if (chat_->prompt(s).size() != n) {
            throw std::logic_error("no message of the wanted length");
        }
        return s;
    }

    const Turn &say(std::string name, const std::string &text, From from,
                    const TurnOptions &options = {}) {
        Turn turn{.name = std::move(name),
                  .options = options,
                  .sampling = sampling_,
                  .ids = chat_->prompt(text),
                  .expected = from == From::Copy ? last_read_ / kBatch * kBatch : 0,
                  .generated = {},
                  .digest = 0};
        if (sampling_) {
            sampler_.emplace(*sampling_); // the same draws again in compare()
        }
        turn.generated = chat_
                             ->say(
                                 text, [](std::string_view, bool) {},
                                 cancel_of(options, turn.ids.size(), turn.expected))
                             .generated;
        turn.digest = state_digest(*engine_);
        if (options.batches == 0) {
            last_read_ = turn.ids.size();
        } else if (from == From::Start) {
            last_read_ = 0; // the copy is of a text that is not in the caches any more
        }
        turns_.push_back(std::move(turn));
        return turns_.back();
    }

    // The batches to read if text is said next and the copy is used.
    std::size_t batches_left(const std::string &text) const {
        return batches_of(chat_->prompt(text).size() - (last_read_ / kBatch * kBatch));
    }

    // A message that does not fit. Must change nothing.
    void say_too_long() {
        const std::uint64_t before = state_digest(*engine_);
        const std::size_t messages = chat_->messages().size();
        bool refused = false;
        try {
            chat_->say(
                repeated(engine_->max_tokens()), [](std::string_view, bool) {},
                [] { return false; });
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        check(refused && state_digest(*engine_) == before && chat_->messages().size() == messages,
              "a message that is too long is not sent and changes nothing");
    }

    void check(bool ok, std::string_view what) {
        std::printf("%s  %.*s\n", ok ? "ok" : "FAILED", static_cast<int>(what.size()), what.data());
        std::fflush(stdout);
        failed_ += ok ? 0 : 1;
    }

    // Every turn again with a new engine. Returns how many checks failed, the ones before included.
    int compare() {
        for (const Turn &turn : turns_) {
            engine_.reset(); // one at a time, the real model takes 33 GB
            engine_ = std::make_unique<Engine>(f_, config_, EngineOptions{});
            std::optional<Sampler> sampler;
            if (turn.sampling) {
                sampler.emplace(*turn.sampling);
            }
            TurnOptions options = turn.options;
            if (options.batches > 0) {
                options.batches += turn.generated.kept / kBatch;
            }
            const Generated fresh = generate(*engine_, tokenizer_, turn.ids,
                                             {.sampler = sampler ? &*sampler : nullptr,
                                              .cancelled = cancel_of(options, turn.ids.size(), 0)});
            const Generated &g = turn.generated;
            const bool tokens = fresh.tokens == g.tokens && fresh.stop == g.stop;
            const bool bytes = state_digest(*engine_) == turn.digest;
            const bool kept = g.kept == turn.expected;
            check(tokens && bytes && kept,
                  turn.name + ": " + std::to_string(turn.ids.size()) + " tokens, " +
                      std::to_string(g.kept) + " not read again" +
                      (kept ? "" : " instead of " + std::to_string(turn.expected)) + ", " +
                      std::to_string(g.tokens.size()) + " answered. A new engine gives " +
                      (tokens ? "the same tokens" : "OTHER TOKENS") + " and " +
                      (bytes ? "the same bytes" : "OTHER BYTES"));
        }
        return failed_;
    }

  private:
    gguf::Model f_;
    Config config_;
    Tokenizer tokenizer_;
    ChatFormat format_;
    std::ifstream text_;
    std::unique_ptr<Engine> engine_;
    std::unique_ptr<Chat> chat_;
    std::optional<Sampling> sampling_;
    std::optional<Sampler> sampler_;
    std::size_t last_read_ = 0; // tokens of the last prompt that was read to its end
    std::vector<Turn> turns_;
    int failed_ = 0;
};

const Thinking kThink{.on = true, .earlier = true};

// One conversation with everything that can happen between two turns.
void everything(Conversations &c) {
    using enum From;
    c.begin("", kThink);
    const Turn &first = c.say("first message", c.piece(700), Start);
    c.check(first.generated.stop == Stop::Cancelled && first.generated.tokens.size() == 40,
            "its answer is stopped with Ctrl-C");
    c.say("after an answer stopped with Ctrl-C", "Go on.", Copy);
    c.say("Ctrl-C after the first token", "Tell me more.", Copy, {.answer = 1});
    c.say_too_long();
    c.say("after a message that was too long", "And then?", Copy);
    c.say("Ctrl-C while the prompt is read", c.piece(2000), Copy, {.batches = 2});
    c.say("after that", "Shorter, please.", Copy);
    // By then the copy is of the message that is dropped.
    const std::string text = c.piece(1100);
    c.say("Ctrl-C in the last batch of the prompt", text, Copy, {.batches = c.batches_left(text)});
    c.say("after Ctrl-C in the last batch", "Never mind.", Start);
    c.chat().set_thinking(false);
    c.chat().set_thinking(true);
    c.say("/think twice", "Thanks.", Copy);
    c.chat().set_thinking(false);
    c.say("/think off", "Without thinking now.", Start);
    c.say("after /think off", "Once more.", Copy);
    c.chat().set_thinking(true);
    c.say("/think on, and Ctrl-C while the prompt is read", "And with it.", Start, {.batches = 1});
    c.chat().set_thinking(false);
    // The last copy starts like this text, but its rows of the caches are overwritten.
    c.say("/think off again", "And without.", Start);
    c.chat().set_thinking(true);
    c.say("/think on", "And with it again.", Start);
    c.say("and the next one", "Good.", Copy);
    c.chat().clear();
    c.say("/new", "Something else.", Start);
}

// First messages around the lengths where batches end and single steps begin.
void lengths(Conversations &c) {
    using enum From;
    c.begin("", kThink);
    for (const std::size_t n : {511, 512, 513, 516, 517, 1023, 1024}) {
        c.chat().clear();
        c.say("/new and " + std::to_string(n) + " tokens", c.exact(n), Start);
        c.say("the turn after it", "Go on.", Copy); // of nothing after 511 tokens
    }
    // The same prompt again. After 1024 tokens nothing would be left to read.
    c.chat().clear();
    c.say("/new and 1100 tokens", c.exact(1100), Start);
    c.chat().clear();
    c.say("/new and the same 1100 tokens", c.exact(1100), Copy);
    c.chat().clear();
    c.say("/new and 1024 tokens", c.exact(1024), Start);
    c.chat().clear();
    c.say("/new and the same 1024 tokens", c.exact(1024), Start);
}

// Answers of random words, which nearly always give other tokens when their text is read again.
void other_tokens(Conversations &c) {
    using enum From;
    c.begin("", {.on = false, .earlier = true}, Sampling{.temperature = 3, .seed = 7});
    const Turn answer = c.say("a drawn answer", c.piece(400), Start, {.answer = 600});
    const Turn &next = c.say("after an answer that gives other tokens", "Go on.", Copy);
    const std::vector<std::uint32_t> &old = answer.generated.tokens;
    const std::size_t at = answer.ids.size();
    c.check(next.ids.size() > at + old.size() / 2 &&
                !std::ranges::equal(old, std::span(next.ids).subspan(
                                             at, std::min(old.size(), next.ids.size() - at))),
            "its text does give other tokens");
    c.say("and the next one", "And on.", Copy);
}

void other_formats(Conversations &c) {
    using enum From;
    c.begin("", {.on = true, .earlier = false});
    c.say("--drop-thinking", c.piece(600), Start, {.answer = 300});
    c.say("--drop-thinking, second turn", c.piece(500), Copy, {.answer = 300});
    c.say("--drop-thinking, third turn", "Go on.", Copy);

    c.begin(c.piece(600), kThink);
    c.say("a system message of 600 tokens", "Hello", Start);
    c.chat().clear();
    c.say("/new, the copy is of the system message alone", "Hi", Copy);
}

// Past the lengths where a batch ends, where the indexer starts to pick blocks and beyond.
void long_conversation(Conversations &c) {
    using enum From;
    c.begin("", {.on = false, .earlier = true});
    const TurnOptions options{.answer = 100};
    c.say("long conversation", c.piece(300), Start, options);
    const auto past = [&](std::size_t length, std::size_t message) {
        const std::string name = "past " + std::to_string(length) + " tokens";
        const std::size_t n = c.say(name, c.piece(message), Copy, options).ids.size();
        c.check(n > length, name + ", it does pass them");
    };
    past(512, 400); // on from nothing, since the prompt before had under 512
    past(2048, 1700);
    past(4096, 2200);
    c.say("a short message after that", "Sum it up in one sentence.", Copy, options);
}

int run(std::span<char *const> args) {
    Conversations c(args);
    everything(c);
    lengths(c);
    other_tokens(c);
    other_formats(c);
    long_conversation(c);
    const int failed = c.compare();
    std::printf(failed > 0 ? "chat-go-on-check FAILED: %d\n" : "chat-go-on-check PASS\n", failed);
    return failed > 0 ? 1 : 0;
}

} // namespace

int main(int argc, char **argv) {
    const std::span<char *const> args(argv, static_cast<std::size_t>(argc));
    if (args.size() != 3) {
        std::fprintf(stderr, "usage: chat_go_on model.gguf text.txt\n");
        return 2;
    }
    try {
        return run(args);
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
