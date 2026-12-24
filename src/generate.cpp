#include "generate.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>

namespace qwen4 {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Reads prompt after its first n tokens and leaves the logits after its last one. False if it was
// cancelled.
bool read_prompt(Engine &engine, std::span<const std::uint32_t> prompt, std::size_t n,
                 const GenerateOptions &opts) {
    while (prompt.size() - n >= kBatchMin) {
        const std::size_t batch = std::min<std::size_t>(kBatch, prompt.size() - n);
        n += batch;
        engine.read_batch(prompt.first(n), batch, n == prompt.size());
        if (opts.cancelled()) {
            return false; // the copy before stays, since a cancelled prompt may never come again
        }
        if (opts.save_states && batch == kBatch && prompt.size() - n < kBatch) {
            engine.save_states(prompt.first(n));
        }
    }
    while (n < prompt.size()) {
        ++n;
        engine.step(prompt.first(n), n < prompt.size());
    }
    return true;
}

} // namespace

Generated generate(Engine &engine, const Tokenizer &tokenizer,
                   std::span<const std::uint32_t> prompt, const GenerateOptions &opts) {
    const std::size_t max_tokens = std::min<std::size_t>(opts.max_tokens, engine.max_tokens());
    if (prompt.empty() || prompt.size() >= max_tokens) {
        throw std::invalid_argument("a prompt of " + std::to_string(prompt.size()) +
                                    " tokens, it can have 1 to " + std::to_string(max_tokens - 1));
    }
    Generated out;
    auto start = Clock::now();
    out.kept = engine.start(prompt);
    if (!read_prompt(engine, prompt, out.kept, opts)) {
        out.stop = Stop::Cancelled;
        out.prompt_ms = ms_since(start);
        return out;
    }
    std::vector<std::uint32_t> seen(prompt.begin(), prompt.end());
    const auto pick = [&] {
        return opts.sampler != nullptr ? opts.sampler->pick(engine.logits())
                                       : top_two(engine.logits()).id;
    };
    std::uint32_t token = pick();
    out.prompt_ms = ms_since(start);
    start = Clock::now();
    while (true) {
        if (tokenizer.ends_answer(token)) {
            out.stop = Stop::End;
            break;
        }
        seen.push_back(token);
        out.tokens.push_back(token);
        out.decode_ms = ms_since(start);
        opts.on_token(token);
        if (opts.cancelled()) {
            out.stop = Stop::Cancelled;
            break;
        }
        if (seen.size() == max_tokens) {
            out.stop = Stop::Limit;
            break;
        }
        const bool more = seen.size() + 1 < max_tokens;
        if (opts.sampler != nullptr) {
            engine.step(seen, more);
            token = pick();
            continue;
        }
        if (out.tokens.size() == 1) {
            engine.start_picks(seen);
        }
        // note(johnkimec): the step after this one is queued before its token is known. if that
        // turns out to be an end token, the queued step is of no use and stop_picks drops it.
        token = engine.next_pick(more).top.id;
    }
    engine.stop_picks();
    return out;
}

} // namespace qwen4
