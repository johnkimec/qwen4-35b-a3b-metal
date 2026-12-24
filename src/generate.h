// Reads a prompt and generates its answer, token by token.
#pragma once

#include "config.h"
#include "engine.h"
#include "sampler.h"
#include "tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace qwen4 {

enum class Stop : std::uint8_t {
    End,       // the model wrote one of the tokenizer's end tokens
    Limit,     // no room for another token
    Cancelled, // the caller asked for it
};

struct GenerateOptions {
    // The prompt and the answer together. Never more than the engine's own limit.
    std::size_t max_tokens = kMaxLength;
    // nullptr for the most likely token each time, which the GPU picks itself.
    Sampler *sampler = nullptr;
    std::function<void(std::uint32_t)> on_token = [](std::uint32_t) {}; // each token of the answer
    // Asked after each batch of the prompt and after each token. True stops there.
    std::function<bool()> cancelled = [] { return false; };
    // Keeps a copy of the states at the last multiple of kBatch tokens of the prompt, so that the
    // next call can go on from there (Engine::save_states).
    bool save_states = false;
};

struct Generated {
    std::vector<std::uint32_t> tokens; // without the end token
    Stop stop = Stop::Limit;
    std::size_t kept = 0; // first tokens of the prompt that did not have to be read again
    double prompt_ms = 0; // until the first token
    double decode_ms = 0; // from there to the last one
};

// The prompt is the whole text, whatever the engine read before (Engine::start). It needs at least
// one token and must be shorter than max_tokens. Throws std::invalid_argument if not, and leaves
// the engine as it is. Without a sampler the engine needs its picks.
// note(johnkimec): a sampler needs the logits on the CPU, so the GPU waits for it between two
// steps. without one the next step is queued before the last one is done.
Generated generate(Engine &engine, const Tokenizer &tokenizer,
                   std::span<const std::uint32_t> prompt, const GenerateOptions &opts);

} // namespace qwen4
