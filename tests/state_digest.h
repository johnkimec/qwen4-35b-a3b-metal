// A number for everything an engine keeps from token to token, to compare two engines.
#pragma once

#include "engine.h"
#include "layers.h"

#include <Metal/Metal.hpp>

#include <cstddef>
#include <cstdint>
#include <variant>
#include <vector>

namespace qwen4 {

// FNV-1a over every byte of the states and caches, 8 bytes at a time.
// note(johnkimec): a list of its own, not the one the engine uses, so that a buffer missing there
// shows up here.
inline std::uint64_t state_digest(const Engine &engine) {
    std::vector<MTL::Buffer *> kept{engine.ple().hist};
    for (const Layer &layer : engine.layers()) {
        if (const auto *deltanet = std::get_if<DeltaNetLayer>(&layer)) {
            kept.push_back(deltanet->db.conv_state);
            kept.push_back(deltanet->db.gdn_state);
        } else {
            const QsaBuffers &b = std::get<QsaLayer>(layer).qb;
            kept.insert(kept.end(), {b.k_cache, b.v_cache, b.idx_cache});
        }
    }
    std::uint64_t h = 0xcbf29ce484222325;
    for (MTL::Buffer *b : kept) {
        const auto *words = static_cast<const std::uint64_t *>(b->contents());
        for (std::size_t i = 0; i < b->length() / sizeof(std::uint64_t); ++i) {
            h = (h ^ words[i]) * 0x100000001b3;
        }
    }
    return h;
}

} // namespace qwen4
