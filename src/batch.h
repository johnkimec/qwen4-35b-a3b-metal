// Records the steps of a batch of tokens of the prompt.
#pragma once

#include "encode.h"
#include "layers.h"

#include <Metal/Metal.hpp>

#include <cstdint>
#include <span>

namespace qwen4 {

// The activations of a batch, one token after the other, with room for kBatch tokens. Every layer
// uses the same ones. The states and caches stay in the layers' own buffers.
struct BatchBuffers {
    MTL::Buffer *tokens;   // uint32 token ids
    MTL::Buffer *ple_rows; // the PLE table's 16 rows of each token, copied by the CPU
    MTL::Buffer *streams;  // a layer's input and output
    MTL::Buffer *combined; // the streams after the attention block
    MTL::Buffer *normed;   // hc_norm
    MTL::Buffer *low;      // 260 per token, lo then the inject weights
    MTL::Buffer *lo;       // silu(lo)
    MTL::Buffer *gate;     // hc_gate
    MTL::Buffer *mixed;    // hc_mixed, a block's input
    MTL::Buffer *block_out;
    // DeltaNet
    MTL::Buffer *qkvz;
    MTL::Buffer *ba;
    MTL::Buffer *beta;
    MTL::Buffer *gdn_gate;
    MTL::Buffer *qk; // after the conv, then scaled to unit length
    MTL::Buffer *v;
    MTL::Buffer *gdn_out;
    MTL::Buffer *final_out;
    // QSA
    MTL::Buffer *q_full;
    MTL::Buffer *q;
    MTL::Buffer *q_gate;
    MTL::Buffer *q_rope;
    MTL::Buffer *k;
    MTL::Buffer *k_rope;
    MTL::Buffer *kv_v;
    MTL::Buffer *idx_raw;
    MTL::Buffer *idx_pool;
    MTL::Buffer *idx_rope;
    MTL::Buffer *idx_q;      // after its norm, then turned
    MTL::Buffer *idx_q_rope; // indexer_q
    MTL::Buffer *score;      // indexer_score, score_row floats per token
    MTL::Buffer *blocks;     // uint32, kTopBlocks per token
    std::uint32_t score_row; // blocks the caches have room for
    MTL::Buffer *attn_parts;
    MTL::Buffer *pregate;
    MTL::Buffer *gate_sig;
    MTL::Buffer *gated;
    // FFN
    MTL::Buffer *sh_gate;
    MTL::Buffer *sh_up;
    MTL::Buffer *sh_swiglu;
    MTL::Buffer *sh_out;
    MTL::Buffer *sh_inp;
    MTL::Buffer *sh_gated;
    MTL::Buffer *router_logits;
    MTL::Buffer *router_probs;
    MTL::Buffer *expert_ids;
    MTL::Buffer *expert_w;
    MTL::Buffer *order; // each expert's choices, kBatch places per expert
    MTL::Buffer *count; // choices per expert
    MTL::Buffer *tiles; // the tiles of equal experts in order, see expert_tiles
    MTL::Buffer *exp_gate;
    MTL::Buffer *exp_up;
    MTL::Buffer *exp_swiglu;
    MTL::Buffer *exp_down;
    MTL::Buffer *ffn_out;
    // PLE
    MTL::Buffer *ple_embd;
    MTL::Buffer *ple_key;
    MTL::Buffer *ple_value;
    MTL::Buffer *ple_query;
    MTL::Buffer *ple_gated;
    MTL::Buffer *ple_conv_in;
    MTL::Buffer *ple_streams; // the streams with PLE added
};

// For an engine with caches for n_cells tokens.
BatchBuffers batch_buffers(const NewFloats &floats, std::uint32_t n_experts, std::uint32_t n_cells);

// Copies of what a QSA layer computes for every token of a batch, for a dump. nullptr if not kept.
struct KeptBatch {
    MTL::Buffer *pregate = nullptr; // attn_pregate
    MTL::Buffer *score = nullptr;   // these two only after kKeepAll tokens
    MTL::Buffer *blocks = nullptr;
};

// Records the whole model but the LM head for the n_tokens tokens in b.tokens and b.ple_rows, the
// first at first.pos. If output is set, the last token's streams are then at the returned row of
// b.streams. If not, the last layer only moves its caches on.
// kept has an entry per layer.
std::uint32_t encode_batch(Encoder &enc, const Pipelines &p, const Weights &weights,
                           const BatchBuffers &b, const QsaStep &first, std::uint32_t n_tokens,
                           const gguf::Tensor &embd, std::span<const Layer> layers, const Ple &ple,
                           std::span<const KeptBatch> kept, bool output);

} // namespace qwen4
