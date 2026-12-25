// The layers of the model: their weights in the GGUF, and the buffers they write.
#pragma once

#include "config.h"
#include "gguf.h"
#include "kernel_args.h"

#include <Metal/Metal.hpp>

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <variant>

namespace qwen4 {

// The tensor called name, checked to be type with ne[0] = in, ne[1] = out and ne[2] = mats (the
// experts of a 3D tensor, else 1). Throws if not.
const gguf::Tensor &need(const gguf::Model &f, const std::string &name, gguf::Type type,
                         std::uint64_t in, std::uint64_t out, std::uint64_t mats = 1);

// token_embd.weight, one row per token of the vocab. Throws if it is not Q8_0 [2048, vocab].
const gguf::Tensor &embedding_table(const gguf::Model &f);

// The weights every layer has (both blends and the MoE FFN), looked up as blk.N.*. They point into
// the Model.
struct LayerWeights {
    // The two blends. The attention blend's matrices are Q8_0, the FFN blend's are BF16.
    const gguf::Tensor *attn_gamma;
    const gguf::Tensor *attn_down_inject;
    const gguf::Tensor *attn_up;
    const gguf::Tensor *ffn_gamma;
    const gguf::Tensor *ffn_down_inject;
    const gguf::Tensor *ffn_up;
    // The shared expert, a SwiGLU FFN of width 512 with its own 1-row gate.
    const gguf::Tensor *shexp_gate;
    const gguf::Tensor *shexp_up;
    const gguf::Tensor *shexp_down;
    const gguf::Tensor *shexp_inp;
    // The router and the routed experts.
    const gguf::Tensor *router;
    const gguf::Tensor *exp_gate;
    const gguf::Tensor *exp_up;
    const gguf::Tensor *exp_down;
};

// The weights of a DeltaNet layer's block.
struct DeltaNetWeights {
    // qkvz holds the q, k and v rows, then the z rows. beta_alpha holds one beta row
    // per v head, then one alpha row per v head.
    const gguf::Tensor *qkvz;
    const gguf::Tensor *beta_alpha;
    const gguf::Tensor *dt;
    const gguf::Tensor *a;
    const gguf::Tensor *conv;
    const gguf::Tensor *ssm_norm;
    const gguf::Tensor *ssm_out;
};

// The weights of a QSA layer's block. Each head of attn_q's output is 256 query numbers, then 256
// gate numbers.
struct QsaWeights {
    const gguf::Tensor *q;
    const gguf::Tensor *k;
    const gguf::Tensor *v;
    const gguf::Tensor *q_norm;
    const gguf::Tensor *k_norm;
    const gguf::Tensor *out;
    const gguf::Tensor *idx_q;
    const gguf::Tensor *idx_k;
    const gguf::Tensor *idx_q_norm;
    const gguf::Tensor *idx_k_norm;
};

// A new buffer of n floats, zeroed.
using NewFloats = std::function<MTL::Buffer *(std::uint32_t)>;

// What a buffer holds.
inline const float *data(MTL::Buffer *b) { return static_cast<const float *>(b->contents()); }

// The outputs of one build_hc_mix, each dumped under llama.cpp's name. lo_inject holds lo (256),
// then the inject weights (one per stream).
struct HcMixBuffers {
    MTL::Buffer *norm;      // norm, [4, 2048]
    MTL::Buffer *hc_norm;   // hc_norm, 8192
    MTL::Buffer *lo_inject; // 256 + 4, hc_inject is the last 4
    MTL::Buffer *lo;        // silu(lo), 256
    MTL::Buffer *gate;      // hc_gate, 8192
    MTL::Buffer *mixed;     // hc_mixed, 2048, the block's input
};

HcMixBuffers mix_buffers(const NewFloats &floats);

// What every layer writes outside its block.
// note(johnkimec): a set per layer, about 0.6 MB. all layers run in one
// command buffer and are dumped after it, so a buffer shared by two layers would dump the later
// layer's values under the earlier one's name.
struct LayerBuffers {
    HcMixBuffers attn_mix;
    HcMixBuffers ffn_mix;
    MTL::Buffer *block_out; // linear_attn_out or attn_output, 2048
    MTL::Buffer *combined;  // the streams after the attention block, hc_combine
    MTL::Buffer *sh_gate;
    MTL::Buffer *sh_up;
    MTL::Buffer *sh_swiglu;
    MTL::Buffer *sh_out;
    MTL::Buffer *sh_inp; // shared_expert_gate, then its sigmoid
    MTL::Buffer *sh_gated;
    MTL::Buffer *router_logits;
    MTL::Buffer *router_probs;
    MTL::Buffer *expert_ids; // uint32 expert numbers, best first
    // The chosen probs, their sum, the clamped sum, then the chosen probs over the clamped sum.
    MTL::Buffer *expert_w;
    // One row per chosen expert, best first.
    MTL::Buffer *exp_gate;
    MTL::Buffer *exp_up;
    MTL::Buffer *exp_swiglu;
    MTL::Buffer *exp_down;
    MTL::Buffer *exp_weighted;
    MTL::Buffer *moe_out;
    MTL::Buffer *ffn_out;
    // The streams after the FFN, l_last (build_cvec renames the FFN's own hc_combine to it).
    MTL::Buffer *out;
};

// What a DeltaNet block writes, its two states included (2.2 MB).
struct DeltaNetBuffers {
    MTL::Buffer *qkvz;
    MTL::Buffer *ba; // beta, then alpha
    MTL::Buffer *beta;
    MTL::Buffer *a_softplus;
    MTL::Buffer *gdn_gate;
    // The two states kept between tokens.
    // note(johnkimec): shared storage starts zeroed, as llama.cpp's states do at the start of a
    // sequence.
    MTL::Buffer *conv_state;
    MTL::Buffer *gdn_state;
    MTL::Buffer *conv_raw;
    MTL::Buffer *conv_out;
    MTL::Buffer *qk_norm;
    MTL::Buffer *attn_out;
    MTL::Buffer *attn_norm;
    MTL::Buffer *final_out;
};

// The tensors a QSA block rounds to f16, as the kernels that round them read them. The engine's own
// buffers, or the reference's values with --ref-f16-inputs.
struct F16Inputs {
    MTL::Buffer *q;        // Qcur, rounded in qsa_attn
    MTL::Buffer *k;        // Kcur.1, rounded into the K cache
    MTL::Buffer *v;        // Vcur, rounded into the V cache
    MTL::Buffer *idx_raw;  // indexer_k_raw, rounded into the indexer cache
    MTL::Buffer *idx_pool; // indexer_pool_k_new, the same
    MTL::Buffer *idx_q;    // indexer_q, rounded in indexer_select
};

// What a QSA block writes, its two caches included.
struct QsaBuffers {
    MTL::Buffer *q_full;   // Qcur_full, 16 x (256 query + 256 gate)
    MTL::Buffer *q;        // Qcur_reshaped
    MTL::Buffer *gate;     // gate_reshaped
    MTL::Buffer *q_norm;   // norm.1
    MTL::Buffer *q_normed; // Qcur_normed
    MTL::Buffer *q_rope;   // Qcur
    MTL::Buffer *k;        // Kcur
    MTL::Buffer *k_norm;   // norm.2
    MTL::Buffer *k_normed; // Kcur_normed
    MTL::Buffer *k_rope;   // Kcur.1
    MTL::Buffer *v;        // Vcur
    // The caches, f16, one row per token. An indexer row is the raw key, then a pooled key.
    MTL::Buffer *k_cache;
    MTL::Buffer *v_cache;
    MTL::Buffer *idx_cache;
    MTL::Buffer *idx_raw;    // indexer_k_raw
    MTL::Buffer *idx_mean;   // the mean of a block's raw keys
    MTL::Buffer *idx_norm;   // norm.3
    MTL::Buffer *idx_normed; // times indexer.k_norm
    MTL::Buffer *idx_new;    // indexer_pool_k_new
    MTL::Buffer *idx_k;      // indexer_k, up to kKeepAll tokens
    MTL::Buffer *idx_q_raw;
    MTL::Buffer *idx_q_norm; // norm.4
    MTL::Buffer *idx_q_normed;
    MTL::Buffer *idx_q;      // indexer_q
    MTL::Buffer *score;      // indexer_score
    MTL::Buffer *mask;       // indexer_sel and kq_mask_qsa, up to kKeepAll tokens
    MTL::Buffer *blocks;     // uint32, the kTopBlocks blocks read after that, rising
    MTL::Buffer *attn_parts; // what qsa_attn or qsa_attn_top leaves for qsa_attn_merge
    MTL::Buffer *pregate;    // attn_pregate
    MTL::Buffer *gate_sig;   // gate_sigmoid
    MTL::Buffer *gated;      // attn_gated
    F16Inputs f16;
};

// Buffers of their own for the reference's values.
F16Inputs f16_input_buffers(const NewFloats &floats);

// One DeltaNet layer. n is its number, for the weight and dump names.
struct DeltaNetLayer {
    int n;
    LayerWeights w;
    LayerBuffers b;
    DeltaNetWeights dw;
    DeltaNetBuffers db;
};

DeltaNetLayer make_deltanet_layer(const gguf::Model &f, int n, std::uint32_t n_experts,
                                  const NewFloats &floats);

// One QSA layer.
struct QsaLayer {
    int n;
    LayerWeights w;
    LayerBuffers b;
    QsaWeights qw;
    QsaBuffers qb;
};

// With caches for n_cells tokens.
QsaLayer make_qsa_layer(const gguf::Model &f, int n, std::uint32_t n_experts, std::uint32_t n_cells,
                        const NewFloats &floats);

using Layer = std::variant<DeltaNetLayer, QsaLayer>;

// PLE, at the start of layer 1. The norm weights and the conv hold the 4 streams end to end.
struct Ple {
    // The n-gram table, 67072 rows in the tiny model and 160003584 in the real one.
    const gguf::Tensor &table;
    const gguf::Tensor &key_w;
    const gguf::Tensor &value_w;
    const gguf::Tensor &norm_key_w;
    const gguf::Tensor &norm_query_w;
    const gguf::Tensor &norm_conv_w;
    const gguf::Tensor &conv_w;
    MTL::Buffer *row_ids; // uint32 row numbers, as the GPU picked them for the next token
    MTL::Buffer *rows;    // the 16 rows of the table themselves, copied by the CPU
    MTL::Buffer *embd;
    MTL::Buffer *key;
    MTL::Buffer *value;
    MTL::Buffer *key_norm;
    MTL::Buffer *query; // the streams, normed
    MTL::Buffer *gate;
    MTL::Buffer *gated;
    MTL::Buffer *conv_in; // the gated value, normed
    // note(johnkimec): PLE's own state kept between tokens, zero at the start like a layer's two.
    MTL::Buffer *hist;
    MTL::Buffer *conv_out;
    // note(johnkimec): the streams with PLE added, layer 1's input. its own buffer, since l_last-0
    // is dumped after the whole step has run.
    MTL::Buffer *streams;
};

Ple make_ple(const gguf::Model &f, const NewFloats &floats);

// Reads the hash constants. Throws if a key is missing, has the wrong length, or gives a head rows
// past n_rows, the row count of per_layer_token_embd.
PleHash read_ple_hash(const gguf::File &f, std::uint64_t n_rows);

// Copies the rows of the PLE table numbered in rows to out, end to end, kPleRowBytes each. table is
// its first byte in the mapped file, and every number must be a row of it.
void copy_ple_rows(const std::uint8_t *table, std::span<const std::uint32_t> rows, void *out);

// The table row of each PLE head for the last token in seen, which holds every token so far
// (llm_graph_input_qwen4exp_ple::set_input). Heads 0 to 7 hash the last 2 tokens, 8 to 15 the
// last 3.
std::array<std::uint32_t, kPleHeads> ple_rows(const PleHash &h,
                                              std::span<const std::uint32_t> seen);

} // namespace qwen4
