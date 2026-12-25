#include "layers.h"

#include <algorithm>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>

namespace qwen4 {

const gguf::Tensor &need(const gguf::Model &f, const std::string &name, gguf::Type type,
                         std::uint64_t in, std::uint64_t out, std::uint64_t mats) {
    const gguf::Tensor *t = f.find(name);
    if (t == nullptr || t->type != type || t->ne[0] != in || t->ne[1] != out || t->ne[2] != mats) {
        throw std::runtime_error(name + " is not " + std::string(gguf::type_name(type)) + " [" +
                                 std::to_string(in) + ", " + std::to_string(out) + ", " +
                                 std::to_string(mats) + "]");
    }
    return *t;
}

const gguf::Tensor &embedding_table(const gguf::Model &f) {
    const gguf::Tensor *t = f.find("token_embd.weight");
    if (t == nullptr || t->type != gguf::Type::Q8_0 || t->ne[0] != kEmbd) {
        throw std::runtime_error("token_embd.weight is not Q8_0 [2048, vocab]");
    }
    return *t;
}

namespace {

// Layer n's tensor blk.N.<name>. Throws if it is missing or has the wrong type or shape.
const gguf::Tensor *layer_tensor(const gguf::Model &f, int n, const char *name, gguf::Type type,
                                 std::uint64_t in, std::uint64_t out, std::uint64_t mats = 1) {
    return &need(f, "blk." + std::to_string(n) + "." + name, type, in, out, mats);
}

// Looks up layer n's weights. Throws if one is missing or has the wrong type or shape.
LayerWeights layer_weights(const gguf::Model &f, int n) {
    const std::uint64_t n_experts = f.meta().get_uint("qwen4exp.expert_count").value_or(0);
    using gguf::Type;
    const auto get = [&](const char *name, Type type, std::uint64_t in, std::uint64_t out,
                         std::uint64_t mats = 1) {
        return layer_tensor(f, n, name, type, in, out, mats);
    };
    return LayerWeights{
        .attn_gamma = get("hc_attn_norm.weight", Type::F32, kHc, 1),
        .attn_down_inject = get("hc_attn_down_inject.weight", Type::Q8_0, kHc, kLowRank + kStreams),
        .attn_up = get("hc_attn_up.weight", Type::Q8_0, kLowRank, kHc),
        .ffn_gamma = get("hc_ffn_norm.weight", Type::F32, kHc, 1),
        .ffn_down_inject = get("hc_ffn_down_inject.weight", Type::BF16, kHc, kLowRank + kStreams),
        .ffn_up = get("hc_ffn_up.weight", Type::BF16, kLowRank, kHc),
        .shexp_gate = get("ffn_gate_shexp.weight", Type::Q8_0, kEmbd, kShexpFf),
        .shexp_up = get("ffn_up_shexp.weight", Type::Q8_0, kEmbd, kShexpFf),
        .shexp_down = get("ffn_down_shexp.weight", Type::Q8_0, kShexpFf, kEmbd),
        .shexp_inp = get("ffn_gate_inp_shexp.weight", Type::F32, kEmbd, 1),
        .router = get("ffn_gate_inp.weight", Type::F32, kEmbd, n_experts),
        .exp_gate = get("ffn_gate_exps.weight", Type::Q4_K, kEmbd, kExpertFf, n_experts),
        .exp_up = get("ffn_up_exps.weight", Type::Q4_K, kEmbd, kExpertFf, n_experts),
        .exp_down = get("ffn_down_exps.weight", Type::Q4_K, kExpertFf, kEmbd, n_experts),
    };
}

DeltaNetWeights deltanet_weights(const gguf::Model &f, int n) {
    using gguf::Type;
    const auto get = [&](const char *name, Type type, std::uint64_t in, std::uint64_t out) {
        return layer_tensor(f, n, name, type, in, out);
    };
    return DeltaNetWeights{
        .qkvz = get("attn_qkv_gate.weight", Type::Q8_0, kEmbd, kQkvz),
        .beta_alpha = get("ssm_beta_alpha.weight", Type::BF16, kEmbd, kBetaAlpha),
        .dt = get("ssm_dt.bias", Type::F32, kVHeads, 1),
        .a = get("ssm_a", Type::F32, kVHeads, 1),
        .conv = get("ssm_conv1d.weight", Type::F32, kConvTaps, kQkv),
        .ssm_norm = get("ssm_norm.weight", Type::F32, kHeadDim, 1),
        .ssm_out = get("ssm_out.weight", Type::Q8_0, kInner, kEmbd),
    };
}

QsaWeights qsa_weights(const gguf::Model &f, int n) {
    using gguf::Type;
    const auto get = [&](const char *name, Type type, std::uint64_t in, std::uint64_t out) {
        return layer_tensor(f, n, name, type, in, out);
    };
    return QsaWeights{
        .q = get("attn_q.weight", Type::Q8_0, kEmbd, kQFull),
        .k = get("attn_k.weight", Type::Q8_0, kEmbd, kKv),
        .v = get("attn_v.weight", Type::Q8_0, kEmbd, kKv),
        .q_norm = get("attn_q_norm.weight", Type::F32, kAttnDim, 1),
        .k_norm = get("attn_k_norm.weight", Type::F32, kAttnDim, 1),
        .out = get("attn_output.weight", Type::Q8_0, kAttnOut, kEmbd),
        .idx_q = get("indexer.q_proj.weight", Type::BF16, kEmbd, kIdxQuery),
        .idx_k = get("indexer.k_proj.weight", Type::BF16, kEmbd, kIdxDim),
        .idx_q_norm = get("indexer.q_norm.weight", Type::F32, kIdxDim, 1),
        .idx_k_norm = get("indexer.k_norm.weight", Type::F32, kIdxDim, 1),
    };
}

} // namespace

HcMixBuffers mix_buffers(const NewFloats &floats) {
    return HcMixBuffers{
        .norm = floats(kHc),
        .hc_norm = floats(kHc),
        .lo_inject = floats(kLowRank + kStreams),
        .lo = floats(kLowRank),
        .gate = floats(kHc),
        .mixed = floats(kEmbd),
    };
}

namespace {

DeltaNetBuffers deltanet_buffers(const NewFloats &floats) {
    return DeltaNetBuffers{
        .qkvz = floats(kQkvz),
        .ba = floats(kBetaAlpha),
        .beta = floats(kVHeads),
        .a_softplus = floats(kVHeads),
        .gdn_gate = floats(kVHeads),
        .conv_state = floats(kQkv * kConvState),
        .gdn_state = floats(kState),
        .conv_raw = floats(kQkv),
        .conv_out = floats(kQkv),
        .qk_norm = floats(kQk),
        .attn_out = floats(kInner),
        .attn_norm = floats(kInner),
        .final_out = floats(kInner),
    };
}

QsaBuffers qsa_buffers(const NewFloats &floats, std::uint32_t n_cells) {
    QsaBuffers b{
        .q_full = floats(kQFull),
        .q = floats(kAttnOut),
        .gate = floats(kAttnOut),
        .q_norm = floats(kAttnOut),
        .q_normed = floats(kAttnOut),
        .q_rope = floats(kAttnOut),
        .k = floats(kKv),
        .k_norm = floats(kKv),
        .k_normed = floats(kKv),
        .k_rope = floats(kKv),
        .v = floats(kKv),
        .k_cache = floats(n_cells * kKv / 2), // two f16 per float
        .v_cache = floats(n_cells * kKv / 2),
        .idx_cache = floats(n_cells * kIdxDim),
        .idx_raw = floats(kIdxDim),
        .idx_mean = floats(kIdxDim),
        .idx_norm = floats(kIdxDim),
        .idx_normed = floats(kIdxDim),
        .idx_new = floats(kIdxDim),
        .idx_k = floats(kIdxRows * kIdxDim),
        .idx_q_raw = floats(kIdxQuery),
        .idx_q_norm = floats(kIdxQuery),
        .idx_q_normed = floats(kIdxQuery),
        .idx_q = floats(kIdxQuery),
        .score = floats(std::max(n_cells / kIdxBlock, kIdxRows)),
        .mask = floats(kKeepAll),
        .blocks = floats(kTopBlocks),
        .attn_parts = floats(kQHeads * std::max(kKeepAll / kAttnChunk, top_parts(1)) * kAttnPart),
        .pregate = floats(kAttnOut),
        .gate_sig = floats(kAttnOut),
        .gated = floats(kAttnOut),
        .f16 = {},
    };
    b.f16 = {.q = b.q_rope,
             .k = b.k_rope,
             .v = b.v,
             .idx_raw = b.idx_raw,
             .idx_pool = b.idx_new,
             .idx_q = b.idx_q};
    return b;
}

} // namespace

F16Inputs f16_input_buffers(const NewFloats &floats) {
    return F16Inputs{
        .q = floats(kAttnOut),
        .k = floats(kKv),
        .v = floats(kKv),
        .idx_raw = floats(kIdxDim),
        .idx_pool = floats(kIdxDim),
        .idx_q = floats(kIdxQuery),
    };
}

namespace {

LayerBuffers layer_buffers(const NewFloats &floats, std::uint32_t n_experts) {
    return LayerBuffers{
        .attn_mix = mix_buffers(floats),
        .ffn_mix = mix_buffers(floats),
        .block_out = floats(kEmbd),
        .combined = floats(kHc),
        .sh_gate = floats(kShexpFf),
        .sh_up = floats(kShexpFf),
        .sh_swiglu = floats(kShexpFf),
        .sh_out = floats(kEmbd),
        .sh_inp = floats(2),
        .sh_gated = floats(kEmbd),
        .router_logits = floats(n_experts),
        .router_probs = floats(n_experts),
        .expert_ids = floats(kExpertsUsed),
        .expert_w = floats((2 * kExpertsUsed) + 2),
        .exp_gate = floats(kExpertsUsed * kExpertFf),
        .exp_up = floats(kExpertsUsed * kExpertFf),
        .exp_swiglu = floats(kExpertsUsed * kExpertFf),
        .exp_down = floats(kExpertsUsed * kEmbd),
        .exp_weighted = floats(kExpertsUsed * kEmbd),
        .moe_out = floats(kEmbd),
        .ffn_out = floats(kEmbd),
        .out = floats(kHc),
    };
}

} // namespace

DeltaNetLayer make_deltanet_layer(const gguf::Model &f, int n, std::uint32_t n_experts,
                                  const NewFloats &floats) {
    return DeltaNetLayer{
        .n = n,
        .w = layer_weights(f, n),
        .b = layer_buffers(floats, n_experts),
        .dw = deltanet_weights(f, n),
        .db = deltanet_buffers(floats),
    };
}

QsaLayer make_qsa_layer(const gguf::Model &f, int n, std::uint32_t n_experts, std::uint32_t n_cells,
                        const NewFloats &floats) {
    return QsaLayer{
        .n = n,
        .w = layer_weights(f, n),
        .b = layer_buffers(floats, n_experts),
        .qw = qsa_weights(f, n),
        .qb = qsa_buffers(floats, n_cells),
    };
}

Ple make_ple(const gguf::Model &f, const NewFloats &floats) {
    using gguf::Type;
    const gguf::Tensor *table = f.find("per_layer_token_embd.weight");
    if (table == nullptr || table->type != Type::IQ4_NL || table->ne[0] != kPleHeadDim) {
        throw std::runtime_error("per_layer_token_embd.weight is not IQ4_NL [128, rows]");
    }
    const auto get = [&](const char *name, Type type, std::uint64_t in,
                         std::uint64_t out) -> const gguf::Tensor & {
        return *layer_tensor(f, kPleLayer, name, type, in, out);
    };
    return Ple{
        .table = *table,
        .key_w = get("ple_key.weight", Type::Q8_0, kPleEmbd, kHc),
        .value_w = get("ple_value.weight", Type::Q8_0, kPleEmbd, kEmbd),
        .norm_key_w = get("ple_norm_key.weight", Type::F32, kHc, 1),
        .norm_query_w = get("ple_norm_query.weight", Type::F32, kHc, 1),
        .norm_conv_w = get("ple_norm_conv.weight", Type::F32, kHc, 1),
        .conv_w = get("ple_conv1d.weight", Type::BF16, kPleTaps, kHc),
        .row_ids = floats(kPleHeads),
        .rows = floats(kPleHeads * kPleRowFloats),
        .embd = floats(kPleEmbd),
        .key = floats(kHc),
        .value = floats(kEmbd),
        .key_norm = floats(kHc),
        .query = floats(kHc),
        .gate = floats(kStreams),
        .gated = floats(kHc),
        .conv_in = floats(kHc),
        .hist = floats(kHc * kPleHist),
        .conv_out = floats(kHc),
        .streams = floats(kHc),
    };
}

PleHash read_ple_hash(const gguf::File &f, std::uint64_t n_rows) {
    const auto fill = [&f](const std::string &key, std::span<std::uint64_t> out) {
        const auto v = f.get_uints(key);
        if (!v || v->size() != out.size()) {
            throw std::runtime_error(key + " is not " + std::to_string(out.size()) + " integers");
        }
        std::ranges::copy(*v, out.begin());
    };
    PleHash h;
    fill("qwen4exp.ple.layer_multipliers", h.multiplier);
    fill("qwen4exp.ple.head_offsets", h.offset);
    fill("qwen4exp.ple.head_vocab_sizes", h.vocab);
    const auto eos = f.get_uint("qwen4exp.ple.eos_token_id");
    if (!eos) {
        throw std::runtime_error("no qwen4exp.ple.eos_token_id");
    }
    h.eos = *eos;
    for (std::uint32_t i = 0; i < kPleHeads; ++i) {
        if (h.vocab.at(i) == 0 || h.offset.at(i) > n_rows ||
            h.vocab.at(i) > n_rows - h.offset.at(i)) {
            throw std::runtime_error("PLE head " + std::to_string(i) + " runs past the table");
        }
    }
    return h;
}

void copy_ple_rows(const std::uint8_t *table, std::span<const std::uint32_t> rows, void *out) {
    const auto page = static_cast<std::uintptr_t>(getpagesize());
    const auto row = [&](std::uint32_t id) { return table + (std::size_t{id} * kPleRowBytes); };
    // note(johnkimec): all asked for first, so rows still on disk are read at the same time.
    // llama.cpp does the same (llama_prefetch_rows in src/llama-impl.cpp).
    for (const std::uint32_t id : rows) {
        const std::uint8_t *at = row(id);
        const std::uintptr_t in_page = reinterpret_cast<std::uintptr_t>(at) & (page - 1);
        posix_madvise(const_cast<std::uint8_t *>(at - in_page), in_page + kPleRowBytes,
                      POSIX_MADV_WILLNEED);
    }
    auto *to = static_cast<std::uint8_t *>(out);
    for (const std::uint32_t id : rows) {
        std::memcpy(to, row(id), kPleRowBytes);
        to += kPleRowBytes;
    }
}

std::array<std::uint32_t, kPleHeads> ple_rows(const PleHash &h,
                                              std::span<const std::uint32_t> seen) {
    // note(johnkimec): an earlier EOS hides itself and everything before it, and a token before the
    // start counts as EOS too. the current token is not checked, so an EOS still sees its own past.
    std::array<std::uint64_t, kPleNgram> ctx{}; // newest first
    ctx.fill(h.eos);
    ctx[0] = seen.back();
    for (std::size_t s = 1; s < kPleNgram && s < seen.size(); ++s) {
        const std::uint32_t t = seen[seen.size() - 1 - s];
        if (t == h.eos) {
            break;
        }
        ctx.at(s) = t;
    }

    std::array<std::uint32_t, kPleHeads> rows{};
    std::uint64_t mixed = ctx[0] * h.multiplier[0];
    for (std::uint32_t n = 1; n < kPleNgram; ++n) {
        mixed ^= ctx.at(n) * h.multiplier.at(n);
        for (std::uint32_t g = 0; g < kPlePerNgram; ++g) {
            const std::uint32_t head = ((n - 1) * kPlePerNgram) + g;
            rows.at(head) =
                static_cast<std::uint32_t>((mixed % h.vocab.at(head)) + h.offset.at(head));
        }
    }
    return rows;
}

} // namespace qwen4
