// bringup: the engine as it is being built, run on the tiny model one token at a time, with every
// tensor it computes dumped for reference/compare_dump.py.
//
//   build/release/bin/bringup models/tiny/tiny-Q4_K_M.gguf refs/tiny-metal out/tiny
//   uv run python reference/compare_dump.py out/tiny refs/tiny-metal
//   build/release/bin/bringup model.gguf refs_dir out_dir --generate
//   build/release/bin/bringup model.gguf refs_dir out_dir --ref-f16-inputs
// make tiny-check runs the last two on the tiny model.
//
// Feeds the same input tokens as the reference (the prompt, then the generated tokens, from
// refs/tiny-metal/manifest.json), one per step. With --generate only the prompt is fed, then the
// engine's own greedy tokens, which must equal the reference's.
//
// The QSA layer rounds six tensors to f16, as the reference does. With --ref-f16-inputs the
// reference's own values are rounded instead of the engine's, so an input error of 1e-6 cannot
// become a different f16 value. The engine's six are still dumped.
//
// Runs the whole tiny model: the embedding, the n-gram embedding (build_inp_ple in llama.cpp's
// src/models/qwen4exp.cpp), layers 0 to 3, the final mix and the LM head. A layer is the attention
// blend (build_hc_mix), its block, hc_combine into the streams, the FFN blend (build_hc_mix again),
// the MoE FFN (build_layer_ffn) and its hc_combine. The block is DeltaNet (build_layer_attn_linear)
// in layers 0 to 2 and QSA (build_layer_attn) in layer 3. Layer 1 starts with PLE (build_ple),
// which adds to its input streams. All in one command buffer per step.

#include "dump.h"
#include "gguf.h"
#include "metal_util.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using qwen4::gguf::File;
using qwen4::gguf::Tensor;

// note(johnkimec): widths are the same in the tiny and the real model (CONVENTIONS.md). they move
// to a shared config with the startup check later.
constexpr std::uint32_t kEmbd = 2048;           // hidden size, qwen4exp.embedding_length
constexpr std::uint32_t kStreams = 4;           // residual streams, qwen4exp.hyper_connection.count
constexpr std::uint32_t kLowRank = 256;         // qwen4exp.hyper_connection.low_rank
constexpr std::uint32_t kHc = kStreams * kEmbd; // all streams as one vector, 8192 floats

constexpr std::uint32_t kHeadDim = 128; // qwen4exp.ssm.state_size, q, k and v heads alike
constexpr std::uint32_t kKHeads = 16;   // qwen4exp.ssm.group_count, q and k heads
constexpr std::uint32_t kVHeads = 32;   // qwen4exp.ssm.time_step_rank, v heads
constexpr std::uint32_t kInner = kVHeads * kHeadDim; // qwen4exp.ssm.inner_size, 4096 floats
constexpr std::uint32_t kQkv = (2 * kKHeads * kHeadDim) + kInner; // q, k and v, 8192 floats
constexpr std::uint32_t kQkvz = kQkv + kInner;                    // then z, 12288 floats
constexpr std::uint32_t kBetaAlpha = 2 * kVHeads;                 // beta, then alpha, 64 floats
constexpr std::uint32_t kConvTaps = 4;                            // qwen4exp.ssm.conv_kernel
constexpr std::uint32_t kConvState = kConvTaps - 1; // inputs kept per channel between tokens
constexpr std::uint32_t kQ = kKHeads * kHeadDim;    // q channels, 2048 floats
constexpr std::uint32_t kQk = 2 * kQ;               // q, then k, 4096 floats
constexpr std::uint32_t kState = kVHeads * kHeadDim * kHeadDim; // 128 x 128 per v head, 2 MB
constexpr std::uint32_t kShexpFf = 512;   // qwen4exp.expert_shared_feed_forward_length
constexpr std::uint32_t kExperts = 16;    // qwen4exp.expert_count
constexpr std::uint32_t kExpertFf = 512;  // qwen4exp.expert_feed_forward_length
constexpr std::uint32_t kExpertsUsed = 8; // qwen4exp.expert_used_count
// note(johnkimec): qwen4exp never sets expert_weights_norm_eps or expert_weights_scale, so
// build_moe_ffn (src/llama-graph.cpp) clamps the chosen weights' sum to the smallest normal f16 and
// does not scale them.
constexpr float kMinWeightSum = 6.103515625e-5F;

constexpr std::uint32_t kLayers = 4; // qwen4exp.block_count of the tiny model, 3 DeltaNet + 1 QSA

// Layer 3, a QSA layer (attention with a sparse indexer).
constexpr std::uint32_t kQHeads = 16;                    // qwen4exp.attention.head_count
constexpr std::uint32_t kKvHeads = 2;                    // qwen4exp.attention.head_count_kv
constexpr std::uint32_t kAttnDim = 256;                  // qwen4exp.attention.key_length
constexpr std::uint32_t kAttnOut = kQHeads * kAttnDim;   // 4096 floats
constexpr std::uint32_t kQFull = 2 * kAttnOut;           // query and gate, 8192 floats
constexpr std::uint32_t kKv = kKvHeads * kAttnDim;       // K or V of one token, 512 floats
constexpr std::uint32_t kRopeDims = 64;                  // qwen4exp.rope.dimension_count
constexpr std::uint32_t kIdxHeads = 4;                   // attention.indexer.head_count
constexpr std::uint32_t kIdxDim = 128;                   // attention.indexer.key_length
constexpr std::uint32_t kIdxTopK = 2048;                 // attention.indexer.top_k, tokens
constexpr std::uint32_t kIdxBlock = 4;                   // attention.compress_ratios
constexpr std::uint32_t kIdxQuery = kIdxHeads * kIdxDim; // 512 floats
// note(johnkimec): cache rows, one per token. 256 is what llama.cpp allocates for the reference
// runs, and its mask is dumped at that length.
constexpr std::uint32_t kCells = 256;
// note(johnkimec): llama.cpp pads the block list to 64 and always leaves one unused (kpool_pad in
// llama-memory-hybrid-idx.cpp), so 64 rows last for 255 tokens.
constexpr std::uint32_t kIdxRows = kCells / kIdxBlock;
constexpr std::size_t kMaxTokens = kCells - 1;
// note(johnkimec): indexer_mask keeps every block. it needs a top-k once more than kIdxTopK tokens
// of blocks can be full.
static_assert(kIdxRows * kIdxBlock <= kIdxTopK);

constexpr int kPleLayer = 1;              // the only entry of qwen4exp.ple.layers
constexpr std::uint32_t kPleNgram = 3;    // qwen4exp.ple.ngram_size, tokens hashed together
constexpr std::uint32_t kPlePerNgram = 8; // qwen4exp.ple.heads_per_ngram
constexpr std::uint32_t kPleHeads = (kPleNgram - 1) * kPlePerNgram; // 8 for 2-grams, 8 for 3-grams
constexpr std::uint32_t kPleHeadDim = 128;                  // embedding_length_per_layer_input
constexpr std::uint32_t kPleEmbd = kPleHeads * kPleHeadDim; // 2048 floats
constexpr std::uint32_t kPleTaps = 4;                       // qwen4exp.ple.conv_kernel
// The conv is dilated by the n-gram size, so it reads back 3, 6 and 9 tokens.
constexpr std::uint32_t kPleHist = (kPleTaps - 1) * kPleNgram;
constexpr float kPleMinAbs = 1e-6F; // clamp under the gate's square root, build_ple

constexpr std::uint32_t kNormThreads = 256; // per stream, 8 numbers each
constexpr std::uint32_t kEltThreads = 256;
constexpr std::uint32_t kSimdGroups = 4; // per matvec threadgroup
constexpr std::uint32_t kSimdWidth = 32;

// Same layout as EmbedArgs in embed.metal.
struct EmbedArgs {
    std::uint32_t n_embd;
    std::uint32_t n_streams;
};

// Same layout as NormArgs in rms_norm.metal.
struct NormArgs {
    std::uint32_t n;
    float eps;
};

// Same layout as EltArgs in elementwise.metal.
struct EltArgs {
    std::uint32_t n;
    float s;
};

// Same layout as MatvecArgs in q8_0_matvec.metal and bf16_matvec.metal.
struct MatvecArgs {
    std::uint32_t n_in;
    std::uint32_t n_rows;
};

// Same layout as HcArgs in hc.metal.
struct HcArgs {
    std::uint32_t n_embd;
    std::uint32_t n_streams;
};

// Same layout as GateArgs in deltanet.metal.
struct GateArgs {
    std::uint32_t n_heads;
};

// Same layout as ConvArgs in deltanet.metal.
struct ConvArgs {
    std::uint32_t n_channels;
};

// Same layout as RecurrentArgs in deltanet.metal.
struct RecurrentArgs {
    std::uint32_t n_heads;
    std::uint32_t n_k_heads;
    float scale;
};

// Same layout as OutGateArgs in deltanet.metal.
struct OutGateArgs {
    std::uint32_t n;
    std::uint32_t head_dim;
};

// Same layout as RouterArgs in ffn.metal.
struct RouterArgs {
    std::uint32_t n_expert;
    std::uint32_t n_used;
    float min_sum;
};
// note(johnkimec): moe_router reads 32 lanes x 4 logits, so more than 128 experts would be cut to
// the first 128 without an error. its list of chosen experts holds 16.
static_assert(kExperts <= 128 && kExperts % 4 == 0);
static_assert(kExpertsUsed <= 16);

// Same layout as ExpertArgs in q4k_matvec.metal.
struct ExpertArgs {
    std::uint32_t n_in;
    std::uint32_t n_rows;
    std::uint32_t x_stride;
    std::uint32_t expert_bytes;
};

// Same layout as CombineArgs in ffn.metal.
struct CombineArgs {
    std::uint32_t n_embd;
    std::uint32_t n_used;
};

// Same layout as PleLookupArgs in ple.metal.
struct PleLookupArgs {
    std::uint32_t head_dim;
};

// Same layout as PleGateArgs in ple.metal.
struct PleGateArgs {
    std::uint32_t n_embd;
    float scale;
    float min_abs;
};

// Same layout as PleConvArgs in ple.metal.
struct PleConvArgs {
    std::uint32_t n_channels;
};
// note(johnkimec): ple_conv has its 4 taps, dilation 3 and 9-token history written in.
static_assert(kPleTaps == 4 && kPleNgram == 3 && kPleHist == 9);

// Same layout as SplitArgs in qsa.metal.
struct SplitArgs {
    std::uint32_t n_heads;
    std::uint32_t head_dim;
};

// Same layout as MulHeadArgs in qsa.metal.
struct MulHeadArgs {
    std::uint32_t n;
    std::uint32_t head_dim;
};

// Same layout as RopeArgs in qsa.metal.
struct RopeArgs {
    std::uint32_t n;
    std::uint32_t head_dim;
    std::uint32_t n_rot;
    float freq_base;
    float pos;
};

// Same layout as StoreArgs in qsa.metal.
struct StoreArgs {
    std::uint32_t n;
    std::uint32_t n_zero;
};

// Same layout as IndexerArgs in qsa.metal.
struct IndexerArgs {
    std::uint32_t dim;
    std::uint32_t n_heads;
    std::uint32_t block;
    std::uint32_t n_blocks;
    std::uint32_t cell;
    std::uint32_t pool_first;
    std::uint32_t pool_step;
    float scale;
};

// Same layout as AttnArgs in qsa.metal.
struct AttnArgs {
    std::uint32_t n_heads;
    std::uint32_t n_kv_heads;
    std::uint32_t head_dim;
    std::uint32_t n_cells;
    float scale;
};

// The constants of the PLE n-gram hash, from the GGUF's qwen4exp.ple keys. Head h owns vocab[h]
// rows of per_layer_token_embd, starting at row offset[h].
struct PleHash {
    std::uint64_t eos = 0;
    std::array<std::uint64_t, kPleNgram> multiplier{};
    std::array<std::uint64_t, kPleHeads> offset{};
    std::array<std::uint64_t, kPleHeads> vocab{};
};

// Reads the hash constants. Throws if a key is missing, has the wrong length, or gives a head rows
// past n_rows, the row count of per_layer_token_embd.
PleHash read_ple_hash(const File &f, std::uint64_t n_rows) {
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

// The table row of each PLE head for the last token in seen, which holds every token so far
// (llm_graph_input_qwen4exp_ple::set_input). Heads 0 to 7 hash the last 2 tokens, 8 to 15 the
// last 3.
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

// The tensor called name, checked to be type with ne[0] = in, ne[1] = out and ne[2] = mats (the
// experts of a 3D tensor, else 1). Throws if not.
const Tensor &need(const File &f, const std::string &name, qwen4::gguf::Type type, std::uint64_t in,
                   std::uint64_t out, std::uint64_t mats = 1) {
    const Tensor *t = f.find(name);
    if (t == nullptr || t->type != type || t->ne[0] != in || t->ne[1] != out || t->ne[2] != mats) {
        throw std::runtime_error(name + " is not " + std::string(qwen4::gguf::type_name(type)) +
                                 " [" + std::to_string(in) + ", " + std::to_string(out) + ", " +
                                 std::to_string(mats) + "]");
    }
    return *t;
}

// One thread per number, for the element-wise kernels. Buffers and args are set by the caller.
void dispatch_elementwise(MTL::ComputeCommandEncoder *enc, std::uint32_t n) {
    enc->dispatchThreads(MTL::Size(n, 1, 1), MTL::Size(std::min(n, kEltThreads), 1, 1));
}

// y = W x with a matvec kernel (q8_0, bf16 or f32), W at offset bytes into weights (n_in in, n_rows
// out). R is the rows per SIMD group the kernel was built for.
// note(johnkimec): R = 1 but for the LM head, since the other matrices are small (2 to 17 MB) and
// need every SIMD group they can get (CONVENTIONS.md, matvec shape).
template <std::uint32_t R = 1>
void encode_matvec(MTL::ComputeCommandEncoder *enc, MTL::ComputePipelineState *pso,
                   MTL::Buffer *weights, std::uint64_t offset, MTL::Buffer *x, MTL::Buffer *y,
                   std::uint32_t n_in, std::uint32_t n_rows) {
    const MatvecArgs args{n_in, n_rows};
    enc->setComputePipelineState(pso);
    enc->setBuffer(weights, offset, 0);
    enc->setBuffer(x, 0, 1);
    enc->setBuffer(y, 0, 2);
    enc->setBytes(&args, sizeof(args), 3);
    const std::uint32_t rows_per_group = kSimdGroups * R;
    const std::uint32_t groups = (n_rows + rows_per_group - 1) / rows_per_group;
    enc->dispatchThreadgroups(MTL::Size(groups, 1, 1),
                              MTL::Size(NS::UInteger{kSimdGroups} * kSimdWidth, 1, 1));
}

// The weights of one build_hc_mix. down_inject holds 256 low-rank down rows, then n_inject inject
// rows (one per stream, none in the final mix). Offsets are into weights. matvec is the pipeline
// for down_inject's and up's type.
struct HcMixWeights {
    MTL::Buffer *weights;
    std::uint64_t gamma;
    std::uint64_t down_inject;
    std::uint64_t up;
    MTL::ComputePipelineState *matvec;
    std::uint32_t n_inject = kStreams;
};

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

// Every kernel bringup runs.
struct Pipelines {
    MTL::ComputePipelineState *embed;
    MTL::ComputePipelineState *rms_norm;
    MTL::ComputePipelineState *mul;
    MTL::ComputePipelineState *scale;
    MTL::ComputePipelineState *silu;
    MTL::ComputePipelineState *matvec;
    MTL::ComputePipelineState *hc_pre;
    MTL::ComputePipelineState *bf16_matvec;
    MTL::ComputePipelineState *gdn_gates;
    MTL::ComputePipelineState *gdn_conv;
    MTL::ComputePipelineState *gdn_recurrent;
    MTL::ComputePipelineState *gdn_out_gate;
    MTL::ComputePipelineState *hc_post;
    MTL::ComputePipelineState *swiglu;
    MTL::ComputePipelineState *f32_matvec;
    MTL::ComputePipelineState *shexp_gate;
    MTL::ComputePipelineState *moe_router;
    MTL::ComputePipelineState *expert_matvec;
    MTL::ComputePipelineState *moe_combine;
    MTL::ComputePipelineState *ple_lookup;
    MTL::ComputePipelineState *ple_gate_value;
    MTL::ComputePipelineState *ple_conv;
    MTL::ComputePipelineState *split_q_gate;
    MTL::ComputePipelineState *mul_head;
    MTL::ComputePipelineState *rope;
    MTL::ComputePipelineState *store_f16;
    MTL::ComputePipelineState *indexer_pool;
    MTL::ComputePipelineState *indexer_gather;
    MTL::ComputePipelineState *indexer_score;
    MTL::ComputePipelineState *indexer_mask;
    MTL::ComputePipelineState *qsa_attn;
    MTL::ComputePipelineState *attn_gate;
    MTL::ComputePipelineState *matvec_r8;
};

// build_hc_mix: the 4 residual streams in, the block's input (mixed) and the inject weights out.
void encode_hc_mix(MTL::ComputeCommandEncoder *enc, const Pipelines &p, const HcMixWeights &w,
                   MTL::Buffer *streams, const HcMixBuffers &b, float eps) {
    const NormArgs norm_args{kEmbd, eps};
    const EltArgs mul_args{kHc, 0.0F};
    const EltArgs scale_args{kLowRank + w.n_inject, 1.0F / kStreams};
    const EltArgs silu_args{kLowRank, 0.0F};
    const HcArgs hc_args{kEmbd, kStreams};

    // norm: each stream normalised on its own.
    enc->setComputePipelineState(p.rms_norm);
    enc->setBuffer(streams, 0, 0);
    enc->setBuffer(b.norm, 0, 1);
    enc->setBytes(&norm_args, sizeof(norm_args), 2);
    enc->dispatchThreadgroups(MTL::Size(kStreams, 1, 1), MTL::Size(kNormThreads, 1, 1));

    // hc_norm: times each stream's gamma. One 8192-number vector from here.
    enc->setComputePipelineState(p.mul);
    enc->setBuffer(b.norm, 0, 0);
    enc->setBuffer(w.weights, w.gamma, 1);
    enc->setBuffer(b.hc_norm, 0, 2);
    enc->setBytes(&mul_args, sizeof(mul_args), 3);
    dispatch_elementwise(enc, kHc);

    // lo (rows 0 to 255) and hc_inject (rows 256 to 259) from one matvec, all times 1/4.
    encode_matvec(enc, w.matvec, w.weights, w.down_inject, b.hc_norm, b.lo_inject, kHc,
                  kLowRank + w.n_inject);
    enc->setComputePipelineState(p.scale);
    enc->setBuffer(b.lo_inject, 0, 0);
    enc->setBuffer(b.lo_inject, 0, 1);
    enc->setBytes(&scale_args, sizeof(scale_args), 2);
    dispatch_elementwise(enc, kLowRank + w.n_inject);

    // hc_gate: silu(lo), then back up to 8192.
    enc->setComputePipelineState(p.silu);
    enc->setBuffer(b.lo_inject, 0, 0);
    enc->setBuffer(b.lo, 0, 1);
    enc->setBytes(&silu_args, sizeof(silu_args), 2);
    dispatch_elementwise(enc, kLowRank);
    encode_matvec(enc, w.matvec, w.weights, w.up, b.lo, b.gate, kLowRank, kHc);

    // hc_mixed: each stream times sigmoid(its gate), then the mean of the streams.
    enc->setComputePipelineState(p.hc_pre);
    enc->setBuffer(b.hc_norm, 0, 0);
    enc->setBuffer(b.gate, 0, 1);
    enc->setBuffer(b.mixed, 0, 2);
    enc->setBytes(&hc_args, sizeof(hc_args), 3);
    dispatch_elementwise(enc, kEmbd);
}

// The weights every layer has (both blends and the MoE FFN), looked up as blk.N.*. They point into
// the File.
struct LayerWeights {
    // The two blends. The attention blend's matrices are Q8_0, the FFN blend's are BF16.
    const Tensor *attn_gamma;
    const Tensor *attn_down_inject;
    const Tensor *attn_up;
    const Tensor *ffn_gamma;
    const Tensor *ffn_down_inject;
    const Tensor *ffn_up;
    // The shared expert, a SwiGLU FFN of width 512 with its own 1-row gate.
    const Tensor *shexp_gate;
    const Tensor *shexp_up;
    const Tensor *shexp_down;
    const Tensor *shexp_inp;
    // The router and the routed experts.
    const Tensor *router;
    const Tensor *exp_gate;
    const Tensor *exp_up;
    const Tensor *exp_down;
};

// The weights of a DeltaNet layer's block.
struct DeltaNetWeights {
    // qkvz holds the q, k and v rows, then the z rows. beta_alpha holds one beta row
    // per v head, then one alpha row per v head.
    const Tensor *qkvz;
    const Tensor *beta_alpha;
    const Tensor *dt;
    const Tensor *a;
    const Tensor *conv;
    const Tensor *ssm_norm;
    const Tensor *ssm_out;
};

// The weights of a QSA layer's block. Each head of attn_q's output is 256 query numbers, then 256
// gate numbers.
struct QsaWeights {
    const Tensor *q;
    const Tensor *k;
    const Tensor *v;
    const Tensor *q_norm;
    const Tensor *k_norm;
    const Tensor *out;
    const Tensor *idx_q;
    const Tensor *idx_k;
    const Tensor *idx_q_norm;
    const Tensor *idx_k_norm;
};

// Layer n's tensor blk.N.<name>. Throws if it is missing or has the wrong type or shape.
const Tensor *layer_tensor(const File &f, int n, const char *name, qwen4::gguf::Type type,
                           std::uint64_t in, std::uint64_t out, std::uint64_t mats = 1) {
    return &need(f, "blk." + std::to_string(n) + "." + name, type, in, out, mats);
}

// Looks up layer n's weights. Throws if one is missing or has the wrong type or shape.
LayerWeights layer_weights(const File &f, int n) {
    using qwen4::gguf::Type;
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
        .router = get("ffn_gate_inp.weight", Type::F32, kEmbd, kExperts),
        .exp_gate = get("ffn_gate_exps.weight", Type::Q4_K, kEmbd, kExpertFf, kExperts),
        .exp_up = get("ffn_up_exps.weight", Type::Q4_K, kEmbd, kExpertFf, kExperts),
        .exp_down = get("ffn_down_exps.weight", Type::Q4_K, kExpertFf, kEmbd, kExperts),
    };
}

DeltaNetWeights deltanet_weights(const File &f, int n) {
    using qwen4::gguf::Type;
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

QsaWeights qsa_weights(const File &f, int n) {
    using qwen4::gguf::Type;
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

// A new buffer of n floats, zeroed.
using NewFloats = std::function<MTL::Buffer *(std::uint32_t)>;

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
    MTL::Buffer *idx_q;    // indexer_q, rounded in indexer_score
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
    MTL::Buffer *idx_k;      // indexer_k, 64 x 128
    MTL::Buffer *idx_q_raw;
    MTL::Buffer *idx_q_norm; // norm.4
    MTL::Buffer *idx_q_normed;
    MTL::Buffer *idx_q;    // indexer_q
    MTL::Buffer *score;    // indexer_score
    MTL::Buffer *mask;     // indexer_sel and kq_mask_qsa
    MTL::Buffer *pregate;  // attn_pregate
    MTL::Buffer *gate_sig; // gate_sigmoid
    MTL::Buffer *gated;    // attn_gated
    F16Inputs f16;
};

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

QsaBuffers qsa_buffers(const NewFloats &floats) {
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
        .k_cache = floats(kCells * kKv / 2), // two f16 per float
        .v_cache = floats(kCells * kKv / 2),
        .idx_cache = floats(kCells * kIdxDim),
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
        .score = floats(kIdxRows),
        .mask = floats(kCells),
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

// Buffers of their own for the reference's values.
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

// Fills them with layer n's tensors from one step of the reference.
void load_f16_inputs(const std::filesystem::path &step_dir, int n, const F16Inputs &in) {
    const auto load = [&](const char *name, const char *repeat, MTL::Buffer *b, std::size_t count) {
        const std::string file = qwen4::layer_name(name, n) + repeat + ".npy";
        qwen4::read_npy(step_dir / file, std::span(static_cast<float *>(b->contents()), count));
    };
    load("Qcur", "", in.q, kAttnOut);
    load("Kcur", ".1", in.k, kKv);
    load("Vcur", "", in.v, kKv);
    load("indexer_k_raw", "", in.idx_raw, kIdxDim);
    load("indexer_pool_k_new", "", in.idx_pool, kIdxDim);
    load("indexer_q", "", in.idx_q, kIdxQuery);
}

LayerBuffers layer_buffers(const NewFloats &floats) {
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
        .router_logits = floats(kExperts),
        .router_probs = floats(kExperts),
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

// One DeltaNet layer. n is its number, for the weight and dump names.
struct DeltaNetLayer {
    int n;
    LayerWeights w;
    LayerBuffers b;
    DeltaNetWeights dw;
    DeltaNetBuffers db;
    // The two states before the current token, for the dump.
    std::vector<float> conv_state_at;
    std::vector<float> state_predelta;
};

DeltaNetLayer make_deltanet_layer(const File &f, int n, const NewFloats &floats) {
    return DeltaNetLayer{
        .n = n,
        .w = layer_weights(f, n),
        .b = layer_buffers(floats),
        .dw = deltanet_weights(f, n),
        .db = deltanet_buffers(floats),
        .conv_state_at = std::vector<float>(std::size_t{kQkv} * kConvState),
        .state_predelta = std::vector<float>(kState),
    };
}

// One QSA layer.
struct QsaLayer {
    int n;
    LayerWeights w;
    LayerBuffers b;
    QsaWeights qw;
    QsaBuffers qb;
};

QsaLayer make_qsa_layer(const File &f, int n, const NewFloats &floats) {
    return QsaLayer{
        .n = n,
        .w = layer_weights(f, n),
        .b = layer_buffers(floats),
        .qw = qsa_weights(f, n),
        .qb = qsa_buffers(floats),
    };
}

// Copies the layer's states for the dump. Call it before the step runs.
// note(johnkimec): the kernels move both states on in place, and llama.cpp dumps them as they were
// before the token.
void copy_states(DeltaNetLayer &layer) {
    std::memcpy(layer.conv_state_at.data(), layer.db.conv_state->contents(),
                layer.conv_state_at.size() * sizeof(float));
    std::memcpy(layer.state_predelta.data(), layer.db.gdn_state->contents(),
                layer.state_predelta.size() * sizeof(float));
}

// y[s] = W[ids[s]] x[s] for the 8 chosen experts, x_stride floats between slots' x.
void encode_experts(MTL::ComputeCommandEncoder *enc, const Pipelines &p, MTL::Buffer *weights,
                    const Tensor &w, MTL::Buffer *ids, MTL::Buffer *in, MTL::Buffer *out,
                    std::uint32_t x_stride) {
    const ExpertArgs args{static_cast<std::uint32_t>(w.ne[0]), static_cast<std::uint32_t>(w.ne[1]),
                          x_stride, static_cast<std::uint32_t>(w.nbytes / w.ne[2])};
    enc->setComputePipelineState(p.expert_matvec);
    enc->setBuffer(weights, w.offset, 0);
    enc->setBuffer(in, 0, 1);
    enc->setBuffer(out, 0, 2);
    enc->setBuffer(ids, 0, 3);
    enc->setBytes(&args, sizeof(args), 4);
    enc->dispatchThreadgroups(
        MTL::Size((args.n_rows + kSimdGroups - 1) / kSimdGroups, kExpertsUsed, 1),
        MTL::Size(NS::UInteger{kSimdGroups} * kSimdWidth, 1, 1));
}

// The start of every layer: the attention blend, norm-N to hc_mixed-N. in is the 4 streams (8192
// floats). The block reads b.attn_mix.mixed and writes b.block_out. The comments name the tensors
// for layer N, with .1 and .2 for repeats in the layer.
void encode_attn_blend(MTL::ComputeCommandEncoder *enc, const Pipelines &p, MTL::Buffer *weights,
                       const LayerWeights &w, const LayerBuffers &b, MTL::Buffer *in, float eps) {
    const HcMixWeights attn_mix_w{weights, w.attn_gamma->offset, w.attn_down_inject->offset,
                                  w.attn_up->offset, p.matvec};
    encode_hc_mix(enc, p, attn_mix_w, in, b.attn_mix, eps);
}

// The DeltaNet block (build_layer_attn_linear), from layer.attn_mix.mixed to layer.block_out.
void encode_deltanet(MTL::ComputeCommandEncoder *enc, const Pipelines &p, MTL::Buffer *weights,
                     const DeltaNetWeights &w, const DeltaNetBuffers &b, const LayerBuffers &layer,
                     float eps) {
    MTL::Buffer *x = layer.attn_mix.mixed;
    MTL::Buffer *y = layer.block_out;
    const GateArgs gate_args{kVHeads};
    const ConvArgs conv_args{kQkv};
    // note(johnkimec): llama.cpp's L2 norm is rms_norm with eps / 128 then times 1 / sqrt(128)
    // (build_gdn_l2_norm in src/models/models.h), which is x / sqrt(sum(x^2) + eps).
    const NormArgs l2_args{kHeadDim, eps / static_cast<float>(kHeadDim)};
    const EltArgs l2_scale_args{kQk, 1.0F / std::sqrt(static_cast<float>(kHeadDim))};
    const RecurrentArgs recurrent_args{kVHeads, kKHeads,
                                       1.0F / std::sqrt(static_cast<float>(kHeadDim))};
    const NormArgs head_norm_args{kHeadDim, eps};
    const OutGateArgs out_gate_args{kInner, kHeadDim};

    // DeltaNet projections. q, k, v and z from one Q8_0 matvec, beta and alpha from one BF16
    // matvec, both reading hc_mixed-N.
    encode_matvec(enc, p.matvec, weights, w.qkvz->offset, x, b.qkvz, kEmbd, kQkvz);
    encode_matvec(enc, p.bf16_matvec, weights, w.beta_alpha->offset, x, b.ba, kEmbd, kBetaAlpha);

    // beta_sigmoid-N, a_softplus-N and gate-N, one thread per v head.
    enc->setComputePipelineState(p.gdn_gates);
    enc->setBuffer(b.ba, 0, 0);
    enc->setBuffer(weights, w.dt->offset, 1);
    enc->setBuffer(weights, w.a->offset, 2);
    enc->setBuffer(b.beta, 0, 3);
    enc->setBuffer(b.a_softplus, 0, 4);
    enc->setBuffer(b.gdn_gate, 0, 5);
    enc->setBytes(&gate_args, sizeof(gate_args), 6);
    dispatch_elementwise(enc, kVHeads);

    // conv_output_raw-N and conv_output_silu-N from the conv window, which moves on by one.
    enc->setComputePipelineState(p.gdn_conv);
    enc->setBuffer(b.qkvz, 0, 0);
    enc->setBuffer(weights, w.conv->offset, 1);
    enc->setBuffer(b.conv_state, 0, 2);
    enc->setBuffer(b.conv_raw, 0, 3);
    enc->setBuffer(b.conv_out, 0, 4);
    enc->setBytes(&conv_args, sizeof(conv_args), 5);
    dispatch_elementwise(enc, kQkv);

    // q_conv_predelta-N and k_conv_predelta-N: each q and k head scaled to unit length. q and
    // k sit next to each other, so one dispatch covers all 32 heads.
    enc->setComputePipelineState(p.rms_norm);
    enc->setBuffer(b.conv_out, 0, 0);
    enc->setBuffer(b.qk_norm, 0, 1);
    enc->setBytes(&l2_args, sizeof(l2_args), 2);
    enc->dispatchThreadgroups(MTL::Size(kQk / kHeadDim, 1, 1), MTL::Size(kHeadDim, 1, 1));
    enc->setComputePipelineState(p.scale);
    enc->setBuffer(b.qk_norm, 0, 0);
    enc->setBuffer(b.qk_norm, 0, 1);
    enc->setBytes(&l2_scale_args, sizeof(l2_scale_args), 2);
    dispatch_elementwise(enc, kQk);

    // attn_output-N and the state moved on in place (new_state-N). One SIMD group per state
    // row, 32 heads x 128 rows.
    enc->setComputePipelineState(p.gdn_recurrent);
    enc->setBuffer(b.qk_norm, 0, 0);
    enc->setBuffer(b.qk_norm, std::size_t{kQ} * sizeof(float), 1);
    enc->setBuffer(b.conv_out, std::size_t{kQk} * sizeof(float), 2);
    enc->setBuffer(b.gdn_gate, 0, 3);
    enc->setBuffer(b.beta, 0, 4);
    enc->setBuffer(b.gdn_state, 0, 5);
    enc->setBuffer(b.attn_out, 0, 6);
    enc->setBytes(&recurrent_args, sizeof(recurrent_args), 7);
    enc->dispatchThreadgroups(MTL::Size(kInner / kSimdGroups, 1, 1),
                              MTL::Size(NS::UInteger{kSimdGroups} * kSimdWidth, 1, 1));

    // norm-N.1: each head of attn_output RMS-normed on its own.
    enc->setComputePipelineState(p.rms_norm);
    enc->setBuffer(b.attn_out, 0, 0);
    enc->setBuffer(b.attn_norm, 0, 1);
    enc->setBytes(&head_norm_args, sizeof(head_norm_args), 2);
    enc->dispatchThreadgroups(MTL::Size(kVHeads, 1, 1), MTL::Size(kHeadDim, 1, 1));

    // final_output-N: times ssm_norm, times sigmoid(z).
    enc->setComputePipelineState(p.gdn_out_gate);
    enc->setBuffer(b.attn_norm, 0, 0);
    enc->setBuffer(weights, w.ssm_norm->offset, 1);
    enc->setBuffer(b.qkvz, std::size_t{kQkv} * sizeof(float), 2);
    enc->setBuffer(b.final_out, 0, 3);
    enc->setBytes(&out_gate_args, sizeof(out_gate_args), 4);
    dispatch_elementwise(enc, kInner);

    // linear_attn_out-N: back to the hidden size.
    encode_matvec(enc, p.matvec, weights, w.ssm_out->offset, b.final_out, y, kInner, kEmbd);
}

// RMS norm of each head of dim numbers (to norm), then times the same w for every head (to y).
void encode_head_norm(MTL::ComputeCommandEncoder *enc, const Pipelines &p, MTL::Buffer *weights,
                      const Tensor &w, MTL::Buffer *x, MTL::Buffer *norm, MTL::Buffer *y,
                      std::uint32_t n_heads, std::uint32_t dim, float eps) {
    const NormArgs norm_args{dim, eps};
    enc->setComputePipelineState(p.rms_norm);
    enc->setBuffer(x, 0, 0);
    enc->setBuffer(norm, 0, 1);
    enc->setBytes(&norm_args, sizeof(norm_args), 2);
    enc->dispatchThreadgroups(MTL::Size(n_heads, 1, 1), MTL::Size(dim, 1, 1));
    const MulHeadArgs mul_args{n_heads * dim, dim};
    enc->setComputePipelineState(p.mul_head);
    enc->setBuffer(norm, 0, 0);
    enc->setBuffer(weights, w.offset, 1);
    enc->setBuffer(y, 0, 2);
    enc->setBytes(&mul_args, sizeof(mul_args), 3);
    dispatch_elementwise(enc, n_heads * dim);
}

// y = x turned to position pos, the first 64 numbers of each head of dim.
void encode_rope(MTL::ComputeCommandEncoder *enc, const Pipelines &p, MTL::Buffer *x,
                 MTL::Buffer *y, std::uint32_t n_heads, std::uint32_t dim, float freq_base,
                 std::uint32_t pos) {
    const RopeArgs args{n_heads * dim, dim, kRopeDims, freq_base, static_cast<float>(pos)};
    enc->setComputePipelineState(p.rope);
    enc->setBuffer(x, 0, 0);
    enc->setBuffer(y, 0, 1);
    enc->setBytes(&args, sizeof(args), 2);
    dispatch_elementwise(enc, args.n);
}

// Writes n floats of x, then n_zero zeros, into an f16 cache, starting at its number first.
void encode_store(MTL::ComputeCommandEncoder *enc, const Pipelines &p, MTL::Buffer *x,
                  MTL::Buffer *cache, std::uint32_t first, std::uint32_t n,
                  std::uint32_t n_zero = 0) {
    const StoreArgs args{n, n_zero};
    enc->setComputePipelineState(p.store_f16);
    enc->setBuffer(x, 0, 0);
    enc->setBuffer(cache, std::size_t{first} * sizeof(std::uint16_t), 1);
    enc->setBytes(&args, sizeof(args), 2);
    dispatch_elementwise(enc, n + n_zero);
}

// What a QSA block needs to know besides its buffers.
struct QsaStep {
    float eps;         // of the RMS norms
    float freq_base;   // of RoPE
    std::uint32_t pos; // the token's position, also its cache row
};

// The indexer (build_qsa_sel): which cache rows the attention reads, as b.mask. x is hc_mixed-N.
void encode_indexer(MTL::ComputeCommandEncoder *enc, const Pipelines &p, MTL::Buffer *weights,
                    const QsaWeights &w, const QsaBuffers &b, MTL::Buffer *x, const QsaStep &t) {
    const auto [eps, freq_base, pos] = t;
    const std::uint32_t n_blocks = (pos + 1) / kIdxBlock;
    const bool full = (pos + 1) % kIdxBlock == 0; // this token fills a block
    // note(johnkimec): when no block is full llama.cpp still pools one (set_input_kpool), row 0
    // four times at position 0, and stores it with row 0, whose pooled slot no block uses. it only
    // shows in the dumps.
    const std::uint32_t first = full ? pos + 1 - kIdxBlock : 0;
    const std::uint32_t slot = full ? pos : 0;
    const IndexerArgs args{
        .dim = kIdxDim,
        .n_heads = kIdxHeads,
        .block = kIdxBlock,
        .n_blocks = n_blocks,
        .cell = pos,
        .pool_first = first,
        .pool_step = full ? 1U : 0U,
        .scale = 1.0F / std::sqrt(static_cast<float>(kIdxDim)),
    };

    // indexer_k_raw-N, stored with an empty pooled slot after it.
    encode_matvec(enc, p.bf16_matvec, weights, w.idx_k->offset, x, b.idx_raw, kEmbd, kIdxDim);
    encode_store(enc, p, b.f16.idx_raw, b.idx_cache, pos * 2 * kIdxDim, kIdxDim, kIdxDim);

    // indexer_pool_k_new-N: the mean of the block's raw keys, normed (norm-N.3) and turned to the
    // position of its first token. Stored with its last token.
    enc->setComputePipelineState(p.indexer_pool);
    enc->setBuffer(b.idx_cache, 0, 0);
    enc->setBuffer(b.idx_mean, 0, 1);
    enc->setBytes(&args, sizeof(args), 2);
    dispatch_elementwise(enc, kIdxDim);
    encode_head_norm(enc, p, weights, *w.idx_k_norm, b.idx_mean, b.idx_norm, b.idx_normed, 1,
                     kIdxDim, eps);
    encode_rope(enc, p, b.idx_normed, b.idx_new, 1, kIdxDim, freq_base, first);
    encode_store(enc, p, b.f16.idx_pool, b.idx_cache, ((2 * slot) + 1) * kIdxDim, kIdxDim);

    // indexer_k-N: the pooled keys, one row per block.
    enc->setComputePipelineState(p.indexer_gather);
    enc->setBuffer(b.idx_cache, 0, 0);
    enc->setBuffer(b.idx_k, 0, 1);
    enc->setBytes(&args, sizeof(args), 2);
    dispatch_elementwise(enc, kIdxRows * kIdxDim);

    // indexer_q-N, 4 heads of 128, with norm-N.4 on the way.
    encode_matvec(enc, p.bf16_matvec, weights, w.idx_q->offset, x, b.idx_q_raw, kEmbd, kIdxQuery);
    encode_head_norm(enc, p, weights, *w.idx_q_norm, b.idx_q_raw, b.idx_q_norm, b.idx_q_normed,
                     kIdxHeads, kIdxDim, eps);
    encode_rope(enc, p, b.idx_q_normed, b.idx_q, kIdxHeads, kIdxDim, freq_base, pos);

    // indexer_score-N, then indexer_sel-N, which kq_mask_qsa-N repeats.
    enc->setComputePipelineState(p.indexer_score);
    enc->setBuffer(b.f16.idx_q, 0, 0);
    enc->setBuffer(b.idx_k, 0, 1);
    enc->setBuffer(b.score, 0, 2);
    enc->setBytes(&args, sizeof(args), 3);
    enc->dispatchThreadgroups(MTL::Size(kIdxRows, 1, 1), MTL::Size(kSimdWidth, 1, 1));
    enc->setComputePipelineState(p.indexer_mask);
    enc->setBuffer(b.score, 0, 0);
    enc->setBuffer(b.mask, 0, 1);
    enc->setBytes(&args, sizeof(args), 2);
    dispatch_elementwise(enc, kCells);
}

// The QSA block (build_layer_attn), from layer.attn_mix.mixed to layer.block_out.
void encode_qsa(MTL::ComputeCommandEncoder *enc, const Pipelines &p, MTL::Buffer *weights,
                const QsaWeights &w, const QsaBuffers &b, const LayerBuffers &layer,
                const QsaStep &t) {
    const auto [eps, freq_base, pos] = t;
    MTL::Buffer *x = layer.attn_mix.mixed;
    MTL::Buffer *y = layer.block_out;
    encode_indexer(enc, p, weights, w, b, x, t);

    // Qcur_full-N, split into Qcur_reshaped-N and gate_reshaped-N, then Kcur-N and Vcur-N.
    encode_matvec(enc, p.matvec, weights, w.q->offset, x, b.q_full, kEmbd, kQFull);
    encode_matvec(enc, p.matvec, weights, w.k->offset, x, b.k, kEmbd, kKv);
    encode_matvec(enc, p.matvec, weights, w.v->offset, x, b.v, kEmbd, kKv);
    const SplitArgs split_args{kQHeads, kAttnDim};
    enc->setComputePipelineState(p.split_q_gate);
    enc->setBuffer(b.q_full, 0, 0);
    enc->setBuffer(b.q, 0, 1);
    enc->setBuffer(b.gate, 0, 2);
    enc->setBytes(&split_args, sizeof(split_args), 3);
    dispatch_elementwise(enc, kAttnOut);

    // Qcur_normed-N and Kcur_normed-N (norm-N.1 and .2 on the way), then Qcur-N and Kcur-N.1.
    encode_head_norm(enc, p, weights, *w.q_norm, b.q, b.q_norm, b.q_normed, kQHeads, kAttnDim, eps);
    encode_head_norm(enc, p, weights, *w.k_norm, b.k, b.k_norm, b.k_normed, kKvHeads, kAttnDim,
                     eps);
    encode_rope(enc, p, b.q_normed, b.q_rope, kQHeads, kAttnDim, freq_base, pos);
    encode_rope(enc, p, b.k_normed, b.k_rope, kKvHeads, kAttnDim, freq_base, pos);

    // This token's row of the K/V cache, then attn_pregate-N over the rows the mask keeps.
    encode_store(enc, p, b.f16.k, b.k_cache, pos * kKv, kKv);
    encode_store(enc, p, b.f16.v, b.v_cache, pos * kKv, kKv);
    const AttnArgs attn_args{kQHeads, kKvHeads, kAttnDim, kCells,
                             1.0F / std::sqrt(static_cast<float>(kAttnDim))};
    enc->setComputePipelineState(p.qsa_attn);
    enc->setBuffer(b.f16.q, 0, 0);
    enc->setBuffer(b.k_cache, 0, 1);
    enc->setBuffer(b.v_cache, 0, 2);
    enc->setBuffer(b.mask, 0, 3);
    enc->setBuffer(b.pregate, 0, 4);
    enc->setBytes(&attn_args, sizeof(attn_args), 5);
    enc->dispatchThreadgroups(MTL::Size(kQHeads, 1, 1), MTL::Size(kSimdWidth, 1, 1));

    // gate_sigmoid-N and attn_gated-N, then attn_output-N, back to the hidden size.
    enc->setComputePipelineState(p.attn_gate);
    enc->setBuffer(b.pregate, 0, 0);
    enc->setBuffer(b.gate, 0, 1);
    enc->setBuffer(b.gate_sig, 0, 2);
    enc->setBuffer(b.gated, 0, 3);
    dispatch_elementwise(enc, kAttnOut);
    encode_matvec(enc, p.matvec, weights, w.out->offset, b.gated, y, kAttnOut, kEmbd);
}

// The rest of every layer: the block's hc_combine, the FFN blend, the MoE FFN and its hc_combine.
// in is the layer's input streams. The result goes to b.out.
void encode_layer_end(MTL::ComputeCommandEncoder *enc, const Pipelines &p, MTL::Buffer *weights,
                      const LayerWeights &w, const LayerBuffers &b, MTL::Buffer *in, float eps) {
    const HcMixWeights ffn_mix_w{weights, w.ffn_gamma->offset, w.ffn_down_inject->offset,
                                 w.ffn_up->offset, p.bf16_matvec};
    const HcArgs post_args{kEmbd, kStreams};
    const EltArgs swiglu_args{kShexpFf, 0.0F};
    const EltArgs shexp_gate_args{kEmbd, 0.0F};
    const RouterArgs router_args{kExperts, kExpertsUsed, kMinWeightSum};
    const EltArgs exp_swiglu_args{kExpertsUsed * kExpertFf, 0.0F};
    const CombineArgs combine_args{kEmbd, kExpertsUsed};

    // hc_combine-N: the block output added into each stream, weighted by hc_inject-N.
    enc->setComputePipelineState(p.hc_post);
    enc->setBuffer(in, 0, 0);
    enc->setBuffer(b.block_out, 0, 1);
    enc->setBuffer(b.attn_mix.lo_inject, std::size_t{kLowRank} * sizeof(float), 2);
    enc->setBuffer(b.combined, 0, 3);
    enc->setBytes(&post_args, sizeof(post_args), 4);
    dispatch_elementwise(enc, kHc);

    // The FFN blend on hc_combine-N: norm-N.2 (norm-N.5 in a QSA layer), hc_norm-N.1,
    // hc_inject-N.1, hc_gate-N.1, hc_mixed-N.1.
    encode_hc_mix(enc, p, ffn_mix_w, b.combined, b.ffn_mix, eps);

    // Shared expert on hc_mixed-N.1: ffn_gate-N and ffn_up-N (2048 -> 512), ffn_swiglu-N,
    // ffn_shexp-N (512 -> 2048).
    encode_matvec(enc, p.matvec, weights, w.shexp_gate->offset, b.ffn_mix.mixed, b.sh_gate, kEmbd,
                  kShexpFf);
    encode_matvec(enc, p.matvec, weights, w.shexp_up->offset, b.ffn_mix.mixed, b.sh_up, kEmbd,
                  kShexpFf);
    enc->setComputePipelineState(p.swiglu);
    enc->setBuffer(b.sh_gate, 0, 0);
    enc->setBuffer(b.sh_up, 0, 1);
    enc->setBuffer(b.sh_swiglu, 0, 2);
    enc->setBytes(&swiglu_args, sizeof(swiglu_args), 3);
    dispatch_elementwise(enc, kShexpFf);
    encode_matvec(enc, p.matvec, weights, w.shexp_down->offset, b.sh_swiglu, b.sh_out, kShexpFf,
                  kEmbd);

    // shared_expert_gate-N (one number), its sigmoid, and ffn_shexp_gated-N.
    encode_matvec(enc, p.f32_matvec, weights, w.shexp_inp->offset, b.ffn_mix.mixed, b.sh_inp, kEmbd,
                  1);
    enc->setComputePipelineState(p.shexp_gate);
    enc->setBuffer(b.sh_out, 0, 0);
    enc->setBuffer(b.sh_inp, 0, 1);
    enc->setBuffer(b.sh_inp, sizeof(float), 2);
    enc->setBuffer(b.sh_gated, 0, 3);
    enc->setBytes(&shexp_gate_args, sizeof(shexp_gate_args), 4);
    dispatch_elementwise(enc, kEmbd);

    // MoE router on hc_mixed-N.1: ffn_moe_logits-N (2048 -> 16), ffn_moe_probs-N, the 8 best
    // experts, ffn_moe_weights-N, its sum (clamped) and ffn_moe_weights_norm-N.
    encode_matvec(enc, p.f32_matvec, weights, w.router->offset, b.ffn_mix.mixed, b.router_logits,
                  kEmbd, kExperts);
    enc->setComputePipelineState(p.moe_router);
    enc->setBuffer(b.router_logits, 0, 0);
    enc->setBuffer(b.router_probs, 0, 1);
    enc->setBuffer(b.expert_ids, 0, 2);
    enc->setBuffer(b.expert_w, 0, 3);
    enc->setBytes(&router_args, sizeof(router_args), 4);
    enc->dispatchThreads(MTL::Size(kSimdWidth, 1, 1), MTL::Size(kSimdWidth, 1, 1));

    // The 8 chosen experts: ffn_moe_gate-N and ffn_moe_up-N (2048 -> 512, all on
    // hc_mixed-N.1), ffn_moe_swiglu-N, ffn_moe_down-N (512 -> 2048, each on its own swiglu).
    encode_experts(enc, p, weights, *w.exp_gate, b.expert_ids, b.ffn_mix.mixed, b.exp_gate, 0);
    encode_experts(enc, p, weights, *w.exp_up, b.expert_ids, b.ffn_mix.mixed, b.exp_up, 0);
    enc->setComputePipelineState(p.swiglu);
    enc->setBuffer(b.exp_gate, 0, 0);
    enc->setBuffer(b.exp_up, 0, 1);
    enc->setBuffer(b.exp_swiglu, 0, 2);
    enc->setBytes(&exp_swiglu_args, sizeof(exp_swiglu_args), 3);
    dispatch_elementwise(enc, kExpertsUsed * kExpertFf);
    encode_experts(enc, p, weights, *w.exp_down, b.expert_ids, b.exp_swiglu, b.exp_down, kExpertFf);

    // ffn_moe_weighted-N, ffn_moe_out-N, and ffn_out-N with the shared expert added.
    enc->setComputePipelineState(p.moe_combine);
    enc->setBuffer(b.exp_down, 0, 0);
    enc->setBuffer(b.expert_w, std::size_t{kExpertsUsed + 2} * sizeof(float), 1);
    enc->setBuffer(b.sh_gated, 0, 2);
    enc->setBuffer(b.exp_weighted, 0, 3);
    enc->setBuffer(b.moe_out, 0, 4);
    enc->setBuffer(b.ffn_out, 0, 5);
    enc->setBytes(&combine_args, sizeof(combine_args), 6);
    dispatch_elementwise(enc, kEmbd);

    // l_last-N: the FFN output added into each stream, weighted by hc_inject-N.1.
    enc->setComputePipelineState(p.hc_post);
    enc->setBuffer(b.combined, 0, 0);
    enc->setBuffer(b.ffn_out, 0, 1);
    enc->setBuffer(b.ffn_mix.lo_inject, std::size_t{kLowRank} * sizeof(float), 2);
    enc->setBuffer(b.out, 0, 3);
    enc->setBytes(&post_args, sizeof(post_args), 4);
    dispatch_elementwise(enc, kHc);
}

// One DeltaNet layer, from its input streams (in, only read) to layer.b.out.
void encode_layer(MTL::ComputeCommandEncoder *enc, const Pipelines &p, MTL::Buffer *weights,
                  const DeltaNetLayer &layer, MTL::Buffer *in, float eps) {
    const LayerBuffers &b = layer.b;
    encode_attn_blend(enc, p, weights, layer.w, b, in, eps);
    encode_deltanet(enc, p, weights, layer.dw, layer.db, b, eps);
    encode_layer_end(enc, p, weights, layer.w, b, in, eps);
}

// One QSA layer, the same way.
void encode_layer(MTL::ComputeCommandEncoder *enc, const Pipelines &p, MTL::Buffer *weights,
                  const QsaLayer &layer, MTL::Buffer *in, const QsaStep &t) {
    const LayerBuffers &b = layer.b;
    encode_attn_blend(enc, p, weights, layer.w, b, in, t.eps);
    encode_qsa(enc, p, weights, layer.qw, layer.qb, b, t);
    encode_layer_end(enc, p, weights, layer.w, b, in, t.eps);
}

const float *data(MTL::Buffer *b) { return static_cast<const float *>(b->contents()); }

// Writes the 5 tensors of one build_hc_mix of layer n, in llama.cpp's order. A second call writes
// them as repeats (norm-N.1 or .2, hc_norm-N.1, ...), so call it in compute order.
void dump_hc_mix(qwen4::Dump &dump, int n, const HcMixBuffers &b) {
    dump.write(qwen4::layer_name("norm", n), data(b.norm), {kStreams, kEmbd});
    dump.write(qwen4::layer_name("hc_norm", n), data(b.hc_norm), {kHc});
    dump.write(qwen4::layer_name("hc_inject", n), data(b.lo_inject) + kLowRank, {kStreams});
    dump.write(qwen4::layer_name("hc_gate", n), data(b.gate), {kHc});
    dump.write(qwen4::layer_name("hc_mixed", n), data(b.mixed), {kEmbd});
}

// Writes the tensors after a layer's block, hc_combine to l_last (27 of them).
void dump_layer_end(qwen4::Dump &dump, int n, const LayerBuffers &b) {
    dump.write(qwen4::layer_name("hc_combine", n), data(b.combined), {kStreams, kEmbd});
    dump_hc_mix(dump, n, b.ffn_mix);
    dump.write(qwen4::layer_name("ffn_moe_logits", n), data(b.router_logits), {kExperts});
    dump.write(qwen4::layer_name("ffn_moe_probs", n), data(b.router_probs), {kExperts});
    dump.write(qwen4::layer_name("ffn_moe_weights", n), data(b.expert_w), {kExpertsUsed, 1});
    dump.write(qwen4::layer_name("ffn_moe_weights_sum", n), data(b.expert_w) + kExpertsUsed, {1});
    dump.write(qwen4::layer_name("ffn_moe_weights_sum_clamped", n),
               data(b.expert_w) + kExpertsUsed + 1, {1});
    dump.write(qwen4::layer_name("ffn_moe_weights_norm", n), data(b.expert_w) + kExpertsUsed + 2,
               {kExpertsUsed});
    dump.write(qwen4::layer_name("ffn_moe_gate", n), data(b.exp_gate), {kExpertsUsed, kExpertFf});
    dump.write(qwen4::layer_name("ffn_moe_up", n), data(b.exp_up), {kExpertsUsed, kExpertFf});
    dump.write(qwen4::layer_name("ffn_moe_swiglu", n), data(b.exp_swiglu),
               {kExpertsUsed, kExpertFf});
    dump.write(qwen4::layer_name("ffn_moe_down", n), data(b.exp_down), {kExpertsUsed, kEmbd});
    dump.write(qwen4::layer_name("ffn_moe_weighted", n), data(b.exp_weighted),
               {kExpertsUsed, kEmbd});
    dump.write(qwen4::layer_name("ffn_moe_out", n), data(b.moe_out), {kEmbd});
    dump.write(qwen4::layer_name("ffn_gate", n), data(b.sh_gate), {kShexpFf});
    dump.write(qwen4::layer_name("ffn_up", n), data(b.sh_up), {kShexpFf});
    dump.write(qwen4::layer_name("ffn_swiglu", n), data(b.sh_swiglu), {kShexpFf});
    dump.write(qwen4::layer_name("ffn_shexp", n), data(b.sh_out), {kEmbd});
    dump.write(qwen4::layer_name("shared_expert_gate", n), data(b.sh_inp), {1});
    dump.write(qwen4::layer_name("shared_expert_gate_sigmoid", n), data(b.sh_inp) + 1, {1});
    dump.write(qwen4::layer_name("ffn_shexp_gated", n), data(b.sh_gated), {kEmbd});
    dump.write(qwen4::layer_name("ffn_out", n), data(b.ffn_out), {kEmbd});
    dump.write(qwen4::layer_name("l_last", n), data(b.out), {kStreams, kEmbd});
}

// Writes a DeltaNet layer's 55 tensors under llama.cpp's names, repeats in its compute order.
// note(johnkimec): Dump counts repeats per name within a step. layer 1's PLE has its own
// conv_state_at, so dump PLE first and the window here becomes conv_state_at-1.1.
void dump_layer(qwen4::Dump &dump, const DeltaNetLayer &layer) {
    const int n = layer.n;
    dump_hc_mix(dump, n, layer.b.attn_mix);
    dump.write(qwen4::layer_name("linear_attn_qkvz", n), data(layer.db.qkvz), {kQkvz});
    dump.write(qwen4::layer_name("linear_attn_qkv_mixed", n), data(layer.db.qkvz), {kQkv});
    dump.write(qwen4::layer_name("z", n), data(layer.db.qkvz) + kQkv, {kInner});
    dump.write(qwen4::layer_name("beta_alpha", n), data(layer.db.ba), {kBetaAlpha});
    dump.write(qwen4::layer_name("beta", n), data(layer.db.ba), {kVHeads, 1});
    dump.write(qwen4::layer_name("alpha", n), data(layer.db.ba) + kVHeads, {kVHeads});
    dump.write(qwen4::layer_name("beta_sigmoid", n), data(layer.db.beta), {kVHeads, 1});
    dump.write(qwen4::layer_name("a_softplus", n), data(layer.db.a_softplus), {kVHeads});
    dump.write(qwen4::layer_name("gate", n), data(layer.db.gdn_gate), {kVHeads});
    dump.write(qwen4::layer_name("conv_state_at", n), layer.conv_state_at.data(),
               {kQkv, kConvState});
    dump.write(qwen4::layer_name("conv_output_raw", n), data(layer.db.conv_raw), {kQkv});
    dump.write(qwen4::layer_name("conv_output_silu", n), data(layer.db.conv_out), {kQkv});
    dump.write(qwen4::layer_name("q_conv", n), data(layer.db.conv_out), {kKHeads, kHeadDim});
    dump.write(qwen4::layer_name("k_conv", n), data(layer.db.conv_out) + kQ, {kKHeads, kHeadDim});
    dump.write(qwen4::layer_name("q_conv_predelta", n), data(layer.db.qk_norm),
               {kKHeads, kHeadDim});
    dump.write(qwen4::layer_name("k_conv_predelta", n), data(layer.db.qk_norm) + kQ,
               {kKHeads, kHeadDim});
    dump.write(qwen4::layer_name("v_conv_predelta", n), data(layer.db.conv_out) + kQk,
               {kVHeads, kHeadDim});
    dump.write(qwen4::layer_name("state_predelta", n), layer.state_predelta.data(),
               {kVHeads, kHeadDim, kHeadDim});
    dump.write(qwen4::layer_name("attn_output", n), data(layer.db.attn_out), {kVHeads, kHeadDim});
    dump.write(qwen4::layer_name("norm", n), data(layer.db.attn_norm), {kVHeads, kHeadDim});
    dump.write(qwen4::layer_name("final_output", n), data(layer.db.final_out), {kInner});
    dump.write(qwen4::layer_name("linear_attn_out", n), data(layer.b.block_out), {kEmbd});
    dump_layer_end(dump, n, layer.b);
    dump.write(qwen4::layer_name("new_state", n), data(layer.db.gdn_state),
               {kVHeads, kHeadDim, kHeadDim});
}

// Writes a QSA layer's 57 tensors.
// note(johnkimec): the repeats of norm are the attention blend, q, K, the pooled key, the indexer
// query, then the FFN blend. Metal runs the q and K norms before the indexer's, though
// build_layer_attn builds the indexer first.
void dump_layer(qwen4::Dump &dump, const QsaLayer &layer) {
    const auto write = [&](const char *name, MTL::Buffer *b,
                           std::initializer_list<std::int64_t> shape) {
        dump.write(qwen4::layer_name(name, layer.n), data(b), shape);
    };
    const QsaBuffers &b = layer.qb;
    dump_hc_mix(dump, layer.n, layer.b.attn_mix);
    write("indexer_k_raw", b.idx_raw, {kIdxDim});
    write("Qcur_full", b.q_full, {kQFull});
    write("Qcur_reshaped", b.q, {kQHeads, kAttnDim});
    write("Vcur", b.v, {kKv});
    write("Vcur", b.v, {kKvHeads, kAttnDim});
    write("Kcur", b.k, {kKv});
    write("norm", b.q_norm, {kQHeads, kAttnDim});
    write("Qcur_normed", b.q_normed, {kQHeads, kAttnDim});
    write("norm", b.k_norm, {kKvHeads, kAttnDim});
    write("Kcur_normed", b.k_normed, {kKvHeads, kAttnDim});
    write("Qcur", b.q_rope, {kQHeads, kAttnDim});
    write("Kcur", b.k_rope, {kKvHeads, kAttnDim});
    write("norm", b.idx_norm, {kIdxDim});
    write("indexer_pool_k_new", b.idx_new, {kIdxDim});
    write("norm", b.idx_q_norm, {kIdxHeads, kIdxDim});
    write("indexer_k", b.idx_k, {kIdxRows, 1, kIdxDim});
    write("indexer_q", b.idx_q, {kIdxHeads, kIdxDim});
    write("indexer_score", b.score, {kIdxRows});
    write("indexer_sel", b.mask, {kCells});
    write("kq_mask_qsa", b.mask, {kCells});
    write("attn_pregate", b.pregate, {kAttnOut});
    write("gate_reshaped", b.gate, {kAttnOut});
    write("gate_sigmoid", b.gate_sig, {kAttnOut});
    write("attn_gated", b.gated, {kAttnOut});
    write("attn_output", layer.b.block_out, {kEmbd});
    dump_layer_end(dump, layer.n, layer.b);
}

// The numbers in the JSON array under key, e.g. "prompt_tokens": [760, 6511, ...].
// note(johnkimec): just enough JSON for dump_llama's manifest, which holds flat integer arrays.
std::vector<std::uint32_t> int_array(const std::string &json, std::string_view key) {
    const std::size_t k = json.find("\"" + std::string(key) + "\"");
    const std::size_t open = k == std::string::npos ? k : json.find('[', k);
    const std::size_t close = open == std::string::npos ? open : json.find(']', open);
    if (close == std::string::npos) {
        throw std::runtime_error("manifest has no array " + std::string(key));
    }
    std::vector<std::uint32_t> out;
    std::uint64_t v = 0;
    bool in_number = false;
    for (std::size_t i = open + 1; i <= close; ++i) {
        const char c = json[i];
        if (c >= '0' && c <= '9') {
            v = (v * 10) + static_cast<std::uint64_t>(c - '0');
            in_number = true;
        } else if (in_number) {
            out.push_back(static_cast<std::uint32_t>(v));
            v = 0;
            in_number = false;
        }
    }
    return out;
}

// The token lists of a dump_llama run, from its manifest.
struct RefTokens {
    std::vector<std::uint32_t> prompt;
    std::vector<std::uint32_t> generated; // greedy
};

RefTokens read_tokens(const std::filesystem::path &manifest) {
    std::ifstream f(manifest);
    if (!f) {
        throw std::runtime_error("cannot read " + manifest.string());
    }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string json = ss.str();
    return RefTokens{int_array(json, "prompt_tokens"), int_array(json, "generated_tokens")};
}

// Prints the tokens the engine generated next to the reference's. next holds the greedy token after
// each step, and the last prompt token's is the first generated one. True if all match.
bool print_generated(const std::vector<std::uint32_t> &next, const RefTokens &ref) {
    std::size_t same = 0;
    std::printf("generated   engine  reference\n");
    for (std::size_t i = 0; i < ref.generated.size(); ++i) {
        const std::uint32_t mine = next.at(ref.prompt.size() - 1 + i);
        const bool ok = mine == ref.generated[i];
        same += ok ? 1 : 0;
        std::printf("%9zu %8u %10u%s\n", i, mine, ref.generated[i], ok ? "" : "  DIFFERS");
    }
    std::printf("%zu of %zu generated tokens match\n", same, ref.generated.size());
    return same == ref.generated.size();
}

// The command line.
struct Options {
    std::string model;
    std::filesystem::path refs;
    std::filesystem::path out;
    bool generate = false;
    bool ref_f16_inputs = false;
};

// nullopt if the arguments are wrong.
std::optional<Options> parse_options(std::span<char *const> args) {
    Options o;
    std::vector<std::string> paths;
    for (const std::string_view a : args.subspan(1)) {
        if (a == "--generate") {
            o.generate = true;
        } else if (a == "--ref-f16-inputs") {
            o.ref_f16_inputs = true;
        } else if (a.starts_with("--")) {
            return std::nullopt;
        } else {
            paths.emplace_back(a);
        }
    }
    // note(johnkimec): not both. the reference's values only fit the reference's own tokens.
    if (paths.size() != 3 || (o.generate && o.ref_f16_inputs)) {
        return std::nullopt;
    }
    o.model = paths[0];
    o.refs = paths[1];
    o.out = paths[2];
    return o;
}

int run_bringup(int argc, char **argv) {
    const std::optional<Options> opts =
        parse_options(std::span(argv, static_cast<std::size_t>(argc)));
    if (!opts) {
        std::fprintf(stderr, "usage: bringup model.gguf refs_dir out_dir"
                             " [--generate | --ref-f16-inputs]\n");
        return 2;
    }
    const bool generate = opts->generate;
    const RefTokens ref = read_tokens(opts->refs / "manifest.json");
    if (ref.prompt.empty() || (generate && ref.generated.empty())) {
        return qwen4::die("the manifest has no prompt or no generated tokens");
    }
    // The input token of every step: the prompt, then each generated token but the last, which no
    // step reads. When generating, tokens starts as the prompt and grows by the engine's own.
    std::vector<std::uint32_t> tokens = ref.prompt;
    const std::size_t n_steps =
        ref.prompt.size() + (ref.generated.empty() ? 0 : ref.generated.size() - 1);
    if (n_steps > kMaxTokens) {
        return qwen4::die("more tokens than the caches hold");
    }
    if (!generate) {
        tokens.insert(tokens.end(), ref.generated.begin(),
                      ref.generated.begin() + static_cast<std::ptrdiff_t>(n_steps - tokens.size()));
    }
    const File f = File::open(opts->model);
    if (f.get_string("general.architecture") != "qwen4exp" ||
        f.get_uint("qwen4exp.embedding_length") != kEmbd ||
        f.get_uint("qwen4exp.hyper_connection.count") != kStreams ||
        f.get_uint("qwen4exp.hyper_connection.low_rank") != kLowRank ||
        f.get_uint("qwen4exp.ssm.state_size") != kHeadDim ||
        f.get_uint("qwen4exp.ssm.group_count") != kKHeads ||
        f.get_uint("qwen4exp.ssm.time_step_rank") != kVHeads ||
        f.get_uint("qwen4exp.ssm.inner_size") != kInner ||
        f.get_uint("qwen4exp.ssm.conv_kernel") != kConvTaps ||
        f.get_uint("qwen4exp.expert_shared_feed_forward_length") != kShexpFf ||
        f.get_uint("qwen4exp.expert_feed_forward_length") != kExpertFf ||
        f.get_uint("qwen4exp.expert_count") != kExperts ||
        f.get_uint("qwen4exp.expert_used_count") != kExpertsUsed ||
        f.get_uint("qwen4exp.block_count") != kLayers ||
        f.get_uint("qwen4exp.attention.head_count") != kQHeads ||
        f.get_uint("qwen4exp.attention.head_count_kv") != kKvHeads ||
        f.get_uint("qwen4exp.attention.key_length") != kAttnDim ||
        f.get_uint("qwen4exp.attention.value_length") != kAttnDim ||
        f.get_uint("qwen4exp.rope.dimension_count") != kRopeDims ||
        f.get_uint("qwen4exp.attention.indexer.head_count") != kIdxHeads ||
        f.get_uint("qwen4exp.attention.indexer.key_length") != kIdxDim ||
        f.get_uint("qwen4exp.attention.indexer.top_k") != kIdxTopK ||
        f.get_uint("qwen4exp.ple.ngram_size") != kPleNgram ||
        f.get_uint("qwen4exp.ple.heads_per_ngram") != kPlePerNgram ||
        f.get_uint("qwen4exp.ple.conv_kernel") != kPleTaps ||
        f.get_uint("qwen4exp.embedding_length_per_layer_input") != kPleHeadDim) {
        return qwen4::die("not a qwen4exp model with the expected widths");
    }
    if (f.get_uints("qwen4exp.ple.layers") != std::vector<std::uint64_t>{kPleLayer}) {
        return qwen4::die("qwen4exp.ple.layers is not [1]");
    }
    // Only a QSA layer has a block size here.
    if (f.get_uints("qwen4exp.attention.compress_ratios") !=
        std::vector<std::uint64_t>{0, 0, 0, kIdxBlock}) {
        return qwen4::die("qwen4exp.attention.compress_ratios is not [0, 0, 0, 4]");
    }
    const std::optional<double> rope_base = f.get_float("qwen4exp.rope.freq_base");
    if (!rope_base) {
        return qwen4::die("no qwen4exp.rope.freq_base");
    }
    const std::optional<double> rms_eps = f.get_float("qwen4exp.attention.layer_norm_rms_epsilon");
    if (!rms_eps) {
        return qwen4::die("no qwen4exp.attention.layer_norm_rms_epsilon");
    }
    const Tensor *embd = f.find("token_embd.weight");
    if (embd == nullptr || embd->type != qwen4::gguf::Type::Q8_0 || embd->ne[0] != kEmbd) {
        return qwen4::die("token_embd.weight is not Q8_0 [2048, vocab]");
    }
    const std::uint64_t vocab = embd->ne[1];
    for (const std::uint32_t t : tokens) {
        if (t >= vocab) {
            return qwen4::die(("token " + std::to_string(t) + " is past the vocab").c_str());
        }
    }

    // The n-gram table, 67072 rows in the tiny model and 160003584 in the real one.
    const Tensor *ple_table = f.find("per_layer_token_embd.weight");
    if (ple_table == nullptr || ple_table->type != qwen4::gguf::Type::IQ4_NL ||
        ple_table->ne[0] != kPleHeadDim) {
        return qwen4::die("per_layer_token_embd.weight is not IQ4_NL [128, rows]");
    }
    const PleHash ple_hash = read_ple_hash(f, ple_table->ne[1]);

    // Layer 1's PLE. The norm weights and the conv hold the 4 streams end to end.
    using qwen4::gguf::Type;
    const Tensor &ple_key_w = need(f, "blk.1.ple_key.weight", Type::Q8_0, kPleEmbd, kHc);
    const Tensor &ple_value_w = need(f, "blk.1.ple_value.weight", Type::Q8_0, kPleEmbd, kEmbd);
    const Tensor &ple_norm_key_w = need(f, "blk.1.ple_norm_key.weight", Type::F32, kHc, 1);
    const Tensor &ple_norm_query_w = need(f, "blk.1.ple_norm_query.weight", Type::F32, kHc, 1);
    const Tensor &ple_norm_conv_w = need(f, "blk.1.ple_norm_conv.weight", Type::F32, kHc, 1);
    const Tensor &ple_conv_w = need(f, "blk.1.ple_conv1d.weight", Type::BF16, kPleTaps, kHc);
    // The final 4 -> 1 mix and the LM head.
    const Tensor &head_gamma = need(f, "output_hc_norm.weight", Type::F32, kHc, 1);
    const Tensor &head_down = need(f, "output_hc_down.weight", Type::BF16, kHc, kLowRank);
    const Tensor &head_up = need(f, "output_hc_up.weight", Type::BF16, kLowRank, kHc);
    const Tensor &output_w = need(f, "output.weight", Type::Q8_0, kEmbd, vocab);
    std::printf("%s: %llu-token vocab, %zu steps\n", f.path.c_str(),
                static_cast<unsigned long long>(vocab), n_steps);

    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    MTL::Device *device = MTL::CreateSystemDefaultDevice();
    if (device == nullptr) {
        return qwen4::die("no Metal device");
    }
    std::vector<MTL::ComputePipelineState *> pipelines; // all of them, to check and release
    const auto load = [&](const char *file, const char *kernel) {
        return pipelines.emplace_back(qwen4::make_pipeline(device, file, kernel));
    };
    const Pipelines p{
        .embed = load("embed.metal", "embed_q8_0"),
        .rms_norm = load("rms_norm.metal", "rms_norm"),
        .mul = load("elementwise.metal", "mul_f32"),
        .scale = load("elementwise.metal", "scale_f32"),
        .silu = load("elementwise.metal", "silu_f32"),
        .matvec = load("q8_0_matvec.metal", "q8_0_matvec_r1"),
        .hc_pre = load("hc.metal", "hc_pre_gated"),
        .bf16_matvec = load("bf16_matvec.metal", "bf16_matvec_r1"),
        .gdn_gates = load("deltanet.metal", "gdn_gates"),
        .gdn_conv = load("deltanet.metal", "gdn_conv"),
        .gdn_recurrent = load("deltanet.metal", "gdn_recurrent"),
        .gdn_out_gate = load("deltanet.metal", "gdn_out_gate"),
        .hc_post = load("hc.metal", "hc_post"),
        .swiglu = load("elementwise.metal", "swiglu_f32"),
        .f32_matvec = load("f32_matvec.metal", "f32_matvec"),
        .shexp_gate = load("ffn.metal", "shexp_gate"),
        .moe_router = load("ffn.metal", "moe_router"),
        .expert_matvec = load("q4k_matvec.metal", "q4k_matvec_id"),
        .moe_combine = load("ffn.metal", "moe_combine"),
        .ple_lookup = load("ple.metal", "ple_lookup"),
        .ple_gate_value = load("ple.metal", "ple_gate"),
        .ple_conv = load("ple.metal", "ple_conv"),
        .split_q_gate = load("qsa.metal", "split_q_gate"),
        .mul_head = load("qsa.metal", "mul_head"),
        .rope = load("qsa.metal", "rope"),
        .store_f16 = load("qsa.metal", "store_f16"),
        .indexer_pool = load("qsa.metal", "indexer_pool"),
        .indexer_gather = load("qsa.metal", "indexer_gather"),
        .indexer_score = load("qsa.metal", "indexer_score"),
        .indexer_mask = load("qsa.metal", "indexer_mask"),
        .qsa_attn = load("qsa.metal", "qsa_attn"),
        .attn_gate = load("qsa.metal", "attn_gate"),
        .matvec_r8 = load("q8_0_matvec.metal", "q8_0_matvec_r8"),
    };
    if (std::ranges::find(pipelines, nullptr) != pipelines.end()) {
        return 1;
    }
    MTL::CommandQueue *queue = device->newCommandQueue();
    std::vector<MTL::Buffer *> buffers; // all of them, to check and release
    MTL::Buffer *weights =
        buffers.emplace_back(qwen4::new_no_copy_buffer(device, f.map.data(), f.map.mapped_size()));
    const NewFloats floats = [&](std::uint32_t n) {
        return buffers.emplace_back(
            device->newBuffer(std::size_t{n} * sizeof(float), MTL::ResourceStorageModeShared));
    };
    MTL::Buffer *token = floats(1); // one uint32
    MTL::Buffer *x = floats(kEmbd);
    MTL::Buffer *streams = floats(kHc); // hc_init, layer 0's input
    DeltaNetLayer layer0 = make_deltanet_layer(f, 0, floats);
    MTL::Buffer *ple_row_ids = floats(kPleHeads); // uint32 row numbers
    MTL::Buffer *ple_embd = floats(kPleEmbd);
    MTL::Buffer *ple_key = floats(kHc);
    MTL::Buffer *ple_value = floats(kEmbd);
    MTL::Buffer *ple_key_norm = floats(kHc);
    MTL::Buffer *ple_query = floats(kHc); // the streams, normed
    MTL::Buffer *ple_gate = floats(kStreams);
    MTL::Buffer *ple_gated = floats(kHc);
    MTL::Buffer *ple_conv_in = floats(kHc); // the gated value, normed
    // note(johnkimec): PLE's own state kept between tokens, zero at the start like a layer's two.
    MTL::Buffer *ple_hist = floats(kHc * kPleHist);
    MTL::Buffer *ple_conv_out = floats(kHc);
    // note(johnkimec): the streams with PLE added, layer 1's input. its own buffer, since l_last-0
    // is dumped after the whole step has run.
    MTL::Buffer *ple_streams = floats(kHc);
    DeltaNetLayer layer1 = make_deltanet_layer(f, 1, floats);
    DeltaNetLayer layer2 = make_deltanet_layer(f, 2, floats);
    QsaLayer layer3 = make_qsa_layer(f, 3, floats);
    if (opts->ref_f16_inputs) {
        layer3.qb.f16 = f16_input_buffers(floats);
    }
    const HcMixBuffers head_mix = mix_buffers(floats); // norm, hc_norm, hc_gate, result_norm
    MTL::Buffer *logits = floats(static_cast<std::uint32_t>(vocab));
    if (std::ranges::find(buffers, nullptr) != buffers.end()) {
        return qwen4::die("buffer allocation failed");
    }

    const EmbedArgs embed_args{kEmbd, kStreams};
    const PleLookupArgs ple_lookup_args{kPleHeadDim};
    const auto eps = static_cast<float>(*rms_eps);
    const auto freq_base = static_cast<float>(*rope_base);
    const HcMixWeights head_mix_w{weights,        head_gamma.offset, head_down.offset,
                                  head_up.offset, p.bf16_matvec,     0};
    std::uint32_t pos = 0; // the current step's position
    const NormArgs stream_norm_args{kEmbd, eps};
    const EltArgs stream_mul_args{kHc, 0.0F};
    const PleGateArgs ple_gate_args{kEmbd, 1.0F / std::sqrt(static_cast<float>(kEmbd)), kPleMinAbs};
    const PleConvArgs ple_conv_args{kHc};
    // build_ple's grouped_norm: out = each stream of in RMS-normed on its own, times w.
    const auto encode_grouped_norm = [&](MTL::ComputeCommandEncoder *enc, const Tensor &w,
                                         MTL::Buffer *in, MTL::Buffer *out) {
        enc->setComputePipelineState(p.rms_norm);
        enc->setBuffer(in, 0, 0);
        enc->setBuffer(out, 0, 1);
        enc->setBytes(&stream_norm_args, sizeof(stream_norm_args), 2);
        enc->dispatchThreadgroups(MTL::Size(kStreams, 1, 1), MTL::Size(kNormThreads, 1, 1));
        enc->setComputePipelineState(p.mul);
        enc->setBuffer(out, 0, 0);
        enc->setBuffer(weights, w.offset, 1);
        enc->setBuffer(out, 0, 2);
        enc->setBytes(&stream_mul_args, sizeof(stream_mul_args), 3);
        dispatch_elementwise(enc, kHc);
    };
    const qwen4::Encode encode = [&](MTL::ComputeCommandEncoder *enc) {
        // Embedding: x, and the streams as 4 copies of it (hc_init).
        enc->setComputePipelineState(p.embed);
        enc->setBuffer(weights, embd->offset, 0);
        enc->setBuffer(token, 0, 1);
        enc->setBuffer(x, 0, 2);
        enc->setBuffer(streams, 0, 3);
        enc->setBytes(&embed_args, sizeof(embed_args), 4);
        enc->dispatchThreads(MTL::Size(kEmbd, 1, 1), MTL::Size(256, 1, 1));

        // ple_embd: the 16 rows picked by the n-gram hash. Layer 1 reads it.
        enc->setComputePipelineState(p.ple_lookup);
        enc->setBuffer(weights, ple_table->offset, 0);
        enc->setBuffer(ple_row_ids, 0, 1);
        enc->setBuffer(ple_embd, 0, 2);
        enc->setBytes(&ple_lookup_args, sizeof(ple_lookup_args), 3);
        dispatch_elementwise(enc, kPleEmbd);

        encode_layer(enc, p, weights, layer0, streams, eps);

        // Layer 1's PLE. The key (2048 -> 8192) and the value (2048 -> 2048) come from ple_embd,
        // the query is l_last-0 itself. Then ple_gate-1 and ple_gated_value-1.
        encode_matvec(enc, p.matvec, weights, ple_key_w.offset, ple_embd, ple_key, kPleEmbd, kHc);
        encode_matvec(enc, p.matvec, weights, ple_value_w.offset, ple_embd, ple_value, kPleEmbd,
                      kEmbd);
        encode_grouped_norm(enc, ple_norm_key_w, ple_key, ple_key_norm);
        encode_grouped_norm(enc, ple_norm_query_w, layer0.b.out, ple_query);
        enc->setComputePipelineState(p.ple_gate_value);
        enc->setBuffer(ple_key_norm, 0, 0);
        enc->setBuffer(ple_query, 0, 1);
        enc->setBuffer(ple_value, 0, 2);
        enc->setBuffer(ple_gate, 0, 3);
        enc->setBuffer(ple_gated, 0, 4);
        enc->setBytes(&ple_gate_args, sizeof(ple_gate_args), 5);
        enc->dispatchThreadgroups(MTL::Size(kStreams, 1, 1), MTL::Size(kNormThreads, 1, 1));

        // ple_conv_out-1 from the normed gated value and PLE's own history, which moves on by
        // one. Then l_last-0 + (ple_gated_value-1 + ple_conv_out-1), the input of layer 1's blend.
        encode_grouped_norm(enc, ple_norm_conv_w, ple_gated, ple_conv_in);
        enc->setComputePipelineState(p.ple_conv);
        enc->setBuffer(ple_conv_in, 0, 0);
        enc->setBuffer(weights, ple_conv_w.offset, 1);
        enc->setBuffer(ple_hist, 0, 2);
        enc->setBuffer(layer0.b.out, 0, 3);
        enc->setBuffer(ple_gated, 0, 4);
        enc->setBuffer(ple_conv_out, 0, 5);
        enc->setBuffer(ple_streams, 0, 6);
        enc->setBytes(&ple_conv_args, sizeof(ple_conv_args), 7);
        dispatch_elementwise(enc, kHc);

        encode_layer(enc, p, weights, layer1, ple_streams, eps);
        encode_layer(enc, p, weights, layer2, layer1.b.out, eps);
        encode_layer(enc, p, weights, layer3, layer2.b.out,
                     {.eps = eps, .freq_base = freq_base, .pos = pos});

        // The output norm is the same blend without inject rows. Then the LM head, a vocab-long
        // matvec.
        encode_hc_mix(enc, p, head_mix_w, layer3.b.out, head_mix, eps);
        encode_matvec<8>(enc, p.matvec_r8, weights, output_w.offset, head_mix.mixed, logits, kEmbd,
                         static_cast<std::uint32_t>(vocab));
    };

    qwen4::Dump dump(opts->out);
    std::vector<float> ple_state_at(std::size_t{kHc} * kPleHist);
    std::vector<std::uint32_t> next; // the greedy token after each step
    for (std::size_t step = 0; step < n_steps; ++step) {
        pos = static_cast<std::uint32_t>(step);
        if (step == tokens.size()) {
            tokens.push_back(next.back()); // only when generating
        }
        std::memcpy(token->contents(), &tokens[step], sizeof(std::uint32_t));
        // note(johnkimec): hashed on the CPU as llama.cpp does. it needs only the token ids, which
        // the CPU has before the step starts.
        const auto rows = ple_rows(ple_hash, std::span(tokens).first(step + 1));
        std::memcpy(ple_row_ids->contents(), rows.data(), sizeof(rows));
        // The states before this token, for the dump.
        copy_states(layer0);
        copy_states(layer1);
        copy_states(layer2);
        std::memcpy(ple_state_at.data(), ple_hist->contents(), ple_state_at.size() * sizeof(float));
        if (opts->ref_f16_inputs) {
            load_f16_inputs(opts->refs / qwen4::step_name(static_cast<int>(step)), layer3.n,
                            layer3.qb.f16);
        }
        if (qwen4::run(queue, encode) < 0) {
            return 1;
        }
        dump.step(static_cast<int>(step));
        dump.write("model.input_embed", data(x), {kEmbd});
        dump.write("ple_embd", data(ple_embd), {kPleEmbd});
        dump.write("hc_init", data(streams), {kStreams, kEmbd});
        dump_layer(dump, layer0);
        dump.write(qwen4::layer_name("ple_gate", kPleLayer), data(ple_gate), {kStreams, 1});
        dump.write(qwen4::layer_name("ple_gated_value", kPleLayer), data(ple_gated),
                   {kStreams, kEmbd});
        // note(johnkimec): PLE's history is the first conv_state_at of layer 1. the DeltaNet window
        // comes after it, as conv_state_at-1.1.
        dump.write(qwen4::layer_name("conv_state_at", kPleLayer), ple_state_at.data(),
                   {kHc, kPleHist});
        dump.write(qwen4::layer_name("ple_conv_out", kPleLayer), data(ple_conv_out),
                   {kStreams, kEmbd});
        dump_layer(dump, layer1);
        dump_layer(dump, layer2);
        dump_layer(dump, layer3);
        dump.write("h_nextn", data(layer3.b.out), {kHc});
        dump.write("norm", data(head_mix.norm), {kStreams, kEmbd});
        dump.write("hc_norm", data(head_mix.hc_norm), {kHc});
        dump.write("hc_gate", data(head_mix.gate), {kHc});
        dump.write("result_norm", data(head_mix.mixed), {kEmbd});
        const auto n_vocab = static_cast<std::int64_t>(vocab);
        dump.write("result_output", data(logits), {n_vocab});
        dump.write("logits", data(logits), {n_vocab});

        // The first of the largest logits, as dump_llama picks it.
        const std::span<const float> row(data(logits), vocab);
        next.push_back(static_cast<std::uint32_t>(std::ranges::max_element(row) - row.begin()));
    }
    std::printf("wrote %zu steps to %s\nnext tokens:", n_steps, opts->out.c_str());
    for (const std::uint32_t t : next) {
        std::printf(" %u", t);
    }
    std::printf("\n");
    const bool same = !generate || print_generated(next, ref);

    for (MTL::Buffer *b : buffers) {
        b->release();
    }
    queue->release();
    for (MTL::ComputePipelineState *pso : pipelines) {
        pso->release();
    }
    device->release();
    pool->release();
    return same ? 0 : 1;
}

} // namespace

// note(johnkimec): File::open and the dump writer throw on bad files, and main must not.
int main(int argc, char **argv) {
    try {
        return run_bringup(argc, argv);
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
