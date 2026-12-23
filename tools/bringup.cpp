// bringup: the engine as it is being built. Compares its greedy tokens with
// llama.cpp's, and can dump every tensor it computes for reference/compare_dump.py.
//
//   build/release/bin/bringup models/tiny/tiny-Q4_K_M.gguf refs/tiny-metal out/tiny
//   uv run python reference/compare_dump.py out/tiny refs/tiny-metal
//   build/release/bin/bringup model.gguf refs_dir out_dir --generate
//   build/release/bin/bringup model.gguf refs_dir out_dir --ref-f16-inputs
// make tiny-check runs the last two on the tiny model, make real-check the real model.
//   build/release/bin/bringup model.gguf refs_dir out_dir --generate --profile
//
// Feeds the same input tokens as the reference (the prompt, then the generated tokens, from
// refs/tiny-metal/manifest.json), one per step. With --generate only the prompt is fed, then the
// engine's own greedy tokens, which must equal the reference's. The prompt is then read in batches,
// which dump no tensors but the logits after the prompt. --no-batch reads it one token at a time.
//
// The QSA layer rounds six tensors to f16, as the reference does. With --ref-f16-inputs the
// reference's own values are rounded instead of the engine's, so an input error of 1e-6 cannot
// become a different f16 value. The engine's six are still dumped.
//
// Runs the tiny model (4 layers, 16 experts) or the real one (40 layers, 256 experts, 3 shards,
// given by the first). Layer count and types and the expert count come from the GGUF. Dumps all
// layers of the tiny model and none of the real one, or the ones in --dump-layers=0,3.
//
// The steps are the embedding, the n-gram embedding (build_inp_ple in llama.cpp's
// src/models/qwen4exp.cpp), the layers, the final mix and the LM head. A layer is the attention
// blend (build_hc_mix), its block, hc_combine into the streams, the FFN blend (build_hc_mix again),
// the MoE FFN (build_layer_ffn) and its hc_combine. The block is DeltaNet (build_layer_attn_linear)
// in 3 of 4 layers and QSA (build_layer_attn) in the 4th. Layer 1 starts with PLE (build_ple),
// which adds to its input streams. All in one command buffer per step.

#include "dump.h"
#include "encoder.h"
#include "gguf.h"
#include "metal_util.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <variant>
#include <vector>

namespace {

using qwen4::Encoder;
using qwen4::gguf::File;
using qwen4::gguf::Model;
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
constexpr std::uint32_t kShexpFf = 512;    // qwen4exp.expert_shared_feed_forward_length
constexpr std::uint32_t kMaxExperts = 256; // moe_router's limit, qwen4exp.expert_count is 16 or 256
constexpr std::uint32_t kExpertFf = 512;   // qwen4exp.expert_feed_forward_length
constexpr std::uint32_t kExpertsUsed = 8;  // qwen4exp.expert_used_count
// note(johnkimec): qwen4exp never sets expert_weights_norm_eps or expert_weights_scale, so
// build_moe_ffn (src/llama-graph.cpp) clamps the chosen weights' sum to the smallest normal f16 and
// does not scale them.
constexpr float kMinWeightSum = 6.103515625e-5F;

// The QSA layers (attention with a sparse indexer), one after every 3 DeltaNet layers.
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
// Rows of the caches, one per token.
constexpr std::uint32_t kCells = 2048;
constexpr std::size_t kMaxTokens = kCells - 1;
// A step only looks at the rows in use, in steps of 256 cells and 64 blocks. These are the lengths
// of llama.cpp's mask and block list, and of the dumps.
// note(johnkimec): get_n_kv in llama-kv-cache.cpp, and kpool_pad in llama-memory-hybrid-idx.cpp,
// which always leaves one block row unused.
constexpr std::uint32_t kCellStep = 256;
constexpr std::uint32_t kBlockStep = 64;
constexpr std::uint32_t round_up(std::uint32_t n, std::uint32_t step) {
    return (n + step - 1) / step * step;
}
constexpr std::uint32_t active_cells(std::uint32_t n_tokens) {
    return round_up(n_tokens, kCellStep);
}
constexpr std::uint32_t active_blocks(std::uint32_t n_tokens) {
    return round_up((n_tokens / kIdxBlock) + 1, kBlockStep);
}
constexpr std::uint32_t kIdxRows = active_blocks(kMaxTokens); // 512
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

// With --generate the prompt is read in batches of this many tokens. What is left goes in one
// smaller batch, or one token at a time if it is less than kBatchMin.
//
// note(johnkimec): more tokens share more experts. an expert used in a batch has 11.7 choices on
// average with 256 tokens and 19.1 with 512, on a prompt of 1048 tokens.
constexpr std::uint32_t kBatch = 512;
constexpr std::uint32_t kBatchStep = 32; // tokens per matmul threadgroup
// note(johnkimec): a batch of 4 takes as long as 4 tokens one at a time, about 100 ms as the first
// of a prompt, and one of 5 or more is faster.
constexpr std::uint32_t kBatchMin = 5;
constexpr std::uint32_t kMaxTile = 32; // most choices of one expert in a tile, see q4k_matvec.metal
// note(johnkimec): only the last batch of a prompt is smaller. so every batch starts at a multiple
// of kBatch, where an indexer block and a step of cells start. all its tokens get the active cells
// of its last one. for the earlier tokens the cells after their own add nothing, see
// qsa_attn_batch.
static_assert(kBatch % kCellStep == 0 && kCells % kBatch == 0);
static_assert(kBatch % kBatchStep == 0 && kBatch % kIdxBlock == 0);

constexpr std::size_t kDumpAllLayers = 4; // the tiny model's, dumped if not told otherwise

constexpr std::uint32_t kNormThreads = 256; // per stream, 8 numbers each
constexpr std::uint32_t kEltThreads = 256;
constexpr std::uint32_t kSimdGroups = 4; // per matvec threadgroup
constexpr std::uint32_t kSimdWidth = 32;
constexpr std::uint32_t kMatmulGroups = 8; // SIMD groups per matmul threadgroup
constexpr std::uint32_t kGdnRows = 8;      // state rows per SIMD group, gdn_recurrent_batch
static_assert(kHeadDim % kGdnRows == 0);
constexpr std::uint32_t kWideStep = 64;    // rows and tokens per matmul_wide threadgroup
constexpr std::uint32_t kWideRows = 2048;  // fewest rows it is used for
constexpr std::uint32_t kWideTokens = 128; // fewest tokens it is used for
static_assert(kBatch % kWideStep == 0);
constexpr std::uint32_t kOneSumCols = 512; // most columns matmul_wide sums in one go
constexpr std::uint32_t kAttnTokens = 4;   // tokens per SIMD group in qsa_attn_batch
static_assert(kBatch % kAttnTokens == 0);
static_assert(kQHeads / kKvHeads * kAttnTokens == kSimdWidth);
constexpr std::uint32_t kTileRows = 64; // rows of an expert per threadgroup, q4k_experts_batch
static_assert(kExpertFf % kTileRows == 0 && kEmbd % kTileRows == 0);
constexpr std::uint32_t kExpertRows = 2; // rows of an expert per set, R in q4k_matvec_id
constexpr std::uint32_t kAttnChunk = 32; // cells per SIMD group in qsa_attn
// Floats one of them leaves for qsa_attn_merge, a head's weighted sum of v, then its max and sum.
constexpr std::uint32_t kAttnPart = kAttnDim + 4;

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

// Same layout as HcMixArgs in hc.metal.
struct HcMixArgs {
    std::uint32_t n_embd;
    std::uint32_t n_streams;
    std::uint32_t n_low;
    std::uint32_t n_down;
    float eps;
};

// Same layout as GateArgs in deltanet.metal.
struct GateArgs {
    std::uint32_t n_heads;
};

// Same layout as ConvArgs in deltanet.metal.
struct ConvArgs {
    std::uint32_t n_qk;
    std::uint32_t head_dim;
    float eps;
    float s;
};

// Same layout as RecurrentArgs in deltanet.metal.
struct RecurrentArgs {
    std::uint32_t n_heads;
    std::uint32_t n_k_heads;
    float scale;
};

// Same layout as OutGateArgs in deltanet.metal.
struct OutGateArgs {
    std::uint32_t head_dim;
    float eps;
};

// Same layout as PickArgs in next.metal.
struct PickArgs {
    std::uint32_t n_logits;
    std::uint32_t n_blocks;
    std::uint32_t step;
};

// Same layout as RouterArgs in ffn.metal.
struct RouterArgs {
    std::uint32_t n_expert;
    std::uint32_t n_used;
    float min_sum;
};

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

// Same layout as ConvBatchArgs in deltanet.metal.
struct ConvBatchArgs {
    std::uint32_t n_tokens;
    std::uint32_t n_channels;
    std::uint32_t n_qk;
    std::uint32_t x_stride;
};

// Same layout as RecurrentBatchArgs in deltanet.metal.
struct RecurrentBatchArgs {
    std::uint32_t n_tokens;
    std::uint32_t n_heads;
    std::uint32_t n_k_heads;
    float scale;
};

// Same layout as PleConvBatchArgs in ple.metal.
struct PleConvBatchArgs {
    std::uint32_t n_tokens;
    std::uint32_t n_channels;
};

// Same layout as OutGateBatchArgs in deltanet.metal.
struct OutGateBatchArgs {
    std::uint32_t n;
    std::uint32_t head_dim;
    std::uint32_t z_stride;
};

// Same layout as NormMulArgs in rms_norm.metal.
struct NormMulArgs {
    std::uint32_t n;
    float eps;
    std::uint32_t n_w;
};
// Same layout as TileArgs in ffn.metal.
struct TileArgs {
    std::uint32_t n_experts;
    std::uint32_t max_tile;
    std::uint32_t stride;
};

// Same layout as ExpertBatchArgs in q4k_matvec.metal.
struct ExpertBatchArgs {
    std::uint32_t n_in;
    std::uint32_t n_rows;
    std::uint32_t x_share;
    std::uint32_t expert_bytes;
};

// Same layout as RopeBatchArgs in qsa.metal.
struct RopeBatchArgs {
    std::uint32_t n;
    std::uint32_t head_dim;
    std::uint32_t n_rot;
    float freq_base;
    std::uint32_t pos;
    std::uint32_t pos_step;
};

// Same layout as IndexerBatchArgs in qsa.metal.
struct IndexerBatchArgs {
    std::uint32_t dim;
    std::uint32_t block;
    std::uint32_t pos;
};

// The constants of the PLE n-gram hash, from the GGUF's qwen4exp.ple keys. Head h owns vocab[h]
// rows of per_layer_token_embd, starting at row offset[h]. Same layout as PleHash in next.metal.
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
const Tensor &need(const Model &f, const std::string &name, qwen4::gguf::Type type,
                   std::uint64_t in, std::uint64_t out, std::uint64_t mats = 1) {
    const Tensor *t = f.find(name);
    if (t == nullptr || t->type != type || t->ne[0] != in || t->ne[1] != out || t->ne[2] != mats) {
        throw std::runtime_error(name + " is not " + std::string(qwen4::gguf::type_name(type)) +
                                 " [" + std::to_string(in) + ", " + std::to_string(out) + ", " +
                                 std::to_string(mats) + "]");
    }
    return *t;
}

// The weights on the GPU, one no-copy buffer per shard.
struct Weights {
    std::vector<MTL::Buffer *> shards;

    // Binds tensor t at its place in its shard.
    void bind(Encoder &enc, const Tensor &t, NS::UInteger index) const {
        enc.setBuffer(shards.at(t.shard), t.offset, index);
    }
};

// One thread per number, for the element-wise kernels. Buffers and args are set by the caller.
void dispatch_elementwise(Encoder &enc, std::uint32_t n) {
    enc.dispatchThreads(MTL::Size(n, 1, 1), MTL::Size(std::min(n, kEltThreads), 1, 1));
}

// y = W x with a matvec kernel (q8_0, bf16 or f32), W the tensor w (n_in in, n_rows out). R is the
// rows per SIMD group the kernel was built for.
// note(johnkimec): R = 1 but for the LM head. measured in the engine on the real model, R = 4 and 8
// save at most 0.06 ms per token on any of the other matrices (2 to 27 MB), and are up to 5 times
// slower on the wide flat ones (8192 in, 260 out).
template <std::uint32_t R = 1>
void encode_matvec(Encoder &enc, MTL::ComputePipelineState *pso, const Weights &weights,
                   const Tensor &w, MTL::Buffer *x, MTL::Buffer *y, std::uint32_t n_in,
                   std::uint32_t n_rows) {
    const MatvecArgs args{n_in, n_rows};
    enc.setComputePipelineState(pso);
    weights.bind(enc, w, 0);
    enc.setBuffer(x, 0, 1);
    enc.setBuffer(y, 0, 2);
    enc.setBytes(&args, sizeof(args), 3);
    const std::uint32_t rows_per_group = kSimdGroups * R;
    const std::uint32_t groups = (n_rows + rows_per_group - 1) / rows_per_group;
    enc.dispatchThreadgroups(MTL::Size(groups, 1, 1),
                             MTL::Size(NS::UInteger{kSimdGroups} * kSimdWidth, 1, 1));
}

// The weights of one build_hc_mix. down_inject holds 256 low-rank down rows, then n_inject inject
// rows (one per stream, none in the final mix). Both matrices are Q8_0 or both are BF16.
struct HcMixWeights {
    const Weights &weights;
    const Tensor &gamma;
    const Tensor &down_inject;
    const Tensor &up;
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
    MTL::ComputePipelineState *matvec;
    MTL::ComputePipelineState *hc_norm;
    MTL::ComputePipelineState *hc_down_q8_0;
    MTL::ComputePipelineState *hc_down_bf16;
    MTL::ComputePipelineState *hc_up_mix_q8_0;
    MTL::ComputePipelineState *hc_up_mix_bf16;
    MTL::ComputePipelineState *bf16_matvec;
    MTL::ComputePipelineState *gdn_gates;
    MTL::ComputePipelineState *gdn_conv_norm;
    MTL::ComputePipelineState *gdn_recurrent;
    MTL::ComputePipelineState *gdn_norm_gate;
    MTL::ComputePipelineState *hc_post;
    MTL::ComputePipelineState *hc_post_norm;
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
    MTL::ComputePipelineState *qsa_attn_merge;
    MTL::ComputePipelineState *attn_gate;
    MTL::ComputePipelineState *matvec_r8;
    MTL::ComputePipelineState *block_top_two;
    MTL::ComputePipelineState *pick_next;
    // For batches of the prompt.
    MTL::ComputePipelineState *rms_norm_mul_1;
    MTL::ComputePipelineState *rms_norm_mul_8;
    MTL::ComputePipelineState *matmul_q8_0;
    MTL::ComputePipelineState *matmul_bf16;
    MTL::ComputePipelineState *matmul_f32;
    MTL::ComputePipelineState *matmul_q8_0_wide;
    MTL::ComputePipelineState *matmul_bf16_wide;
    MTL::ComputePipelineState *matmul_q8_0_wide_one_sum;
    MTL::ComputePipelineState *matmul_bf16_wide_one_sum;
    MTL::ComputePipelineState *embed_batch;
    MTL::ComputePipelineState *hc_low_batch;
    MTL::ComputePipelineState *hc_mix_batch;
    MTL::ComputePipelineState *hc_post_batch;
    MTL::ComputePipelineState *gdn_gates_batch;
    MTL::ComputePipelineState *gdn_conv_batch;
    MTL::ComputePipelineState *gdn_recurrent_batch;
    MTL::ComputePipelineState *gdn_out_gate_batch;
    MTL::ComputePipelineState *shexp_gate_batch;
    MTL::ComputePipelineState *moe_router_batch;
    MTL::ComputePipelineState *expert_order;
    MTL::ComputePipelineState *expert_tiles;
    MTL::ComputePipelineState *experts_batch;
    MTL::ComputePipelineState *moe_combine_batch;
    MTL::ComputePipelineState *ple_gate_batch;
    MTL::ComputePipelineState *ple_conv_batch;
    MTL::ComputePipelineState *rope_batch;
    MTL::ComputePipelineState *indexer_store_batch;
    MTL::ComputePipelineState *indexer_pool_batch;
    MTL::ComputePipelineState *indexer_store_pool_batch;
    MTL::ComputePipelineState *qsa_attn_batch;
};

// build_hc_mix: the 4 residual streams in, the block's input (mixed) and the inject weights out.
// streams is nullptr if the step before has left b.norm and b.hc_norm (encode_hc_post).
void encode_hc_mix(Encoder &enc, const Pipelines &p, const HcMixWeights &w, MTL::Buffer *streams,
                   const HcMixBuffers &b, float eps) {
    const HcMixArgs args{kEmbd, kStreams, kLowRank, kLowRank + w.n_inject, eps};
    const auto groups = [](std::uint32_t rows) {
        return MTL::Size((rows + kSimdGroups - 1) / kSimdGroups, 1, 1);
    };
    const MTL::Size per_group(NS::UInteger{kSimdGroups} * kSimdWidth, 1, 1);

    enc.group("blends");
    // norm, each stream normalised on its own, and hc_norm, times each stream's gamma. One
    // 8192-number vector from here.
    if (streams != nullptr) {
        enc.setComputePipelineState(p.hc_norm);
        enc.setBuffer(streams, 0, 0);
        w.weights.bind(enc, w.gamma, 1);
        enc.setBuffer(b.norm, 0, 2);
        enc.setBuffer(b.hc_norm, 0, 3);
        enc.setBytes(&args, sizeof(args), 4);
        enc.dispatchThreadgroups(MTL::Size(kStreams, 1, 1), MTL::Size(kNormThreads, 1, 1));
    }

    // lo (rows 0 to 255) and hc_inject (rows 256 to 259), all times 1/4, and silu(lo).
    const bool q8_0 = w.up.type == qwen4::gguf::Type::Q8_0;
    enc.setComputePipelineState(q8_0 ? p.hc_down_q8_0 : p.hc_down_bf16);
    w.weights.bind(enc, w.down_inject, 0);
    enc.setBuffer(b.hc_norm, 0, 1);
    enc.setBuffer(b.lo_inject, 0, 2);
    enc.setBuffer(b.lo, 0, 3);
    enc.setBytes(&args, sizeof(args), 4);
    enc.dispatchThreadgroups(groups(args.n_down), per_group);

    // hc_gate, back up to 8192, and hc_mixed, each stream times sigmoid(its gate), then the mean
    // of the streams.
    enc.setComputePipelineState(q8_0 ? p.hc_up_mix_q8_0 : p.hc_up_mix_bf16);
    w.weights.bind(enc, w.up, 0);
    enc.setBuffer(b.lo, 0, 1);
    enc.setBuffer(b.hc_norm, 0, 2);
    enc.setBuffer(b.gate, 0, 3);
    enc.setBuffer(b.mixed, 0, 4);
    enc.setBytes(&args, sizeof(args), 5);
    enc.dispatchThreadgroups(groups(kEmbd), per_group);
}

// The blend that reads the streams next, whose norm encode_hc_post does along with its own step.
struct NextBlend {
    const Tensor *gamma;
    const HcMixBuffers *mix;
};

// The streams a layer reads, and what the steps around it do for each other.
struct LayerLinks {
    MTL::Buffer *in = nullptr; // the 4 streams (8192 floats), only read
    bool normed = false;       // the layer before did the attention blend's norm
    // The blend after this layer, if nothing changes the streams first.
    std::optional<NextBlend> next;
};

// build_hc_combine: the block's output added into each stream, weighted by the 4 inject numbers of
// the blend mix that fed the block. From in to out, and on to the norm of the next blend.
void encode_hc_post(Encoder &enc, const Pipelines &p, const Weights &weights, MTL::Buffer *in,
                    MTL::Buffer *block, const HcMixBuffers &mix, MTL::Buffer *out,
                    const std::optional<NextBlend> &next, float eps) {
    enc.group("blends");
    enc.setComputePipelineState(next ? p.hc_post_norm : p.hc_post);
    enc.setBuffer(in, 0, 0);
    enc.setBuffer(block, 0, 1);
    enc.setBuffer(mix.lo_inject, std::size_t{kLowRank} * sizeof(float), 2);
    if (!next) {
        const HcArgs args{kEmbd, kStreams};
        enc.setBuffer(out, 0, 3);
        enc.setBytes(&args, sizeof(args), 4);
        dispatch_elementwise(enc, kHc);
        return;
    }
    const HcMixArgs args{kEmbd, kStreams, kLowRank, 0, eps}; // n_low and n_down are not used
    weights.bind(enc, *next->gamma, 3);
    enc.setBuffer(out, 0, 4);
    enc.setBuffer(next->mix->norm, 0, 5);
    enc.setBuffer(next->mix->hc_norm, 0, 6);
    enc.setBytes(&args, sizeof(args), 7);
    enc.dispatchThreadgroups(MTL::Size(kStreams, 1, 1), MTL::Size(kNormThreads, 1, 1));
}

// The weights every layer has (both blends and the MoE FFN), looked up as blk.N.*. They point into
// the Model.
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
const Tensor *layer_tensor(const Model &f, int n, const char *name, qwen4::gguf::Type type,
                           std::uint64_t in, std::uint64_t out, std::uint64_t mats = 1) {
    return &need(f, "blk." + std::to_string(n) + "." + name, type, in, out, mats);
}

// Looks up layer n's weights. Throws if one is missing or has the wrong type or shape.
LayerWeights layer_weights(const Model &f, int n) {
    const std::uint64_t n_experts = f.meta().get_uint("qwen4exp.expert_count").value_or(0);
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
        .router = get("ffn_gate_inp.weight", Type::F32, kEmbd, n_experts),
        .exp_gate = get("ffn_gate_exps.weight", Type::Q4_K, kEmbd, kExpertFf, n_experts),
        .exp_up = get("ffn_up_exps.weight", Type::Q4_K, kEmbd, kExpertFf, n_experts),
        .exp_down = get("ffn_down_exps.weight", Type::Q4_K, kExpertFf, kEmbd, n_experts),
    };
}

DeltaNetWeights deltanet_weights(const Model &f, int n) {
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

QsaWeights qsa_weights(const Model &f, int n) {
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
    MTL::Buffer *idx_k;      // indexer_k, up to 512 x 128
    MTL::Buffer *idx_q_raw;
    MTL::Buffer *idx_q_norm; // norm.4
    MTL::Buffer *idx_q_normed;
    MTL::Buffer *idx_q;      // indexer_q
    MTL::Buffer *score;      // indexer_score
    MTL::Buffer *mask;       // indexer_sel and kq_mask_qsa
    MTL::Buffer *attn_parts; // what qsa_attn leaves for qsa_attn_merge
    MTL::Buffer *pregate;    // attn_pregate
    MTL::Buffer *gate_sig;   // gate_sigmoid
    MTL::Buffer *gated;      // attn_gated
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
        .attn_parts = floats(kQHeads * (kCells / kAttnChunk) * kAttnPart),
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

DeltaNetLayer make_deltanet_layer(const Model &f, int n, std::uint32_t n_experts,
                                  const NewFloats &floats) {
    return DeltaNetLayer{
        .n = n,
        .w = layer_weights(f, n),
        .b = layer_buffers(floats, n_experts),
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

QsaLayer make_qsa_layer(const Model &f, int n, std::uint32_t n_experts, const NewFloats &floats) {
    return QsaLayer{
        .n = n,
        .w = layer_weights(f, n),
        .b = layer_buffers(floats, n_experts),
        .qw = qsa_weights(f, n),
        .qb = qsa_buffers(floats),
    };
}

using Layer = std::variant<DeltaNetLayer, QsaLayer>;

// PLE, at the start of layer 1. The norm weights and the conv hold the 4 streams end to end.
struct Ple {
    // The n-gram table, 67072 rows in the tiny model and 160003584 in the real one.
    const Tensor &table;
    const Tensor &key_w;
    const Tensor &value_w;
    const Tensor &norm_key_w;
    const Tensor &norm_query_w;
    const Tensor &norm_conv_w;
    const Tensor &conv_w;
    MTL::Buffer *row_ids; // uint32 row numbers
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
    std::vector<float> hist_at; // hist before the current token, for the dump
};

Ple make_ple(const Model &f, const NewFloats &floats) {
    using qwen4::gguf::Type;
    const Tensor *table = f.find("per_layer_token_embd.weight");
    if (table == nullptr || table->type != Type::IQ4_NL || table->ne[0] != kPleHeadDim) {
        throw std::runtime_error("per_layer_token_embd.weight is not IQ4_NL [128, rows]");
    }
    const auto get = [&](const char *name, Type type, std::uint64_t in,
                         std::uint64_t out) -> const Tensor & {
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
        .hist_at = std::vector<float>(std::size_t{kHc} * kPleHist),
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
void encode_experts(Encoder &enc, const Pipelines &p, const Weights &weights, const Tensor &w,
                    MTL::Buffer *ids, MTL::Buffer *in, MTL::Buffer *out, std::uint32_t x_stride) {
    const ExpertArgs args{static_cast<std::uint32_t>(w.ne[0]), static_cast<std::uint32_t>(w.ne[1]),
                          x_stride, static_cast<std::uint32_t>(w.nbytes / w.ne[2])};
    // note(johnkimec): a lane takes 64 weights, so a 512-wide row fills only 8 of the 32 lanes and
    // the kernel puts 4 sets of rows side by side.
    const std::uint32_t lanes = std::min(args.n_in / 64, kSimdWidth);
    const std::uint32_t rows_per_group = kSimdGroups * (kSimdWidth / lanes) * kExpertRows;
    enc.setComputePipelineState(p.expert_matvec);
    weights.bind(enc, w, 0);
    enc.setBuffer(in, 0, 1);
    enc.setBuffer(out, 0, 2);
    enc.setBuffer(ids, 0, 3);
    enc.setBytes(&args, sizeof(args), 4);
    enc.dispatchThreadgroups(
        MTL::Size((args.n_rows + rows_per_group - 1) / rows_per_group, kExpertsUsed, 1),
        MTL::Size(NS::UInteger{kSimdGroups} * kSimdWidth, 1, 1));
}

// The start of every layer: the attention blend, norm-N to hc_mixed-N. The block reads
// b.attn_mix.mixed and writes b.block_out. The comments name the tensors for layer N, with .1 and
// .2 for repeats in the layer.
void encode_attn_blend(Encoder &enc, const Pipelines &p, const Weights &weights,
                       const LayerWeights &w, const LayerBuffers &b, const LayerLinks &links,
                       float eps) {
    const HcMixWeights attn_mix_w{weights, *w.attn_gamma, *w.attn_down_inject, *w.attn_up};
    encode_hc_mix(enc, p, attn_mix_w, links.normed ? nullptr : links.in, b.attn_mix, eps);
}

// The DeltaNet block (build_layer_attn_linear), from layer.attn_mix.mixed to layer.block_out.
void encode_deltanet(Encoder &enc, const Pipelines &p, const Weights &weights,
                     const DeltaNetWeights &w, const DeltaNetBuffers &b, const LayerBuffers &layer,
                     float eps) {
    MTL::Buffer *x = layer.attn_mix.mixed;
    MTL::Buffer *y = layer.block_out;
    const GateArgs gate_args{kVHeads};
    // note(johnkimec): llama.cpp's L2 norm is rms_norm with eps / 128 then times 1 / sqrt(128)
    // (build_gdn_l2_norm in src/models/models.h), which is x / sqrt(sum(x^2) + eps).
    const ConvArgs conv_args{kQk, kHeadDim, eps / static_cast<float>(kHeadDim),
                             1.0F / std::sqrt(static_cast<float>(kHeadDim))};
    const RecurrentArgs recurrent_args{kVHeads, kKHeads,
                                       1.0F / std::sqrt(static_cast<float>(kHeadDim))};
    const OutGateArgs out_gate_args{kHeadDim, eps};

    enc.group("DeltaNet projections");
    // DeltaNet projections. q, k, v and z from one Q8_0 matvec, beta and alpha from one BF16
    // matvec, both reading hc_mixed-N.
    encode_matvec(enc, p.matvec, weights, *w.qkvz, x, b.qkvz, kEmbd, kQkvz);
    encode_matvec(enc, p.bf16_matvec, weights, *w.beta_alpha, x, b.ba, kEmbd, kBetaAlpha);

    enc.group("recurrence");
    // beta_sigmoid-N, a_softplus-N and gate-N, one thread per v head.
    enc.setComputePipelineState(p.gdn_gates);
    enc.setBuffer(b.ba, 0, 0);
    weights.bind(enc, *w.dt, 1);
    weights.bind(enc, *w.a, 2);
    enc.setBuffer(b.beta, 0, 3);
    enc.setBuffer(b.a_softplus, 0, 4);
    enc.setBuffer(b.gdn_gate, 0, 5);
    enc.setBytes(&gate_args, sizeof(gate_args), 6);
    dispatch_elementwise(enc, kVHeads);

    // conv_output_raw-N and conv_output_silu-N from the conv window, which moves on by one. Then
    // q_conv_predelta-N and k_conv_predelta-N, each q and k head scaled to unit length. q and k
    // are the first 32 of the 64 heads.
    enc.setComputePipelineState(p.gdn_conv_norm);
    enc.setBuffer(b.qkvz, 0, 0);
    weights.bind(enc, *w.conv, 1);
    enc.setBuffer(b.conv_state, 0, 2);
    enc.setBuffer(b.conv_raw, 0, 3);
    enc.setBuffer(b.conv_out, 0, 4);
    enc.setBuffer(b.qk_norm, 0, 5);
    enc.setBytes(&conv_args, sizeof(conv_args), 6);
    enc.dispatchThreadgroups(MTL::Size(kQkv / kHeadDim, 1, 1), MTL::Size(kHeadDim, 1, 1));

    // attn_output-N and the state moved on in place (new_state-N). One SIMD group per state
    // row, 32 heads x 128 rows.
    enc.setComputePipelineState(p.gdn_recurrent);
    enc.setBuffer(b.qk_norm, 0, 0);
    enc.setBuffer(b.qk_norm, std::size_t{kQ} * sizeof(float), 1);
    enc.setBuffer(b.conv_out, std::size_t{kQk} * sizeof(float), 2);
    enc.setBuffer(b.gdn_gate, 0, 3);
    enc.setBuffer(b.beta, 0, 4);
    enc.setBuffer(b.gdn_state, 0, 5);
    enc.setBuffer(b.attn_out, 0, 6);
    enc.setBytes(&recurrent_args, sizeof(recurrent_args), 7);
    enc.dispatchThreadgroups(MTL::Size(kInner / kSimdGroups, 1, 1),
                             MTL::Size(NS::UInteger{kSimdGroups} * kSimdWidth, 1, 1));

    // norm-N.1, each head of attn_output RMS-normed on its own, and final_output-N, that times
    // ssm_norm, times sigmoid(z).
    enc.setComputePipelineState(p.gdn_norm_gate);
    enc.setBuffer(b.attn_out, 0, 0);
    weights.bind(enc, *w.ssm_norm, 1);
    enc.setBuffer(b.qkvz, std::size_t{kQkv} * sizeof(float), 2);
    enc.setBuffer(b.attn_norm, 0, 3);
    enc.setBuffer(b.final_out, 0, 4);
    enc.setBytes(&out_gate_args, sizeof(out_gate_args), 5);
    enc.dispatchThreadgroups(MTL::Size(kVHeads, 1, 1), MTL::Size(kHeadDim, 1, 1));

    enc.group("DeltaNet projections");
    // linear_attn_out-N: back to the hidden size.
    encode_matvec(enc, p.matvec, weights, *w.ssm_out, b.final_out, y, kInner, kEmbd);
}

// RMS norm of each head of dim numbers (to norm), then times the same w for every head (to y).
void encode_head_norm(Encoder &enc, const Pipelines &p, const Weights &weights, const Tensor &w,
                      MTL::Buffer *x, MTL::Buffer *norm, MTL::Buffer *y, std::uint32_t n_heads,
                      std::uint32_t dim, float eps) {
    const NormArgs norm_args{dim, eps};
    enc.setComputePipelineState(p.rms_norm);
    enc.setBuffer(x, 0, 0);
    enc.setBuffer(norm, 0, 1);
    enc.setBytes(&norm_args, sizeof(norm_args), 2);
    enc.dispatchThreadgroups(MTL::Size(n_heads, 1, 1), MTL::Size(dim, 1, 1));
    const MulHeadArgs mul_args{n_heads * dim, dim};
    enc.setComputePipelineState(p.mul_head);
    enc.setBuffer(norm, 0, 0);
    weights.bind(enc, w, 1);
    enc.setBuffer(y, 0, 2);
    enc.setBytes(&mul_args, sizeof(mul_args), 3);
    dispatch_elementwise(enc, n_heads * dim);
}

// y = x turned to position pos, the first 64 numbers of each head of dim.
void encode_rope(Encoder &enc, const Pipelines &p, MTL::Buffer *x, MTL::Buffer *y,
                 std::uint32_t n_heads, std::uint32_t dim, float freq_base, std::uint32_t pos) {
    const RopeArgs args{n_heads * dim, dim, kRopeDims, freq_base, static_cast<float>(pos)};
    enc.setComputePipelineState(p.rope);
    enc.setBuffer(x, 0, 0);
    enc.setBuffer(y, 0, 1);
    enc.setBytes(&args, sizeof(args), 2);
    dispatch_elementwise(enc, args.n);
}

// Writes n floats of x, then n_zero zeros, into an f16 cache, starting at its number first.
void encode_store(Encoder &enc, const Pipelines &p, MTL::Buffer *x, MTL::Buffer *cache,
                  std::uint32_t first, std::uint32_t n, std::uint32_t n_zero = 0) {
    const StoreArgs args{n, n_zero};
    enc.setComputePipelineState(p.store_f16);
    enc.setBuffer(x, 0, 0);
    enc.setBuffer(cache, std::size_t{first} * sizeof(std::uint16_t), 1);
    enc.setBytes(&args, sizeof(args), 2);
    dispatch_elementwise(enc, n + n_zero);
}

// What a QSA block needs to know besides its buffers.
struct QsaStep {
    float eps;         // of the RMS norms
    float freq_base;   // of RoPE
    std::uint32_t pos; // the token's position, also its cache row
};

// The indexer (build_qsa_sel): which cache rows the attention reads, as b.mask. x is hc_mixed-N.
void encode_indexer(Encoder &enc, const Pipelines &p, const Weights &weights, const QsaWeights &w,
                    const QsaBuffers &b, MTL::Buffer *x, const QsaStep &t) {
    const auto [eps, freq_base, pos] = t;
    const std::uint32_t n_blocks = (pos + 1) / kIdxBlock;
    const std::uint32_t n_rows = active_blocks(pos + 1);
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

    enc.group("attention");
    // indexer_k_raw-N, stored with an empty pooled slot after it.
    encode_matvec(enc, p.bf16_matvec, weights, *w.idx_k, x, b.idx_raw, kEmbd, kIdxDim);
    encode_store(enc, p, b.f16.idx_raw, b.idx_cache, pos * 2 * kIdxDim, kIdxDim, kIdxDim);

    // indexer_pool_k_new-N: the mean of the block's raw keys, normed (norm-N.3) and turned to the
    // position of its first token. Stored with its last token.
    enc.setComputePipelineState(p.indexer_pool);
    enc.setBuffer(b.idx_cache, 0, 0);
    enc.setBuffer(b.idx_mean, 0, 1);
    enc.setBytes(&args, sizeof(args), 2);
    dispatch_elementwise(enc, kIdxDim);
    encode_head_norm(enc, p, weights, *w.idx_k_norm, b.idx_mean, b.idx_norm, b.idx_normed, 1,
                     kIdxDim, eps);
    encode_rope(enc, p, b.idx_normed, b.idx_new, 1, kIdxDim, freq_base, first);
    encode_store(enc, p, b.f16.idx_pool, b.idx_cache, ((2 * slot) + 1) * kIdxDim, kIdxDim);

    // indexer_k-N: the pooled keys, one row per block.
    enc.setComputePipelineState(p.indexer_gather);
    enc.setBuffer(b.idx_cache, 0, 0);
    enc.setBuffer(b.idx_k, 0, 1);
    enc.setBytes(&args, sizeof(args), 2);
    dispatch_elementwise(enc, n_rows * kIdxDim);

    // indexer_q-N, 4 heads of 128, with norm-N.4 on the way.
    encode_matvec(enc, p.bf16_matvec, weights, *w.idx_q, x, b.idx_q_raw, kEmbd, kIdxQuery);
    encode_head_norm(enc, p, weights, *w.idx_q_norm, b.idx_q_raw, b.idx_q_norm, b.idx_q_normed,
                     kIdxHeads, kIdxDim, eps);
    encode_rope(enc, p, b.idx_q_normed, b.idx_q, kIdxHeads, kIdxDim, freq_base, pos);

    // indexer_score-N, then indexer_sel-N, which kq_mask_qsa-N repeats.
    enc.setComputePipelineState(p.indexer_score);
    enc.setBuffer(b.f16.idx_q, 0, 0);
    enc.setBuffer(b.idx_k, 0, 1);
    enc.setBuffer(b.score, 0, 2);
    enc.setBytes(&args, sizeof(args), 3);
    enc.dispatchThreadgroups(MTL::Size(n_rows, 1, 1), MTL::Size(kSimdWidth, 1, 1));
    enc.setComputePipelineState(p.indexer_mask);
    enc.setBuffer(b.score, 0, 0);
    enc.setBuffer(b.mask, 0, 1);
    enc.setBytes(&args, sizeof(args), 2);
    dispatch_elementwise(enc, active_cells(pos + 1));
}

// The QSA block (build_layer_attn), from layer.attn_mix.mixed to layer.block_out.
void encode_qsa(Encoder &enc, const Pipelines &p, const Weights &weights, const QsaWeights &w,
                const QsaBuffers &b, const LayerBuffers &layer, const QsaStep &t) {
    const auto [eps, freq_base, pos] = t;
    MTL::Buffer *x = layer.attn_mix.mixed;
    MTL::Buffer *y = layer.block_out;
    encode_indexer(enc, p, weights, w, b, x, t);

    // Qcur_full-N, split into Qcur_reshaped-N and gate_reshaped-N, then Kcur-N and Vcur-N.
    encode_matvec(enc, p.matvec, weights, *w.q, x, b.q_full, kEmbd, kQFull);
    encode_matvec(enc, p.matvec, weights, *w.k, x, b.k, kEmbd, kKv);
    encode_matvec(enc, p.matvec, weights, *w.v, x, b.v, kEmbd, kKv);
    const SplitArgs split_args{kQHeads, kAttnDim};
    enc.setComputePipelineState(p.split_q_gate);
    enc.setBuffer(b.q_full, 0, 0);
    enc.setBuffer(b.q, 0, 1);
    enc.setBuffer(b.gate, 0, 2);
    enc.setBytes(&split_args, sizeof(split_args), 3);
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
    const std::uint32_t n_cells = active_cells(pos + 1);
    const AttnArgs attn_args{kQHeads, kKvHeads, kAttnDim, n_cells,
                             1.0F / std::sqrt(static_cast<float>(kAttnDim))};
    enc.setComputePipelineState(p.qsa_attn);
    enc.setBuffer(b.f16.q, 0, 0);
    enc.setBuffer(b.k_cache, 0, 1);
    enc.setBuffer(b.v_cache, 0, 2);
    enc.setBuffer(b.mask, 0, 3);
    enc.setBuffer(b.attn_parts, 0, 4);
    enc.setBytes(&attn_args, sizeof(attn_args), 5);
    enc.dispatchThreadgroups(MTL::Size(n_cells / kAttnChunk / kSimdGroups, kQHeads, 1),
                             MTL::Size(NS::UInteger{kSimdGroups} * kSimdWidth, 1, 1));
    enc.setComputePipelineState(p.qsa_attn_merge);
    enc.setBuffer(b.attn_parts, 0, 0);
    enc.setBuffer(b.pregate, 0, 1);
    enc.setBytes(&attn_args, sizeof(attn_args), 2);
    enc.dispatchThreadgroups(MTL::Size(kQHeads, 1, 1), MTL::Size(kSimdWidth, 1, 1));

    // gate_sigmoid-N and attn_gated-N, then attn_output-N, back to the hidden size.
    enc.setComputePipelineState(p.attn_gate);
    enc.setBuffer(b.pregate, 0, 0);
    enc.setBuffer(b.gate, 0, 1);
    enc.setBuffer(b.gate_sig, 0, 2);
    enc.setBuffer(b.gated, 0, 3);
    dispatch_elementwise(enc, kAttnOut);
    encode_matvec(enc, p.matvec, weights, *w.out, b.gated, y, kAttnOut, kEmbd);
}

// The rest of every layer: the block's hc_combine, the FFN blend, the MoE FFN and its hc_combine.
// The result goes to b.out.
void encode_layer_end(Encoder &enc, const Pipelines &p, const Weights &weights,
                      const LayerWeights &w, const LayerBuffers &b, const LayerLinks &links,
                      float eps) {
    const HcMixWeights ffn_mix_w{weights, *w.ffn_gamma, *w.ffn_down_inject, *w.ffn_up};
    const EltArgs swiglu_args{kShexpFf, 0.0F};
    const EltArgs shexp_gate_args{kEmbd, 0.0F};
    const auto n_experts = static_cast<std::uint32_t>(w.router->ne[1]);
    const RouterArgs router_args{n_experts, kExpertsUsed, kMinWeightSum};
    const EltArgs exp_swiglu_args{kExpertsUsed * kExpertFf, 0.0F};
    const CombineArgs combine_args{kEmbd, kExpertsUsed};

    // hc_combine-N, then the FFN blend on it: norm-N.2 (norm-N.5 in a QSA layer), hc_norm-N.1,
    // hc_inject-N.1, hc_gate-N.1, hc_mixed-N.1.
    encode_hc_post(enc, p, weights, links.in, b.block_out, b.attn_mix, b.combined,
                   NextBlend{w.ffn_gamma, &b.ffn_mix}, eps);
    encode_hc_mix(enc, p, ffn_mix_w, nullptr, b.ffn_mix, eps);

    enc.group("shared expert");
    // Shared expert on hc_mixed-N.1: ffn_gate-N and ffn_up-N (2048 -> 512), ffn_swiglu-N,
    // ffn_shexp-N (512 -> 2048).
    encode_matvec(enc, p.matvec, weights, *w.shexp_gate, b.ffn_mix.mixed, b.sh_gate, kEmbd,
                  kShexpFf);
    encode_matvec(enc, p.matvec, weights, *w.shexp_up, b.ffn_mix.mixed, b.sh_up, kEmbd, kShexpFf);
    enc.setComputePipelineState(p.swiglu);
    enc.setBuffer(b.sh_gate, 0, 0);
    enc.setBuffer(b.sh_up, 0, 1);
    enc.setBuffer(b.sh_swiglu, 0, 2);
    enc.setBytes(&swiglu_args, sizeof(swiglu_args), 3);
    dispatch_elementwise(enc, kShexpFf);
    encode_matvec(enc, p.matvec, weights, *w.shexp_down, b.sh_swiglu, b.sh_out, kShexpFf, kEmbd);

    // shared_expert_gate-N (one number), its sigmoid, and ffn_shexp_gated-N.
    encode_matvec(enc, p.f32_matvec, weights, *w.shexp_inp, b.ffn_mix.mixed, b.sh_inp, kEmbd, 1);
    enc.setComputePipelineState(p.shexp_gate);
    enc.setBuffer(b.sh_out, 0, 0);
    enc.setBuffer(b.sh_inp, 0, 1);
    enc.setBuffer(b.sh_inp, sizeof(float), 2);
    enc.setBuffer(b.sh_gated, 0, 3);
    enc.setBytes(&shexp_gate_args, sizeof(shexp_gate_args), 4);
    dispatch_elementwise(enc, kEmbd);

    enc.group("router");
    // MoE router on hc_mixed-N.1: ffn_moe_logits-N (2048 -> 16), ffn_moe_probs-N, the 8 best
    // experts, ffn_moe_weights-N, its sum (clamped) and ffn_moe_weights_norm-N.
    encode_matvec(enc, p.f32_matvec, weights, *w.router, b.ffn_mix.mixed, b.router_logits, kEmbd,
                  n_experts);
    enc.setComputePipelineState(p.moe_router);
    enc.setBuffer(b.router_logits, 0, 0);
    enc.setBuffer(b.router_probs, 0, 1);
    enc.setBuffer(b.expert_ids, 0, 2);
    enc.setBuffer(b.expert_w, 0, 3);
    enc.setBytes(&router_args, sizeof(router_args), 4);
    enc.dispatchThreads(MTL::Size(kSimdWidth, 1, 1), MTL::Size(kSimdWidth, 1, 1));

    enc.group("experts");
    // The 8 chosen experts: ffn_moe_gate-N and ffn_moe_up-N (2048 -> 512, all on
    // hc_mixed-N.1), ffn_moe_swiglu-N, ffn_moe_down-N (512 -> 2048, each on its own swiglu).
    encode_experts(enc, p, weights, *w.exp_gate, b.expert_ids, b.ffn_mix.mixed, b.exp_gate, 0);
    encode_experts(enc, p, weights, *w.exp_up, b.expert_ids, b.ffn_mix.mixed, b.exp_up, 0);
    enc.setComputePipelineState(p.swiglu);
    enc.setBuffer(b.exp_gate, 0, 0);
    enc.setBuffer(b.exp_up, 0, 1);
    enc.setBuffer(b.exp_swiglu, 0, 2);
    enc.setBytes(&exp_swiglu_args, sizeof(exp_swiglu_args), 3);
    dispatch_elementwise(enc, kExpertsUsed * kExpertFf);
    encode_experts(enc, p, weights, *w.exp_down, b.expert_ids, b.exp_swiglu, b.exp_down, kExpertFf);

    // ffn_moe_weighted-N, ffn_moe_out-N, and ffn_out-N with the shared expert added.
    enc.setComputePipelineState(p.moe_combine);
    enc.setBuffer(b.exp_down, 0, 0);
    enc.setBuffer(b.expert_w, std::size_t{kExpertsUsed + 2} * sizeof(float), 1);
    enc.setBuffer(b.sh_gated, 0, 2);
    enc.setBuffer(b.exp_weighted, 0, 3);
    enc.setBuffer(b.moe_out, 0, 4);
    enc.setBuffer(b.ffn_out, 0, 5);
    enc.setBytes(&combine_args, sizeof(combine_args), 6);
    dispatch_elementwise(enc, kEmbd);

    // l_last-N.
    encode_hc_post(enc, p, weights, b.combined, b.ffn_out, b.ffn_mix, b.out, links.next, eps);
}

// One DeltaNet layer, from links.in to layer.b.out.
void encode_layer(Encoder &enc, const Pipelines &p, const Weights &weights,
                  const DeltaNetLayer &layer, const LayerLinks &links, float eps) {
    const LayerBuffers &b = layer.b;
    encode_attn_blend(enc, p, weights, layer.w, b, links, eps);
    encode_deltanet(enc, p, weights, layer.dw, layer.db, b, eps);
    encode_layer_end(enc, p, weights, layer.w, b, links, eps);
}

// One QSA layer, the same way.
void encode_layer(Encoder &enc, const Pipelines &p, const Weights &weights, const QsaLayer &layer,
                  const LayerLinks &links, const QsaStep &t) {
    const LayerBuffers &b = layer.b;
    encode_attn_blend(enc, p, weights, layer.w, b, links, t.eps);
    encode_qsa(enc, p, weights, layer.qw, layer.qb, b, t);
    encode_layer_end(enc, p, weights, layer.w, b, links, t.eps);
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

// The whole PLE step. in is l_last-0, the result goes to e.streams.
void encode_ple(Encoder &enc, const Pipelines &p, const Weights &weights, const Ple &e,
                MTL::Buffer *in, float eps) {
    const PleLookupArgs ple_lookup_args{kPleHeadDim};
    const NormArgs stream_norm_args{kEmbd, eps};
    const EltArgs stream_mul_args{kHc, 0.0F};
    const PleGateArgs ple_gate_args{kEmbd, 1.0F / std::sqrt(static_cast<float>(kEmbd)), kPleMinAbs};
    const PleConvArgs ple_conv_args{kHc};
    // build_ple's grouped_norm. RMS-norms each of the 4 streams on its own, then times w.
    const auto encode_grouped_norm = [&](Encoder &enc, const Tensor &w, MTL::Buffer *from,
                                         MTL::Buffer *out) {
        enc.setComputePipelineState(p.rms_norm);
        enc.setBuffer(from, 0, 0);
        enc.setBuffer(out, 0, 1);
        enc.setBytes(&stream_norm_args, sizeof(stream_norm_args), 2);
        enc.dispatchThreadgroups(MTL::Size(kStreams, 1, 1), MTL::Size(kNormThreads, 1, 1));
        enc.setComputePipelineState(p.mul);
        enc.setBuffer(out, 0, 0);
        weights.bind(enc, w, 1);
        enc.setBuffer(out, 0, 2);
        enc.setBytes(&stream_mul_args, sizeof(stream_mul_args), 3);
        dispatch_elementwise(enc, kHc);
    };

    enc.group("rest");
    // ple_embd: the 16 rows picked by the n-gram hash. Layer 1 reads it.
    enc.setComputePipelineState(p.ple_lookup);
    weights.bind(enc, e.table, 0);
    enc.setBuffer(e.row_ids, 0, 1);
    enc.setBuffer(e.embd, 0, 2);
    enc.setBytes(&ple_lookup_args, sizeof(ple_lookup_args), 3);
    dispatch_elementwise(enc, kPleEmbd);

    // Layer 1's PLE. The key (2048 -> 8192) and the value (2048 -> 2048) come from ple_embd,
    // the query is l_last-0 itself. Then ple_gate-1 and ple_gated_value-1.
    encode_matvec(enc, p.matvec, weights, e.key_w, e.embd, e.key, kPleEmbd, kHc);
    encode_matvec(enc, p.matvec, weights, e.value_w, e.embd, e.value, kPleEmbd, kEmbd);
    encode_grouped_norm(enc, e.norm_key_w, e.key, e.key_norm);
    encode_grouped_norm(enc, e.norm_query_w, in, e.query);
    enc.setComputePipelineState(p.ple_gate_value);
    enc.setBuffer(e.key_norm, 0, 0);
    enc.setBuffer(e.query, 0, 1);
    enc.setBuffer(e.value, 0, 2);
    enc.setBuffer(e.gate, 0, 3);
    enc.setBuffer(e.gated, 0, 4);
    enc.setBytes(&ple_gate_args, sizeof(ple_gate_args), 5);
    enc.dispatchThreadgroups(MTL::Size(kStreams, 1, 1), MTL::Size(kNormThreads, 1, 1));

    // ple_conv_out-1 from the normed gated value and PLE's own history, which moves on by
    // one. Then l_last-0 + (ple_gated_value-1 + ple_conv_out-1), the input of layer 1's blend.
    encode_grouped_norm(enc, e.norm_conv_w, e.gated, e.conv_in);
    enc.setComputePipelineState(p.ple_conv);
    enc.setBuffer(e.conv_in, 0, 0);
    weights.bind(enc, e.conv_w, 1);
    enc.setBuffer(e.hist, 0, 2);
    enc.setBuffer(in, 0, 3);
    enc.setBuffer(e.gated, 0, 4);
    enc.setBuffer(e.conv_out, 0, 5);
    enc.setBuffer(e.streams, 0, 6);
    enc.setBytes(&ple_conv_args, sizeof(ple_conv_args), 7);
    dispatch_elementwise(enc, kHc);
}

// The activations of a batch, one token after the other, with room for kBatch tokens. Every layer
// uses the same ones. The states and caches stay in the layers' own buffers.
struct BatchBuffers {
    MTL::Buffer *tokens;   // uint32 token ids
    MTL::Buffer *ple_rows; // uint32, 16 per token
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

BatchBuffers batch_buffers(const NewFloats &floats, std::uint32_t n_experts) {
    const auto batch = [&](std::uint32_t n) { return floats(kBatch * n); };
    constexpr std::uint32_t kBlocks = kBatch / kIdxBlock;
    return BatchBuffers{
        .tokens = batch(1),
        .ple_rows = batch(kPleHeads),
        .streams = batch(kHc),
        .combined = batch(kHc),
        .normed = batch(kHc),
        .low = batch(kLowRank + kStreams),
        .lo = batch(kLowRank),
        .gate = batch(kHc),
        .mixed = batch(kEmbd),
        .block_out = batch(kEmbd),
        .qkvz = batch(kQkvz),
        .ba = batch(kBetaAlpha),
        .beta = batch(kVHeads),
        .gdn_gate = batch(kVHeads),
        .qk = batch(kQk),
        .v = batch(kInner),
        .gdn_out = batch(kInner),
        .final_out = batch(kInner),
        .q_full = batch(kQFull),
        .q = batch(kAttnOut),
        .q_gate = batch(kAttnOut),
        .q_rope = batch(kAttnOut),
        .k = batch(kKv),
        .k_rope = batch(kKv),
        .kv_v = batch(kKv),
        .idx_raw = batch(kIdxDim),
        .idx_pool = floats(kBlocks * kIdxDim),
        .idx_rope = floats(kBlocks * kIdxDim),
        .attn_parts = batch(kQHeads * (kCells / kAttnChunk) * kAttnPart),
        .pregate = batch(kAttnOut),
        .gate_sig = batch(kAttnOut),
        .gated = batch(kAttnOut),
        .sh_gate = batch(kShexpFf),
        .sh_up = batch(kShexpFf),
        .sh_swiglu = batch(kShexpFf),
        .sh_out = batch(kEmbd),
        .sh_inp = batch(1),
        .sh_gated = batch(kEmbd),
        .router_logits = batch(n_experts),
        .router_probs = batch(n_experts),
        .expert_ids = batch(kExpertsUsed),
        .expert_w = batch((2 * kExpertsUsed) + 2),
        .order = batch(n_experts),
        .count = floats(n_experts),
        .tiles = floats(1 + (3 * (kBatch * kExpertsUsed / kMaxTile + n_experts))),
        .exp_gate = batch(kExpertsUsed * kExpertFf),
        .exp_up = batch(kExpertsUsed * kExpertFf),
        .exp_swiglu = batch(kExpertsUsed * kExpertFf),
        .exp_down = batch(kExpertsUsed * kEmbd),
        .ffn_out = batch(kEmbd),
        .ple_embd = batch(kPleEmbd),
        .ple_key = batch(kHc),
        .ple_value = batch(kEmbd),
        .ple_query = batch(kHc),
        .ple_gated = batch(kHc),
        .ple_conv_in = batch(kHc),
        .ple_streams = batch(kHc),
    };
}

// Records a batch of n_tokens tokens, the first at position pos. The same steps as the one-token
// functions above, in the same order, on every token. Only what a batch has to do in order is
// written differently, the recurrence and the two convs, and the kernels do that.
class BatchEncoder {
  public:
    BatchEncoder(Encoder &enc, const Pipelines &p, const Weights &weights, const BatchBuffers &b,
                 const QsaStep &first, std::uint32_t n_tokens)
        : enc_(enc), p_(p), weights_(weights), b_(b), t_(first), n_(n_tokens) {}

    // Token ids to the 4 equal streams of each token.
    void embed(const Tensor &table) {
        const EmbedArgs args{kEmbd, kStreams};
        enc_.group("rest");
        enc_.setComputePipelineState(p_.embed_batch);
        weights_.bind(enc_, table, 0);
        enc_.setBuffer(b_.tokens, 0, 1);
        enc_.setBuffer(b_.streams, 0, 2);
        enc_.setBytes(&args, sizeof(args), 3);
        dispatch_elementwise(enc_, n_ * kEmbd);
    }

    // One layer, from b.streams to b.streams. A QSA layer copies every token's attn_pregate to
    // pregate_copy if there is one.
    void layer(const Layer &layer, MTL::Buffer *pregate_copy = nullptr) {
        if (const auto *deltanet = std::get_if<DeltaNetLayer>(&layer)) {
            attn_blend(deltanet->w);
            deltanet_block(deltanet->dw, deltanet->db);
            end(deltanet->w);
            return;
        }
        const auto &qsa = std::get<QsaLayer>(layer);
        attn_blend(qsa.w);
        qsa_keys(qsa.qw, qsa.qb);
        qsa_attention(qsa.qw, qsa.qb);
        if (pregate_copy != nullptr) {
            const EltArgs args{n_ * kAttnOut, 1.0F};
            enc_.setComputePipelineState(p_.scale);
            enc_.setBuffer(b_.pregate, 0, 0);
            enc_.setBuffer(pregate_copy, 0, 1);
            enc_.setBytes(&args, sizeof(args), 2);
            dispatch_elementwise(enc_, args.n);
        }
        end(qsa.w);
    }

    // The last layer. Only the LM head reads its output, and only the prompt's last token's. So
    // every token leaves its keys and values in the caches. The rest runs for the batch's last
    // token alone if output is set, and not at all otherwise.
    // note(johnkimec): llama.cpp drops the other tokens too (inp_out_ids in qwen4exp.cpp), but
    // only after the attention.
    // note(johnkimec): only for a QSA layer, as in the real and the tiny model. a DeltaNet layer
    // needs every token for its state.
    void last_layer(const Layer &layer, bool output) {
        const auto *qsa = std::get_if<QsaLayer>(&layer);
        if (qsa == nullptr) {
            this->layer(layer);
            return;
        }
        attn_blend(qsa->w);
        qsa_keys(qsa->qw, qsa->qb);
        if (!output) {
            return;
        }
        keep_last_token();
        qsa_attention(qsa->qw, qsa->qb);
        end(qsa->w);
    }

    // The row of b.streams that holds the last token's output.
    [[nodiscard]] std::uint32_t last_row() const { return n_ - 1; }

    // PLE before layer 1. Leaves the streams in b.ple_streams, which layer 1 reads.
    void ple(const Ple &e) {
        const PleLookupArgs lookup_args{kPleHeadDim};
        const PleGateArgs gate_args{kEmbd, 1.0F / std::sqrt(static_cast<float>(kEmbd)), kPleMinAbs};
        const PleConvBatchArgs conv_args{n_, kHc};
        enc_.group("rest");
        enc_.setComputePipelineState(p_.ple_lookup);
        weights_.bind(enc_, e.table, 0);
        enc_.setBuffer(b_.ple_rows, 0, 1);
        enc_.setBuffer(b_.ple_embd, 0, 2);
        enc_.setBytes(&lookup_args, sizeof(lookup_args), 3);
        dispatch_elementwise(enc_, n_ * kPleEmbd);

        matmul(e.key_w, b_.ple_embd, b_.ple_key);
        matmul(e.value_w, b_.ple_embd, b_.ple_value);
        norm_mul(e.norm_key_w, b_.ple_key, b_.ple_key, {.per_row = kStreams, .dim = kEmbd}, n_);
        norm_mul(e.norm_query_w, streams_, b_.ple_query, {.per_row = kStreams, .dim = kEmbd}, n_);
        enc_.setComputePipelineState(p_.ple_gate_batch);
        enc_.setBuffer(b_.ple_key, 0, 0);
        enc_.setBuffer(b_.ple_query, 0, 1);
        enc_.setBuffer(b_.ple_value, 0, 2);
        enc_.setBuffer(b_.ple_gated, 0, 3);
        enc_.setBytes(&gate_args, sizeof(gate_args), 4);
        enc_.dispatchThreadgroups(MTL::Size(NS::UInteger{n_} * kStreams, 1, 1),
                                  MTL::Size(kNormThreads, 1, 1));

        norm_mul(e.norm_conv_w, b_.ple_gated, b_.ple_conv_in, {.per_row = kStreams, .dim = kEmbd},
                 n_);
        enc_.setComputePipelineState(p_.ple_conv_batch);
        enc_.setBuffer(b_.ple_conv_in, 0, 0);
        weights_.bind(enc_, e.conv_w, 1);
        enc_.setBuffer(e.hist, 0, 2);
        enc_.setBuffer(streams_, 0, 3);
        enc_.setBuffer(b_.ple_gated, 0, 4);
        enc_.setBuffer(b_.ple_streams, 0, 5);
        enc_.setBytes(&conv_args, sizeof(conv_args), 6);
        dispatch_elementwise(enc_, kHc);
        streams_ = b_.ple_streams;
    }

  private:
    // Y = X W^T for all tokens, W any Q8_0, BF16 or F32 matrix.
    void matmul(const Tensor &w, MTL::Buffer *x, MTL::Buffer *y) {
        using qwen4::gguf::Type;
        const MatvecArgs args{static_cast<std::uint32_t>(w.ne[0]),
                              static_cast<std::uint32_t>(w.ne[1])};
        weights_.bind(enc_, w, 0);
        enc_.setBytes(&args, sizeof(args), 3);
        // grid is threadgroups along the rows and along the tokens, from token first on.
        const auto dispatch = [&](MTL::ComputePipelineState *pso, std::uint32_t first,
                                  MTL::Size grid, NS::UInteger simd_groups) {
            enc_.setComputePipelineState(pso);
            enc_.setBuffer(x, std::size_t{first} * args.n_in * sizeof(float), 1);
            enc_.setBuffer(y, std::size_t{first} * args.n_rows * sizeof(float), 2);
            enc_.dispatchThreadgroups(grid, MTL::Size(simd_groups * kSimdWidth, 1, 1));
        };
        // matmul_wide takes the tokens in steps of 64. matmul takes all of a small batch or matrix,
        // and the rest if that is one step of 32.
        const bool wide = w.type != Type::F32 && args.n_rows >= kWideRows &&
                          args.n_rows % kWideStep == 0 && n_ >= kWideTokens;
        const std::uint32_t n_wide = wide ? (n_ + kBatchStep - 1) / kWideStep : 0;
        if (n_wide > 0) {
            const bool one_sum = args.n_in <= kOneSumCols;
            MTL::ComputePipelineState *q8_0 =
                one_sum ? p_.matmul_q8_0_wide_one_sum : p_.matmul_q8_0_wide;
            MTL::ComputePipelineState *bf16 =
                one_sum ? p_.matmul_bf16_wide_one_sum : p_.matmul_bf16_wide;
            dispatch(w.type == Type::Q8_0 ? q8_0 : bf16, 0,
                     MTL::Size(args.n_rows / kWideStep, n_wide, 1), kSimdGroups);
        }
        if (const std::uint32_t first = n_wide * kWideStep; first < n_) {
            dispatch(w.type == Type::Q8_0   ? p_.matmul_q8_0
                     : w.type == Type::BF16 ? p_.matmul_bf16
                                            : p_.matmul_f32,
                     first,
                     MTL::Size((args.n_rows + kSimdWidth - 1) / kSimdWidth,
                               (n_ - first + kBatchStep - 1) / kBatchStep, 1),
                     kMatmulGroups);
        }
    }

    // RMS norm of each group of dim numbers, n_groups in all.
    void norm(MTL::Buffer *x, MTL::Buffer *y, std::uint32_t n_groups, std::uint32_t dim,
              float eps) {
        const NormArgs args{dim, eps};
        enc_.setComputePipelineState(p_.rms_norm);
        enc_.setBuffer(x, 0, 0);
        enc_.setBuffer(y, 0, 1);
        enc_.setBytes(&args, sizeof(args), 2);
        enc_.dispatchThreadgroups(MTL::Size(n_groups, 1, 1),
                                  MTL::Size(std::min(dim, kNormThreads), 1, 1));
    }

    // The groups of numbers in each row that are normed on their own.
    struct NormGroups {
        std::uint32_t per_row;
        std::uint32_t dim;
    };

    // norm for the groups of n_rows rows, then times w, which repeats for every row (and every
    // group, if it is only dim long).
    void norm_mul(const Tensor &w, MTL::Buffer *x, MTL::Buffer *y, const NormGroups &groups,
                  std::uint32_t n_rows) {
        const NormMulArgs args{groups.dim, t_.eps,
                               static_cast<std::uint32_t>(w.ne[0]) / groups.dim};
        const std::uint32_t threads = std::min(groups.dim, kNormThreads);
        const std::uint32_t per_thread = groups.dim / threads;
        if (per_thread != 1 && per_thread != 8) {
            throw std::logic_error("no rms_norm_mul for this size");
        }
        enc_.setComputePipelineState(per_thread == 1 ? p_.rms_norm_mul_1 : p_.rms_norm_mul_8);
        enc_.setBuffer(x, 0, 0);
        weights_.bind(enc_, w, 1);
        enc_.setBuffer(y, 0, 2);
        enc_.setBytes(&args, sizeof(args), 3);
        enc_.dispatchThreadgroups(MTL::Size(NS::UInteger{n_rows} * groups.per_row, 1, 1),
                                  MTL::Size(threads, 1, 1));
    }

    // The rows rope turns and the tokens from one to the next, 1 for a row per token, kIdxBlock for
    // one per indexer block.
    struct RopeRows {
        std::uint32_t n;
        std::uint32_t pos_step;
    };

    // The first 64 numbers of each head turned to the row's position. The first row is at the
    // batch's first position.
    void rope(MTL::Buffer *x, MTL::Buffer *y, std::uint32_t n, std::uint32_t dim,
              const RopeRows &rows) {
        const RopeBatchArgs args{n, dim, kRopeDims, t_.freq_base, t_.pos, rows.pos_step};
        enc_.setComputePipelineState(p_.rope_batch);
        enc_.setBuffer(x, 0, 0);
        enc_.setBuffer(y, 0, 1);
        enc_.setBytes(&args, sizeof(args), 2);
        dispatch_elementwise(enc_, rows.n * n);
    }

    // build_hc_mix, encode_hc_mix for one token. Reads in, leaves b.mixed and b.low.
    void mix(const HcMixWeights &w, MTL::Buffer *in) {
        const HcMixArgs args{kEmbd, kStreams, kLowRank, kLowRank + kStreams, t_.eps};
        enc_.group("blends");
        norm_mul(w.gamma, in, b_.normed, {.per_row = kStreams, .dim = kEmbd}, n_);
        matmul(w.down_inject, b_.normed, b_.low);
        enc_.setComputePipelineState(p_.hc_low_batch);
        enc_.setBuffer(b_.low, 0, 0);
        enc_.setBuffer(b_.lo, 0, 1);
        enc_.setBytes(&args, sizeof(args), 2);
        dispatch_elementwise(enc_, n_ * args.n_down);
        matmul(w.up, b_.lo, b_.gate);
        enc_.setComputePipelineState(p_.hc_mix_batch);
        enc_.setBuffer(b_.gate, 0, 0);
        enc_.setBuffer(b_.normed, 0, 1);
        enc_.setBuffer(b_.mixed, 0, 2);
        enc_.setBytes(&args, sizeof(args), 3);
        dispatch_elementwise(enc_, n_ * kEmbd);
    }

    // hc_combine, a block's output added into each stream.
    void post(MTL::Buffer *residual, MTL::Buffer *block, MTL::Buffer *out) {
        const HcMixArgs args{kEmbd, kStreams, kLowRank, kLowRank + kStreams, t_.eps};
        enc_.group("blends");
        enc_.setComputePipelineState(p_.hc_post_batch);
        enc_.setBuffer(residual, 0, 0);
        enc_.setBuffer(block, 0, 1);
        enc_.setBuffer(b_.low, 0, 2);
        enc_.setBuffer(out, 0, 3);
        enc_.setBytes(&args, sizeof(args), 4);
        dispatch_elementwise(enc_, n_ * kHc);
    }

    void attn_blend(const LayerWeights &w) {
        mix({weights_, *w.attn_gamma, *w.attn_down_inject, *w.attn_up}, streams_);
    }

    // encode_deltanet, from b.mixed to b.block_out.
    void deltanet_block(const DeltaNetWeights &w, const DeltaNetBuffers &state) {
        const float scale = 1.0F / std::sqrt(static_cast<float>(kHeadDim));
        const GateArgs gate_args{kVHeads};
        const ConvBatchArgs conv_args{n_, kQkv, kQk, kQkvz};
        const EltArgs l2_scale_args{n_ * kQk, scale};
        const RecurrentBatchArgs recurrent_args{n_, kVHeads, kKHeads, scale};
        const OutGateBatchArgs out_gate_args{kInner, kHeadDim, kQkvz};

        enc_.group("DeltaNet projections");
        matmul(*w.qkvz, b_.mixed, b_.qkvz);
        matmul(*w.beta_alpha, b_.mixed, b_.ba);

        enc_.group("recurrence");
        enc_.setComputePipelineState(p_.gdn_gates_batch);
        enc_.setBuffer(b_.ba, 0, 0);
        weights_.bind(enc_, *w.dt, 1);
        weights_.bind(enc_, *w.a, 2);
        enc_.setBuffer(b_.beta, 0, 3);
        enc_.setBuffer(b_.gdn_gate, 0, 4);
        enc_.setBytes(&gate_args, sizeof(gate_args), 5);
        dispatch_elementwise(enc_, n_ * kVHeads);

        enc_.setComputePipelineState(p_.gdn_conv_batch);
        enc_.setBuffer(b_.qkvz, 0, 0);
        weights_.bind(enc_, *w.conv, 1);
        enc_.setBuffer(state.conv_state, 0, 2);
        enc_.setBuffer(b_.qk, 0, 3);
        enc_.setBuffer(b_.v, 0, 4);
        enc_.setBytes(&conv_args, sizeof(conv_args), 5);
        dispatch_elementwise(enc_, kQkv);

        // Each q and k head scaled to unit length, as in encode_deltanet.
        norm(b_.qk, b_.qk, n_ * kQk / kHeadDim, kHeadDim, t_.eps / static_cast<float>(kHeadDim));
        enc_.setComputePipelineState(p_.scale);
        enc_.setBuffer(b_.qk, 0, 0);
        enc_.setBuffer(b_.qk, 0, 1);
        enc_.setBytes(&l2_scale_args, sizeof(l2_scale_args), 2);
        dispatch_elementwise(enc_, l2_scale_args.n);

        enc_.setComputePipelineState(p_.gdn_recurrent_batch);
        enc_.setBuffer(b_.qk, 0, 0);
        enc_.setBuffer(b_.v, 0, 1);
        enc_.setBuffer(b_.gdn_gate, 0, 2);
        enc_.setBuffer(b_.beta, 0, 3);
        enc_.setBuffer(state.gdn_state, 0, 4);
        enc_.setBuffer(b_.gdn_out, 0, 5);
        enc_.setBytes(&recurrent_args, sizeof(recurrent_args), 6);
        enc_.dispatchThreadgroups(MTL::Size(kInner / kGdnRows / kSimdGroups, 1, 1),
                                  MTL::Size(NS::UInteger{kSimdGroups} * kSimdWidth, 1, 1));

        norm(b_.gdn_out, b_.gdn_out, n_ * kVHeads, kHeadDim, t_.eps);
        enc_.setComputePipelineState(p_.gdn_out_gate_batch);
        enc_.setBuffer(b_.gdn_out, 0, 0);
        weights_.bind(enc_, *w.ssm_norm, 1);
        enc_.setBuffer(b_.qkvz, std::size_t{kQkv} * sizeof(float), 2);
        enc_.setBuffer(b_.final_out, 0, 3);
        enc_.setBytes(&out_gate_args, sizeof(out_gate_args), 4);
        dispatch_elementwise(enc_, n_ * kInner);

        enc_.group("DeltaNet projections");
        matmul(*w.ssm_out, b_.final_out, b_.block_out);
    }

    // Only the indexer's cache, see qsa_attn_batch. The keys are encode_indexer's.
    void indexer_keys(const QsaWeights &w, const QsaBuffers &cache) {
        const std::uint32_t n_blocks = n_ / kIdxBlock;
        const IndexerBatchArgs args{kIdxDim, kIdxBlock, t_.pos};
        const auto run = [&](MTL::ComputePipelineState *pso, MTL::Buffer *from, MTL::Buffer *to,
                             std::uint32_t n) {
            enc_.setComputePipelineState(pso);
            enc_.setBuffer(from, 0, 0);
            enc_.setBuffer(to, 0, 1);
            enc_.setBytes(&args, sizeof(args), 2);
            dispatch_elementwise(enc_, n);
        };
        matmul(*w.idx_k, b_.mixed, b_.idx_raw);
        run(p_.indexer_store_batch, b_.idx_raw, cache.idx_cache, n_ * kIdxDim);
        // A block the batch leaves open is pooled by the one-token path, with the token that fills
        // it.
        if (n_blocks == 0) {
            return;
        }
        run(p_.indexer_pool_batch, cache.idx_cache, b_.idx_pool, n_blocks * kIdxDim);
        norm_mul(*w.idx_k_norm, b_.idx_pool, b_.idx_pool, {.per_row = 1, .dim = kIdxDim}, n_blocks);
        rope(b_.idx_pool, b_.idx_rope, kIdxDim, kIdxDim, {.n = n_blocks, .pos_step = kIdxBlock});
        run(p_.indexer_store_pool_batch, b_.idx_rope, cache.idx_cache, n_blocks * kIdxDim);
    }

    // Moves what the rest of a layer reads, after the keys and values, from the last token's row to
    // row 0. From here on the batch is that one token.
    void keep_last_token() {
        const std::uint32_t from = last_row();
        const auto move = [&](MTL::Buffer *b, std::uint32_t n) {
            const EltArgs args{n, 1.0F};
            enc_.setComputePipelineState(p_.scale);
            enc_.setBuffer(b, std::size_t{from} * n * sizeof(float), 0);
            enc_.setBuffer(b, 0, 1);
            enc_.setBytes(&args, sizeof(args), 2);
            dispatch_elementwise(enc_, n);
        };
        move(b_.mixed, kEmbd);
        move(b_.low, kLowRank + kStreams);
        move(streams_, kHc);
        t_.pos += from;
        n_ = 1;
    }

    // The first half of encode_qsa, from b.mixed to every token's row of the caches.
    void qsa_keys(const QsaWeights &w, const QsaBuffers &cache) {
        enc_.group("attention");
        indexer_keys(w, cache);
        matmul(*w.k, b_.mixed, b_.k);
        matmul(*w.v, b_.mixed, b_.kv_v);
        norm_mul(*w.k_norm, b_.k, b_.k, {.per_row = kKvHeads, .dim = kAttnDim}, n_);
        rope(b_.k, b_.k_rope, kKv, kAttnDim, {.n = n_, .pos_step = 1});
        encode_store(enc_, p_, b_.k_rope, cache.k_cache, t_.pos * kKv, n_ * kKv);
        encode_store(enc_, p_, b_.kv_v, cache.v_cache, t_.pos * kKv, n_ * kKv);
    }

    // The second half, from b.mixed and the caches to b.block_out.
    void qsa_attention(const QsaWeights &w, const QsaBuffers &cache) {
        enc_.group("attention");
        matmul(*w.q, b_.mixed, b_.q_full);
        const SplitArgs split_args{n_ * kQHeads, kAttnDim};
        enc_.setComputePipelineState(p_.split_q_gate);
        enc_.setBuffer(b_.q_full, 0, 0);
        enc_.setBuffer(b_.q, 0, 1);
        enc_.setBuffer(b_.q_gate, 0, 2);
        enc_.setBytes(&split_args, sizeof(split_args), 3);
        dispatch_elementwise(enc_, n_ * kAttnOut);
        norm_mul(*w.q_norm, b_.q, b_.q, {.per_row = kQHeads, .dim = kAttnDim}, n_);
        rope(b_.q, b_.q_rope, kAttnOut, kAttnDim, {.n = n_, .pos_step = 1});

        const std::uint32_t n_cells = active_cells(t_.pos + n_);
        const AttnArgs attn_args{kQHeads, kKvHeads, kAttnDim, n_cells,
                                 1.0F / std::sqrt(static_cast<float>(kAttnDim))};
        enc_.setComputePipelineState(p_.qsa_attn_batch);
        enc_.setBuffer(b_.q_rope, 0, 0);
        enc_.setBuffer(cache.k_cache, 0, 1);
        enc_.setBuffer(cache.v_cache, 0, 2);
        enc_.setBuffer(b_.attn_parts, 0, 3);
        enc_.setBytes(&attn_args, sizeof(attn_args), 4);
        enc_.setBytes(&t_.pos, sizeof(t_.pos), 5);
        enc_.dispatchThreadgroups(
            MTL::Size(n_cells / kAttnChunk,
                      NS::UInteger{(n_ + kAttnTokens - 1) / kAttnTokens} * kKvHeads, 1),
            MTL::Size(kSimdWidth, 1, 1));
        enc_.setComputePipelineState(p_.qsa_attn_merge);
        enc_.setBuffer(b_.attn_parts, 0, 0);
        enc_.setBuffer(b_.pregate, 0, 1);
        enc_.setBytes(&attn_args, sizeof(attn_args), 2);
        enc_.dispatchThreadgroups(MTL::Size(NS::UInteger{n_} * kQHeads, 1, 1),
                                  MTL::Size(kSimdWidth, 1, 1));

        enc_.setComputePipelineState(p_.attn_gate);
        enc_.setBuffer(b_.pregate, 0, 0);
        enc_.setBuffer(b_.q_gate, 0, 1);
        enc_.setBuffer(b_.gate_sig, 0, 2);
        enc_.setBuffer(b_.gated, 0, 3);
        dispatch_elementwise(enc_, n_ * kAttnOut);
        matmul(*w.out, b_.gated, b_.block_out);
    }

    void swiglu(MTL::Buffer *gate, MTL::Buffer *up, MTL::Buffer *y, std::uint32_t n) {
        const EltArgs args{n, 0.0F};
        enc_.setComputePipelineState(p_.swiglu);
        enc_.setBuffer(gate, 0, 0);
        enc_.setBuffer(up, 0, 1);
        enc_.setBuffer(y, 0, 2);
        enc_.setBytes(&args, sizeof(args), 3);
        dispatch_elementwise(enc_, n);
    }

    // encode_experts for the 8 choices of every token. x_share choices in a row read the same x.
    void experts(const Tensor &w, MTL::Buffer *x, MTL::Buffer *y, std::uint32_t x_share) {
        const ExpertBatchArgs args{static_cast<std::uint32_t>(w.ne[0]),
                                   static_cast<std::uint32_t>(w.ne[1]), x_share,
                                   static_cast<std::uint32_t>(w.nbytes / w.ne[2])};
        enc_.setComputePipelineState(p_.experts_batch);
        weights_.bind(enc_, w, 0);
        enc_.setBuffer(x, 0, 1);
        enc_.setBuffer(y, 0, 2);
        enc_.setBuffer(b_.order, 0, 3);
        enc_.setBuffer(b_.tiles, 0, 4);
        enc_.setBytes(&args, sizeof(args), 5);
        // The most tiles there can be. A full one takes kMaxTile choices, and each expert can have
        // one that is not full.
        const std::uint32_t n_choices = n_ * kExpertsUsed;
        const std::uint32_t most_tiles =
            std::min(n_choices, (n_choices / kMaxTile) + static_cast<std::uint32_t>(w.ne[2]));
        enc_.dispatchThreadgroups(MTL::Size(args.n_rows / kTileRows, most_tiles, 1),
                                  MTL::Size(NS::UInteger{kSimdGroups} * kSimdWidth, 1, 1));
    }

    // encode_layer_end.
    void end(const LayerWeights &w) {
        const auto n_experts = static_cast<std::uint32_t>(w.router->ne[1]);
        const RouterArgs router_args{n_experts, kExpertsUsed, kMinWeightSum};
        const TileArgs tile_args{n_experts, kMaxTile, kBatch};
        const EltArgs shexp_args{kEmbd, 0.0F};
        const CombineArgs combine_args{kEmbd, kExpertsUsed};
        post(streams_, b_.block_out, b_.combined);
        mix({weights_, *w.ffn_gamma, *w.ffn_down_inject, *w.ffn_up}, b_.combined);

        enc_.group("shared expert");
        matmul(*w.shexp_gate, b_.mixed, b_.sh_gate);
        matmul(*w.shexp_up, b_.mixed, b_.sh_up);
        swiglu(b_.sh_gate, b_.sh_up, b_.sh_swiglu, n_ * kShexpFf);
        matmul(*w.shexp_down, b_.sh_swiglu, b_.sh_out);
        matmul(*w.shexp_inp, b_.mixed, b_.sh_inp);
        enc_.setComputePipelineState(p_.shexp_gate_batch);
        enc_.setBuffer(b_.sh_out, 0, 0);
        enc_.setBuffer(b_.sh_inp, 0, 1);
        enc_.setBuffer(b_.sh_gated, 0, 2);
        enc_.setBytes(&shexp_args, sizeof(shexp_args), 3);
        dispatch_elementwise(enc_, n_ * kEmbd);

        enc_.group("router");
        matmul(*w.router, b_.mixed, b_.router_logits);
        enc_.setComputePipelineState(p_.moe_router_batch);
        enc_.setBuffer(b_.router_logits, 0, 0);
        enc_.setBuffer(b_.router_probs, 0, 1);
        enc_.setBuffer(b_.expert_ids, 0, 2);
        enc_.setBuffer(b_.expert_w, 0, 3);
        enc_.setBytes(&router_args, sizeof(router_args), 4);
        enc_.dispatchThreadgroups(MTL::Size(n_, 1, 1), MTL::Size(kSimdWidth, 1, 1));
        enc_.setComputePipelineState(p_.expert_order);
        enc_.setBuffer(b_.expert_ids, 0, 0);
        enc_.setBuffer(b_.order, 0, 1);
        enc_.setBuffer(b_.count, 0, 2);
        enc_.setBytes(&tile_args, sizeof(tile_args), 3);
        dispatch_elementwise(enc_, n_ * kExpertsUsed);
        enc_.setComputePipelineState(p_.expert_tiles);
        enc_.setBuffer(b_.count, 0, 0);
        enc_.setBuffer(b_.tiles, 0, 1);
        enc_.setBytes(&tile_args, sizeof(tile_args), 2);
        enc_.dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(kMaxExperts, 1, 1));

        enc_.group("experts");
        experts(*w.exp_gate, b_.mixed, b_.exp_gate, kExpertsUsed);
        experts(*w.exp_up, b_.mixed, b_.exp_up, kExpertsUsed);
        swiglu(b_.exp_gate, b_.exp_up, b_.exp_swiglu, n_ * kExpertsUsed * kExpertFf);
        experts(*w.exp_down, b_.exp_swiglu, b_.exp_down, 1);
        enc_.setComputePipelineState(p_.moe_combine_batch);
        enc_.setBuffer(b_.exp_down, 0, 0);
        enc_.setBuffer(b_.expert_w, 0, 1);
        enc_.setBuffer(b_.sh_gated, 0, 2);
        enc_.setBuffer(b_.ffn_out, 0, 3);
        enc_.setBytes(&combine_args, sizeof(combine_args), 4);
        dispatch_elementwise(enc_, n_ * kEmbd);

        post(b_.combined, b_.ffn_out, b_.streams);
        streams_ = b_.streams;
    }

    Encoder &enc_;
    const Pipelines &p_;
    const Weights &weights_;
    const BatchBuffers &b_;
    QsaStep t_;                         // pos is the first token's
    std::uint32_t n_;                   // tokens in the batch
    MTL::Buffer *streams_ = b_.streams; // what the next layer reads
};

// Writes the tensors after a layer's block, hc_combine to l_last (27 of them).
void dump_layer_end(qwen4::Dump &dump, int n, const LayerWeights &w, const LayerBuffers &b) {
    const auto n_experts = static_cast<std::int64_t>(w.router->ne[1]);
    dump.write(qwen4::layer_name("hc_combine", n), data(b.combined), {kStreams, kEmbd});
    dump_hc_mix(dump, n, b.ffn_mix);
    dump.write(qwen4::layer_name("ffn_moe_logits", n), data(b.router_logits), {n_experts});
    dump.write(qwen4::layer_name("ffn_moe_probs", n), data(b.router_probs), {n_experts});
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
    dump_layer_end(dump, n, layer.w, layer.b);
    dump.write(qwen4::layer_name("new_state", n), data(layer.db.gdn_state),
               {kVHeads, kHeadDim, kHeadDim});
}

// Writes a QSA layer's 57 tensors after n_tokens tokens.
// note(johnkimec): the repeats of norm are the attention blend, q, K, the pooled key, the indexer
// query, then the FFN blend. Metal runs the q and K norms before the indexer's, though
// build_layer_attn builds the indexer first.
void dump_layer(qwen4::Dump &dump, const QsaLayer &layer, std::uint32_t n_tokens) {
    const std::uint32_t n_cells = active_cells(n_tokens);
    const std::uint32_t n_rows = active_blocks(n_tokens);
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
    write("indexer_k", b.idx_k, {n_rows, 1, kIdxDim});
    write("indexer_q", b.idx_q, {kIdxHeads, kIdxDim});
    write("indexer_score", b.score, {n_rows});
    write("indexer_sel", b.mask, {n_cells});
    write("kq_mask_qsa", b.mask, {n_cells});
    write("attn_pregate", b.pregate, {kAttnOut});
    write("gate_reshaped", b.gate, {kAttnOut});
    write("gate_sigmoid", b.gate_sig, {kAttnOut});
    write("attn_gated", b.gated, {kAttnOut});
    write("attn_output", layer.b.block_out, {kEmbd});
    dump_layer_end(dump, layer.n, layer.w, layer.b);
}

// Writes the first n_tokens rows of a QSA layer's K and V caches, as fp32 and with llama.cpp's
// names.
void dump_caches(qwen4::Dump &dump, const QsaLayer &layer, std::uint32_t n_tokens) {
    std::vector<float> rows(std::size_t{n_tokens} * kKv);
    const auto write = [&](const char *name, MTL::Buffer *cache) {
        std::copy_n(static_cast<const _Float16 *>(cache->contents()), rows.size(), rows.begin());
        dump.write(name + std::to_string(layer.n), rows.data(), {n_tokens, kKv});
    };
    write("cache_k_l", layer.qb.k_cache);
    write("cache_v_l", layer.qb.v_cache);
}

// Writes PLE's tensors of layer 1. Its history is the first conv_state_at of the layer, so call
// this before dump_layer.
void dump_ple(qwen4::Dump &dump, const Ple &e) {
    dump.write(qwen4::layer_name("ple_gate", kPleLayer), data(e.gate), {kStreams, 1});
    dump.write(qwen4::layer_name("ple_gated_value", kPleLayer), data(e.gated), {kStreams, kEmbd});
    dump.write(qwen4::layer_name("conv_state_at", kPleLayer), e.hist_at.data(), {kHc, kPleHist});
    dump.write(qwen4::layer_name("ple_conv_out", kPleLayer), data(e.conv_out), {kStreams, kEmbd});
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

constexpr std::uint32_t kPickBlock = 1024; // logits per block in block_top_two

std::uint32_t blocks_of(std::uint64_t vocab) {
    return static_cast<std::uint32_t>((vocab + kPickBlock - 1) / kPickBlock);
}

// The two largest logits of a step. The first of equal ones wins, as in dump_llama. Same layout as
// Top2 in next.metal.
struct Top2 {
    std::uint32_t id = 0;
    std::uint32_t second_id = 0;
    float logit = -std::numeric_limits<float>::infinity();
    float second_logit = -std::numeric_limits<float>::infinity();
};

Top2 top_two(std::span<const float> logits) {
    // note(johnkimec): the largest of each block first, one maximum per lane, which the compiler
    // turns into vector code. only a block that beats the second best so far is searched, and there
    // are few of those among 248320 logits.
    constexpr std::size_t kBlock = 512;
    constexpr std::size_t kLanes = 16;
    Top2 t;
    for (std::size_t first = 0; first < logits.size(); first += kBlock) {
        const auto block = logits.subspan(first, std::min(kBlock, logits.size() - first));
        std::array<float, kLanes> top{};
        top.fill(-std::numeric_limits<float>::infinity());
        for (std::size_t i = 0; i + kLanes <= block.size(); i += kLanes) {
            for (std::size_t k = 0; k < kLanes; ++k) {
                top[k] = std::max(top[k], block[i + k]);
            }
        }
        // A last block that does not fill the lanes is always searched.
        if (block.size() % kLanes == 0 && *std::ranges::max_element(top) <= t.second_logit) {
            continue;
        }
        for (std::size_t i = 0; i < block.size(); ++i) {
            const auto id = static_cast<std::uint32_t>(first + i);
            if (block[i] > t.logit) {
                t.second_id = t.id;
                t.second_logit = t.logit;
                t.id = id;
                t.logit = block[i];
            } else if (block[i] > t.second_logit) {
                t.second_id = id;
                t.second_logit = block[i];
            }
        }
    }
    return t;
}

// What the GPU needs to pick the next token itself, and what it picked.
struct Picker {
    MTL::Buffer *blocks; // Top2 of each block of kPickBlock logits
    MTL::Buffer *hash;   // the PleHash
    MTL::Buffer *seen;   // uint32, all tokens so far
    MTL::Buffer *top;    // Top2 per step
};

Picker make_picker(const NewFloats &floats, const PleHash &hash, std::uint64_t vocab) {
    constexpr std::uint32_t kTopFloats = sizeof(Top2) / sizeof(float);
    const Picker p{
        .blocks = floats(blocks_of(vocab) * kTopFloats),
        .hash = floats(sizeof(PleHash) / sizeof(float)),
        .seen = floats(kMaxTokens + 1),
        .top = floats(kMaxTokens * kTopFloats),
    };
    if (p.hash != nullptr) {
        std::memcpy(p.hash->contents(), &hash, sizeof(hash));
    }
    return p;
}

// The step's two largest logits (to pick.top), and what the next step reads, the token and its PLE
// rows.
void encode_pick(Encoder &enc, const Pipelines &p, const Picker &pick, MTL::Buffer *logits,
                 std::uint64_t vocab, std::uint32_t step, MTL::Buffer *token, MTL::Buffer *rows) {
    const PickArgs args{static_cast<std::uint32_t>(vocab), blocks_of(vocab), step};
    enc.group("rest");
    enc.setComputePipelineState(p.block_top_two);
    enc.setBuffer(logits, 0, 0);
    enc.setBuffer(pick.blocks, 0, 1);
    enc.setBytes(&args, sizeof(args), 2);
    enc.dispatchThreadgroups(MTL::Size(args.n_blocks, 1, 1), MTL::Size(kSimdWidth, 1, 1));
    enc.setComputePipelineState(p.pick_next);
    enc.setBuffer(pick.blocks, 0, 0);
    enc.setBuffer(pick.hash, 0, 1);
    enc.setBuffer(pick.seen, 0, 2);
    enc.setBuffer(token, 0, 3);
    enc.setBuffer(rows, 0, 4);
    enc.setBuffer(pick.top, 0, 5);
    enc.setBytes(&args, sizeof(args), 6);
    enc.dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(kSimdWidth, 1, 1));
}

// Prints the tokens the engine generated next to the reference's. top holds the logits' top two
// after each step, and the last prompt token's give the first generated one. True if all match.
bool print_generated(std::span<const Top2> top, const RefTokens &ref) {
    std::size_t same = 0;
    std::printf("generated step   engine  reference   logit  second logit (token)      gap\n");
    for (std::size_t i = 0; i < ref.generated.size(); ++i) {
        const std::size_t step = ref.prompt.size() - 1 + i;
        const Top2 &t = top[step];
        const bool ok = t.id == ref.generated[i];
        same += ok ? 1 : 0;
        std::printf("%9zu %4zu %8u %10u %7.3f %7.3f (%6u) %12.5f%s\n", i, step, t.id,
                    ref.generated[i], t.logit, t.second_logit, t.second_id,
                    t.logit - t.second_logit, ok ? "" : "  DIFFERS");
    }
    std::printf("%zu of %zu generated tokens match\n", same, ref.generated.size());
    return same == ref.generated.size();
}

// What differs between the tiny and the real model, plus the two constants the kernels take.
struct Config {
    std::vector<bool> recurrent; // per layer, DeltaNet if true, else QSA
    std::uint32_t n_experts = 0;
    float eps = 0;       // of the RMS norms
    float freq_base = 0; // of RoPE
};

// Reads the config and checks every width the code has built in. Throws if the model does not fit.
Config read_config(const File &f) {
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
        f.get_uint("qwen4exp.expert_used_count") != kExpertsUsed ||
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
        throw std::runtime_error("not a qwen4exp model with the expected widths");
    }
    if (f.get_uints("qwen4exp.ple.layers") != std::vector<std::uint64_t>{kPleLayer}) {
        throw std::runtime_error("qwen4exp.ple.layers is not [1]");
    }
    const auto n_layers = f.get_uint("qwen4exp.block_count");
    const auto n_experts = f.get_uint("qwen4exp.expert_count");
    const auto recurrent = f.get_bools("qwen4exp.attention.recurrent_layers");
    const auto ratios = f.get_uints("qwen4exp.attention.compress_ratios");
    if (!n_layers || *n_layers <= kPleLayer || !recurrent || recurrent->size() != *n_layers ||
        !ratios || ratios->size() != *n_layers) {
        throw std::runtime_error("recurrent_layers or compress_ratios is not one entry per layer");
    }
    for (std::size_t i = 0; i < *n_layers; ++i) {
        // Only a QSA layer has a block size here.
        if (ratios->at(i) != (recurrent->at(i) ? 0 : kIdxBlock)) {
            throw std::runtime_error("compress_ratios of layer " + std::to_string(i) +
                                     " is not 0 for DeltaNet or 4 for QSA");
        }
    }
    if (!n_experts || *n_experts < kExpertsUsed || *n_experts > kMaxExperts ||
        *n_experts % 4 != 0) {
        throw std::runtime_error("expert_count is not a multiple of 4 from 8 to 256");
    }
    const std::optional<double> rope_base = f.get_float("qwen4exp.rope.freq_base");
    const std::optional<double> eps = f.get_float("qwen4exp.attention.layer_norm_rms_epsilon");
    if (!rope_base || !eps) {
        throw std::runtime_error("no rope.freq_base or attention.layer_norm_rms_epsilon");
    }
    return Config{
        .recurrent = *recurrent,
        .n_experts = static_cast<std::uint32_t>(*n_experts),
        .eps = static_cast<float>(*eps),
        .freq_base = static_cast<float>(*rope_base),
    };
}

// The command line.
struct Options {
    std::string model;
    std::filesystem::path refs;
    std::filesystem::path out;
    bool generate = false;
    bool ref_f16_inputs = false;
    bool batch = true; // with generate, read the prompt in batches of up to kBatch tokens
    bool profile = false;
    bool profile_kernels = false;
    std::optional<std::vector<std::uint32_t>> dump_layers; // empty for no dumps
    bool dump_generated = false; // dump from the prompt's last token on, not every step
};

// "0,3" as {0, 3} and "none" as {}. nullopt if text is neither.
std::optional<std::vector<std::uint32_t>> parse_layers(std::string_view text) {
    std::vector<std::uint32_t> out;
    if (text == "none") {
        return out;
    }
    const char *at = text.data();
    const char *end = at + text.size();
    while (true) {
        std::uint32_t n = 0;
        const auto [next, err] = std::from_chars(at, end, n);
        if (err != std::errc{}) {
            return std::nullopt;
        }
        out.push_back(n);
        if (next == end) {
            return out;
        }
        if (*next != ',') {
            return std::nullopt;
        }
        at = next + 1;
    }
}

// nullopt if the arguments are wrong.
std::optional<Options> parse_options(std::span<char *const> args) {
    Options o;
    std::vector<std::string> paths;
    for (const std::string_view a : args.subspan(1)) {
        if (a == "--generate") {
            o.generate = true;
        } else if (a == "--no-batch") {
            o.batch = false;
        } else if (a == "--profile" || a == "--profile=kernels") {
            o.profile = true;
            o.profile_kernels = a != "--profile";
        } else if (a == "--ref-f16-inputs") {
            o.ref_f16_inputs = true;
        } else if (a == "--dump-generated") {
            o.dump_generated = true;
        } else if (constexpr std::string_view kFlag = "--dump-layers="; a.starts_with(kFlag)) {
            o.dump_layers = parse_layers(a.substr(kFlag.size()));
            if (!o.dump_layers) {
                return std::nullopt;
            }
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
        std::fprintf(stderr,
                     "usage: bringup model.gguf refs_dir out_dir"
                     " [--generate [--no-batch] | --ref-f16-inputs] [--dump-layers=0,3 | none]"
                     " [--dump-generated] [--profile[=kernels]]\n");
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
        return qwen4::die(("the caches hold " + std::to_string(kMaxTokens) +
                           " tokens and this run needs " + std::to_string(n_steps))
                              .c_str());
    }
    if (!generate) {
        tokens.insert(tokens.end(), ref.generated.begin(),
                      ref.generated.begin() + static_cast<std::ptrdiff_t>(n_steps - tokens.size()));
    }
    const Model f = Model::open(opts->model);
    const Config config = read_config(f.meta());
    const std::size_t n_layers = config.recurrent.size();
    // Which layers to dump. All of the tiny model's 4 if not told, none of the real one's 40.
    std::vector<bool> dump_layer_n(n_layers, !opts->dump_layers && n_layers <= kDumpAllLayers);
    for (const std::uint32_t n : opts->dump_layers.value_or(std::vector<std::uint32_t>{})) {
        if (n >= n_layers) {
            return qwen4::die(("no layer " + std::to_string(n) + " to dump").c_str());
        }
        dump_layer_n[n] = true;
    }
    const bool dumping = std::ranges::find(dump_layer_n, true) != dump_layer_n.end();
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

    using qwen4::gguf::Type;
    // The final 4 -> 1 mix and the LM head.
    const Tensor &head_gamma = need(f, "output_hc_norm.weight", Type::F32, kHc, 1);
    const Tensor &head_down = need(f, "output_hc_down.weight", Type::BF16, kHc, kLowRank);
    const Tensor &head_up = need(f, "output_hc_up.weight", Type::BF16, kLowRank, kHc);
    const Tensor &output_w = need(f, "output.weight", Type::Q8_0, kEmbd, vocab);
    std::printf("%s: %zu layers, %u experts, %llu-token vocab, %zu steps\n", f.meta().path.c_str(),
                n_layers, config.n_experts, static_cast<unsigned long long>(vocab), n_steps);

    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    MTL::Device *device = MTL::CreateSystemDefaultDevice();
    if (device == nullptr) {
        return qwen4::die("no Metal device");
    }
    std::vector<MTL::ComputePipelineState *> pipelines; // all of them, to check and release
    std::optional<qwen4::Profile> profile;
    if (opts->profile) {
        profile.emplace(device, opts->profile_kernels);
    }
    qwen4::AccessMap access; // what each pipeline reads and writes
    const auto load = [&](const char *file, const char *kernel) {
        qwen4::Access a;
        MTL::ComputePipelineState *pso =
            pipelines.emplace_back(qwen4::make_pipeline(device, file, kernel, &a));
        access[pso] = a;
        if (profile) {
            profile->name(pso, kernel);
        }
        return pso;
    };
    const Pipelines p{
        .embed = load("embed.metal", "embed_q8_0"),
        .rms_norm = load("rms_norm.metal", "rms_norm"),
        .mul = load("elementwise.metal", "mul_f32"),
        .scale = load("elementwise.metal", "scale_f32"),
        .matvec = load("q8_0_matvec.metal", "q8_0_matvec_r1"),
        .hc_norm = load("hc.metal", "hc_norm"),
        .hc_down_q8_0 = load("hc.metal", "hc_down_q8_0"),
        .hc_down_bf16 = load("hc.metal", "hc_down_bf16"),
        .hc_up_mix_q8_0 = load("hc.metal", "hc_up_mix_q8_0"),
        .hc_up_mix_bf16 = load("hc.metal", "hc_up_mix_bf16"),
        .bf16_matvec = load("bf16_matvec.metal", "bf16_matvec_r1"),
        .gdn_gates = load("deltanet.metal", "gdn_gates"),
        .gdn_conv_norm = load("deltanet.metal", "gdn_conv_norm"),
        .gdn_recurrent = load("deltanet.metal", "gdn_recurrent"),
        .gdn_norm_gate = load("deltanet.metal", "gdn_norm_gate"),
        .hc_post = load("hc.metal", "hc_post"),
        .hc_post_norm = load("hc.metal", "hc_post_norm"),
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
        .qsa_attn_merge = load("qsa.metal", "qsa_attn_merge"),
        .attn_gate = load("qsa.metal", "attn_gate"),
        .matvec_r8 = load("q8_0_matvec.metal", "q8_0_matvec_r8"),
        .block_top_two = load("next.metal", "block_top_two"),
        .pick_next = load("next.metal", "pick_next"),
        .rms_norm_mul_1 = load("rms_norm.metal", "rms_norm_mul_1"),
        .rms_norm_mul_8 = load("rms_norm.metal", "rms_norm_mul_8"),
        .matmul_q8_0 = load("matmul.metal", "matmul_q8_0"),
        .matmul_bf16 = load("matmul.metal", "matmul_bf16"),
        .matmul_f32 = load("matmul.metal", "matmul_f32"),
        .matmul_q8_0_wide = load("matmul.metal", "matmul_q8_0_wide"),
        .matmul_bf16_wide = load("matmul.metal", "matmul_bf16_wide"),
        .matmul_q8_0_wide_one_sum = load("matmul.metal", "matmul_q8_0_wide_one_sum"),
        .matmul_bf16_wide_one_sum = load("matmul.metal", "matmul_bf16_wide_one_sum"),
        .embed_batch = load("embed.metal", "embed_batch"),
        .hc_low_batch = load("hc.metal", "hc_low_batch"),
        .hc_mix_batch = load("hc.metal", "hc_mix_batch"),
        .hc_post_batch = load("hc.metal", "hc_post_batch"),
        .gdn_gates_batch = load("deltanet.metal", "gdn_gates_batch"),
        .gdn_conv_batch = load("deltanet.metal", "gdn_conv_batch"),
        .gdn_recurrent_batch = load("deltanet.metal", "gdn_recurrent_batch"),
        .gdn_out_gate_batch = load("deltanet.metal", "gdn_out_gate_batch"),
        .shexp_gate_batch = load("ffn.metal", "shexp_gate_batch"),
        .moe_router_batch = load("ffn.metal", "moe_router_batch"),
        .expert_order = load("ffn.metal", "expert_order"),
        .expert_tiles = load("ffn.metal", "expert_tiles"),
        .experts_batch = load("q4k_matvec.metal", "q4k_experts_batch"),
        .moe_combine_batch = load("ffn.metal", "moe_combine_batch"),
        .ple_gate_batch = load("ple.metal", "ple_gate_batch"),
        .ple_conv_batch = load("ple.metal", "ple_conv_batch"),
        .rope_batch = load("qsa.metal", "rope_batch"),
        .indexer_store_batch = load("qsa.metal", "indexer_store_batch"),
        .indexer_pool_batch = load("qsa.metal", "indexer_pool_batch"),
        .indexer_store_pool_batch = load("qsa.metal", "indexer_store_pool_batch"),
        .qsa_attn_batch = load("qsa.metal", "qsa_attn_batch"),
    };
    if (std::ranges::find(pipelines, nullptr) != pipelines.end()) {
        return 1;
    }
    MTL::CommandQueue *queue = device->newCommandQueue();
    std::vector<MTL::Buffer *> buffers; // all of them, to check and release
    Weights weights;
    for (const File &shard : f.shards) {
        weights.shards.push_back(buffers.emplace_back(
            qwen4::new_no_copy_buffer(device, shard.map.data(), shard.map.mapped_size())));
    }
    const NewFloats floats = [&](std::uint32_t n) {
        return buffers.emplace_back(
            device->newBuffer(std::size_t{n} * sizeof(float), MTL::ResourceStorageModeShared));
    };
    MTL::Buffer *token = floats(1); // one uint32
    MTL::Buffer *x = floats(kEmbd);
    MTL::Buffer *streams = floats(kHc); // hc_init, layer 0's input
    Ple ple = make_ple(f, floats);
    const PleHash ple_hash = read_ple_hash(f.meta(), ple.table.ne[1]);
    std::vector<Layer> layers;
    for (std::size_t i = 0; i < n_layers; ++i) {
        const int n = static_cast<int>(i);
        if (config.recurrent[i]) {
            layers.emplace_back(make_deltanet_layer(f, n, config.n_experts, floats));
            continue;
        }
        QsaLayer layer = make_qsa_layer(f, n, config.n_experts, floats);
        if (opts->ref_f16_inputs) {
            layer.qb.f16 = f16_input_buffers(floats);
        }
        layers.emplace_back(layer);
    }
    const HcMixBuffers head_mix = mix_buffers(floats); // norm, hc_norm, hc_gate, result_norm
    MTL::Buffer *logits = floats(static_cast<std::uint32_t>(vocab));
    const Picker pick = make_picker(floats, ple_hash, vocab);
    std::optional<BatchBuffers> batch;
    if (generate && opts->batch) {
        batch = batch_buffers(floats, config.n_experts);
    }
    // Where a batch leaves attn_pregate of all its tokens, for each dumped QSA layer. nullptr for
    // the others and for the last layer, which works it out for one token only.
    std::vector<MTL::Buffer *> pregate_copy(n_layers, nullptr);
    for (std::size_t i = 0; generate && i + 1 < n_layers; ++i) {
        if (dump_layer_n[i] && std::holds_alternative<QsaLayer>(layers[i])) {
            pregate_copy[i] = floats(kBatch * kAttnOut);
        }
    }
    if (std::ranges::find(buffers, nullptr) != buffers.end()) {
        return qwen4::die("buffer allocation failed");
    }

    // The weights and buffers mapped for the GPU now, not when the first command buffer uses them.
    // note(johnkimec): llama.cpp does the same while it loads a model (ggml_metal_buffer_rset_init
    // in ggml-metal-device.m), so its prompt time does not include this either.
    const auto map_start = std::chrono::steady_clock::now();
    MTL::ResidencySet *resident = qwen4::make_resident(device, buffers);
    if (resident == nullptr) {
        return 1;
    }
    queue->addResidencySet(resident);
    const std::chrono::duration<double, std::milli> map_ms =
        std::chrono::steady_clock::now() - map_start;

    const EmbedArgs embed_args{kEmbd, kStreams};
    const float eps = config.eps;
    const HcMixWeights head_mix_w{weights, head_gamma, head_down, head_up, 0};
    MTL::Buffer *last_streams = nullptr; // the last layer's output
    // A QSA layer at position pos. Its arguments, cache offsets and sizes are the only things that
    // change from token to token.
    std::vector<std::size_t> layer_first(n_layers); // each layer's first dispatch
    std::vector<LayerLinks> layer_links(n_layers);
    const auto encode_qsa_layer = [&](Encoder &enc, const QsaLayer &layer, const LayerLinks &links,
                                      std::uint32_t pos) {
        encode_layer(enc, p, weights, layer, links,
                     {.eps = eps, .freq_base = config.freq_base, .pos = pos});
    };
    // The output norm is a blend without inject rows. Then the LM head, a vocab-long matvec. in is
    // nullptr if the last layer did the blend's norm.
    const auto encode_head = [&](Encoder &enc, MTL::Buffer *in) {
        encode_hc_mix(enc, p, head_mix_w, in, head_mix, eps);
        enc.group("LM head");
        encode_matvec<8>(enc, p.matvec_r8, weights, output_w, head_mix.mixed, logits, kEmbd,
                         static_cast<std::uint32_t>(vocab));
    };
    const auto encode = [&](Encoder &enc) {
        enc.group("rest");
        // Embedding: x, and the streams as 4 copies of it (hc_init).
        enc.setComputePipelineState(p.embed);
        weights.bind(enc, *embd, 0);
        enc.setBuffer(token, 0, 1);
        enc.setBuffer(x, 0, 2);
        enc.setBuffer(streams, 0, 3);
        enc.setBytes(&embed_args, sizeof(embed_args), 4);
        enc.dispatchThreads(MTL::Size(kEmbd, 1, 1), MTL::Size(256, 1, 1));

        MTL::Buffer *in = streams; // each layer's input, the output of the one before
        for (std::size_t i = 0; i < n_layers; ++i) {
            if (i == kPleLayer) {
                encode_ple(enc, p, weights, ple, in, eps);
                in = ple.streams;
            }
            layer_first[i] = enc.size();
            // PLE changes the streams between two layers, so a norm before it would be of no use.
            layer_links[i] = {.in = in, .normed = i > 0 && i != kPleLayer, .next = std::nullopt};
            if (i + 1 == n_layers) {
                layer_links[i].next = NextBlend{&head_gamma, &head_mix};
            } else if (i + 1 != kPleLayer) {
                layer_links[i].next = std::visit(
                    [](const auto &l) { return NextBlend{l.w.attn_gamma, &l.b.attn_mix}; },
                    layers[i + 1]);
            }
            if (const auto *deltanet = std::get_if<DeltaNetLayer>(&layers[i])) {
                encode_layer(enc, p, weights, *deltanet, layer_links[i], eps);
                in = deltanet->b.out;
            } else {
                const auto &qsa = std::get<QsaLayer>(layers[i]);
                encode_qsa_layer(enc, qsa, layer_links[i], 0);
                in = qsa.b.out;
            }
        }
        last_streams = in;

        encode_head(enc, nullptr);
    };

    // Every step's dispatches, recorded once for position 0.
    Encoder plan(access);
    encode(plan);
    // note(johnkimec): the GPU picks the tokens only when nothing is dumped or profiled, since both
    // need the CPU between two steps. --no-batch keeps the CPU's pick too, so real-check runs both.
    const bool gpu_picks = generate && opts->batch && !dumping && !profile;
    const std::size_t pick_first = plan.size();
    const auto encode_step_pick = [&](std::uint32_t pos) {
        encode_pick(plan, p, pick, logits, vocab, pos, token, ple.row_ids);
    };
    if (gpu_picks) {
        encode_step_pick(0);
    }
    qwen4::Profile *const prof = profile ? &*profile : nullptr;
    // The command buffer of one step. A step's number is its token's position.
    const auto encode_step = [&](std::size_t step) {
        const auto pos = static_cast<std::uint32_t>(step);
        for (std::size_t i = 0; i < n_layers; ++i) {
            if (const auto *qsa = std::get_if<QsaLayer>(&layers[i])) {
                plan.rewrite(layer_first[i]);
                encode_qsa_layer(plan, *qsa, layer_links[i], pos);
            }
        }
        if (gpu_picks) {
            plan.rewrite(pick_first);
            encode_step_pick(pos);
        }
        plan.end_rewrite();
        return qwen4::encode_pass(queue, plan, prof);
    };

    qwen4::Dump dump(dumping ? opts->out : std::filesystem::path());
    const auto write_dump = [&](int step) {
        dump.step(step);
        dump.write("model.input_embed", data(x), {kEmbd});
        dump.write("ple_embd", data(ple.embd), {kPleEmbd});
        dump.write("hc_init", data(streams), {kStreams, kEmbd});
        for (std::size_t i = 0; i < n_layers; ++i) {
            if (!dump_layer_n[i]) {
                continue;
            }
            if (i == kPleLayer) {
                dump_ple(dump, ple);
            }
            if (const auto *deltanet = std::get_if<DeltaNetLayer>(&layers[i])) {
                dump_layer(dump, *deltanet);
            } else {
                dump_layer(dump, std::get<QsaLayer>(layers[i]),
                           static_cast<std::uint32_t>(step) + 1);
            }
        }
        dump.write("h_nextn", data(last_streams), {kHc});
        dump.write("norm", data(head_mix.norm), {kStreams, kEmbd});
        dump.write("hc_norm", data(head_mix.hc_norm), {kHc});
        dump.write("hc_gate", data(head_mix.gate), {kHc});
        dump.write("result_norm", data(head_mix.mixed), {kEmbd});
        const auto n_vocab = static_cast<std::int64_t>(vocab);
        dump.write("result_output", data(logits), {n_vocab});
        dump.write("logits", data(logits), {n_vocab});
    };

    // With the dump of the prompt's last token, for each dumped QSA layer: the K and V caches, and
    // attn_pregate of every prompt token as prompt_attn_pregate.
    std::vector<std::vector<float>> prompt_pregate(n_layers);
    const auto write_prompt = [&] {
        const auto n_tokens = static_cast<std::uint32_t>(ref.prompt.size());
        for (std::size_t i = 0; i < n_layers; ++i) {
            if (const auto *qsa = std::get_if<QsaLayer>(&layers[i]);
                qsa != nullptr && dump_layer_n[i]) {
                dump_caches(dump, *qsa, n_tokens);
            }
            if (pregate_copy[i] != nullptr) {
                dump.write(qwen4::layer_name("prompt_attn_pregate", static_cast<int>(i)),
                           prompt_pregate[i].data(), {n_tokens, kAttnOut});
            }
        }
    };

    std::vector<Top2> top; // after each step
    const auto start = std::chrono::steady_clock::now();
    std::size_t first = 0; // the first step that runs on its own
    // The batches of the prompt. top has no entry for their tokens, except for the last one of the
    // prompt.
    while (batch && ref.prompt.size() - first >= kBatchMin) {
        const std::size_t left = ref.prompt.size() - first;
        const std::size_t n = std::min<std::size_t>(kBatch, left);
        const bool last = n == left;
        const auto pos = static_cast<std::uint32_t>(first);
        std::memcpy(batch->tokens->contents(), &tokens[first], n * sizeof(std::uint32_t));
        for (std::size_t t = 0; t < n; ++t) {
            const auto rows = ple_rows(ple_hash, std::span(tokens).first(first + t + 1));
            std::memcpy(static_cast<char *>(batch->ple_rows->contents()) + (t * sizeof(rows)),
                        rows.data(), sizeof(rows));
        }
        Encoder enc(access);
        BatchEncoder b(enc, p, weights, *batch,
                       {.eps = eps, .freq_base = config.freq_base, .pos = pos},
                       static_cast<std::uint32_t>(n));
        b.embed(*embd);
        for (std::size_t i = 0; i < n_layers; ++i) {
            if (i == kPleLayer) {
                b.ple(ple);
            }
            if (i + 1 < n_layers) {
                b.layer(layers[i], pregate_copy[i]);
            } else {
                b.last_layer(layers[i], last);
            }
        }
        first += n;
        if (last) {
            // The last token's streams to where the one-token path has them.
            const EltArgs copy_args{kHc, 1.0F};
            enc.setComputePipelineState(p.scale);
            enc.setBuffer(batch->streams, std::size_t{b.last_row()} * kHc * sizeof(float), 0);
            enc.setBuffer(last_streams, 0, 1);
            enc.setBytes(&copy_args, sizeof(copy_args), 2);
            dispatch_elementwise(enc, kHc);
            encode_head(enc, last_streams);
        }
        if (qwen4::run_pass(qwen4::encode_pass(queue, enc, prof), [] {}, prof) < 0) {
            return 1;
        }
        for (std::size_t i = 0; i < n_layers; ++i) {
            if (pregate_copy[i] != nullptr) {
                std::copy_n(data(pregate_copy[i]), n * kAttnOut,
                            std::back_inserter(prompt_pregate[i]));
            }
        }
        top.resize(first);
        if (last) {
            top.back() = top_two(std::span(data(logits), vocab));
            if (dumping) {
                dump.step(static_cast<int>(first - 1));
                dump.write("logits", data(logits), {static_cast<std::int64_t>(vocab)});
                write_prompt();
            }
        }
    }
    double prompt_ms = 0;
    // Time spent on the generated tokens that are fed back in, dumps left out.
    std::chrono::duration<double, std::milli> decode_ms{0};
    double decode_gpu_ms = 0;
    MTL::CommandBuffer *next = nullptr; // the next step, already encoded
    const auto prompt_done = [&] {
        const std::chrono::duration<double, std::milli> ms =
            std::chrono::steady_clock::now() - start;
        prompt_ms = ms.count();
    };
    if (first == ref.prompt.size()) {
        prompt_done();
    }
    for (std::size_t step = first; step < n_steps; ++step) {
        if (profile && step == ref.prompt.size()) {
            if (batch) {
                std::printf("the prompt, per command buffer (a batch or a token)\n");
                profile->print();
            }
            profile->clear(); // the prompt's first steps read weights from the SSD
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (step == tokens.size()) {
            tokens.push_back(top.back().id); // only when generating
        }
        std::memcpy(token->contents(), &tokens[step], sizeof(std::uint32_t));
        // note(johnkimec): hashed on the CPU as llama.cpp does. it needs only the token ids, which
        // the CPU has before the step starts.
        const auto rows = ple_rows(ple_hash, std::span(tokens).first(step + 1));
        std::memcpy(ple.row_ids->contents(), rows.data(), sizeof(rows));
        if (gpu_picks && step >= ref.prompt.size()) {
            // The rest of the tokens. Each step reads what the one before picked, so it is queued
            // while that one runs.
            // note(johnkimec): with the CPU in between, the GPU waited 0.7 ms per token, mostly for
            // the driver to start the next command buffer.
            std::ranges::copy(tokens, static_cast<std::uint32_t *>(pick.seen->contents()));
            MTL::CommandBuffer *running = encode_step(step);
            running->commit();
            for (; step < n_steps; ++step) {
                MTL::CommandBuffer *queued = nullptr;
                if (step + 1 < n_steps) {
                    queued = encode_step(step + 1);
                    queued->commit();
                }
                const double gpu_ms = qwen4::finish_pass(running, nullptr);
                if (gpu_ms < 0) {
                    return 1;
                }
                decode_gpu_ms += gpu_ms;
                top.push_back(static_cast<const Top2 *>(pick.top->contents())[step]);
                running = queued;
            }
            decode_ms += std::chrono::steady_clock::now() - t0;
            break;
        }
        // The states before this token, for the dump.
        for (std::size_t i = 0; i < n_layers; ++i) {
            if (auto *deltanet = std::get_if<DeltaNetLayer>(&layers[i]);
                deltanet != nullptr && dump_layer_n[i]) {
                copy_states(*deltanet);
            }
        }
        if (dump_layer_n[kPleLayer]) {
            std::memcpy(ple.hist_at.data(), ple.hist->contents(),
                        ple.hist_at.size() * sizeof(float));
        }
        if (opts->ref_f16_inputs) {
            for (const Layer &layer : layers) {
                if (const auto *qsa = std::get_if<QsaLayer>(&layer)) {
                    load_f16_inputs(opts->refs / qwen4::step_name(static_cast<int>(step)), qsa->n,
                                    qsa->qb.f16);
                }
            }
        }
        // note(johnkimec): the next step is encoded while the GPU runs this one. it needs only its
        // position, since the token and the PLE rows are read from buffers when it starts. a
        // profile reads one step's timestamps before it can take the next one's.
        MTL::CommandBuffer *cb = next != nullptr ? next : encode_step(step);
        next = nullptr;
        const double gpu_ms = qwen4::run_pass(
            cb,
            [&] {
                if (prof == nullptr && step + 1 < n_steps) {
                    next = encode_step(step + 1);
                }
            },
            prof);
        if (gpu_ms < 0) {
            return 1;
        }
        top.push_back(top_two(std::span(data(logits), vocab)));
        if (step + 1 == ref.prompt.size()) {
            prompt_done();
        }
        if (step >= ref.prompt.size()) {
            decode_ms += std::chrono::steady_clock::now() - t0;
            decode_gpu_ms += gpu_ms;
        }
        for (std::size_t i = 0; step < ref.prompt.size() && i < n_layers; ++i) {
            if (pregate_copy[i] != nullptr) {
                std::copy_n(data(std::get<QsaLayer>(layers[i]).qb.pregate), kAttnOut,
                            std::back_inserter(prompt_pregate[i]));
            }
        }
        if (!opts->dump_generated || step + 1 >= ref.prompt.size()) {
            write_dump(static_cast<int>(step));
            if (generate && step + 1 == ref.prompt.size()) {
                write_prompt();
            }
        }
    }
    if (dumping) {
        std::printf("wrote %zu steps to %s\n", n_steps, opts->out.c_str());
    }
    const bool same = !generate || print_generated(top, ref);
    std::printf("mapping the weights: %.0f ms, before the prompt\n", map_ms.count());
    std::printf("prompt: %.1f tok/s over %zu tokens, %zu of them in batches of up to %u\n",
                static_cast<double>(ref.prompt.size()) * 1e3 / prompt_ms, ref.prompt.size(), first,
                kBatch);
    if (n_steps > ref.prompt.size()) {
        const auto n = static_cast<double>(n_steps - ref.prompt.size());
        std::printf("decode: %.1f tok/s over %.0f tokens, %.2f ms per token, %.2f ms of it GPU\n",
                    n * 1e3 / decode_ms.count(), n, decode_ms.count() / n, decode_gpu_ms / n);
    }
    if (profile) {
        profile->print();
    }

    resident->endResidency();
    resident->release();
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
