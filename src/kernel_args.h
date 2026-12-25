// What the kernels and the code that calls them share: the arguments, and how the work is split.
#pragma once

#include "config.h"

#include <array>
#include <cstdint>
#include <limits>

namespace qwen4 {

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
// qsa_attn_top. A token reads kTopBlocks blocks and up to 3 cells after the last full one, in
// chunks of 32 cells. A SIMD group takes this many chunks, one of them alone or 4 in a batch.
// note(johnkimec): 1 so that a single token fills the GPU (130 SIMD groups), 4 so that a batch
// leaves less for the merge.
constexpr std::uint32_t kTopChunks = (kTopBlocks * kIdxBlock / kAttnChunk) + 1; // 65
constexpr std::uint32_t kTopRunBatch = 4;
// Parts per query for qsa_attn_merge, which reads 8 at a time.
constexpr std::uint32_t top_parts(std::uint32_t run) {
    return round_up((kTopChunks + run - 1) / run, 8);
}
static_assert(top_parts(kTopRunBatch) <= kKeepAll / kAttnChunk);
// Tokens of a batch that attention and its merge go through at a time, so that attn_parts only has
// to hold theirs.
// note(johnkimec): with all 512 tokens at once it was 545 MB, more than all other buffers of a
// batch together. now 68 MB.
constexpr std::uint32_t kAttnRun = 64;
static_assert(kAttnRun % kAttnTokens == 0);
constexpr std::uint32_t kScoreChunk = 32;  // blocks per SIMD group in indexer_scores
constexpr std::uint32_t kTopThreads = 256; // per token in top_blocks
constexpr std::uint32_t kBatchStep = 32;   // tokens per matmul threadgroup
static_assert(kBatch % kBatchStep == 0);
constexpr std::uint32_t kMaxTile = 32; // most choices of one expert in a tile, see q4k_matvec.metal
constexpr std::uint32_t kPickBlock = 1024; // logits per block in block_top_two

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
    std::uint32_t n_cells;
    float scale;
    float eps;
    std::uint32_t n_rot;
    float freq_base;
};

// Same layout as AttnArgs in qsa.metal.
struct AttnArgs {
    std::uint32_t n_heads;
    std::uint32_t n_kv_heads;
    std::uint32_t head_dim;
    std::uint32_t n_cells;
    float scale;
};

// Same layout as TopArgs in qsa.metal.
struct TopArgs {
    std::uint32_t pos;
    std::uint32_t row;
    std::uint32_t run;
    std::uint32_t n_parts;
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

// The two largest logits of a step. The first of equal ones wins, as in dump_llama. Same layout as
// Top2 in next.metal.
struct Top2 {
    std::uint32_t id = 0;
    std::uint32_t second_id = 0;
    float logit = -std::numeric_limits<float>::infinity();
    float second_logit = -std::numeric_limits<float>::infinity();
};

} // namespace qwen4
