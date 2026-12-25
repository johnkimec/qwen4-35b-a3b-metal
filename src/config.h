// The model's widths, the engine's limits, and what differs between the tiny and the real model.
#pragma once

#include "gguf.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen4 {

// note(johnkimec): widths are the same in the tiny and the real model. read_config checks them
// against the GGUF.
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
constexpr std::uint32_t kQHeads = 16;                      // qwen4exp.attention.head_count
constexpr std::uint32_t kKvHeads = 2;                      // qwen4exp.attention.head_count_kv
constexpr std::uint32_t kAttnDim = 256;                    // qwen4exp.attention.key_length
constexpr std::uint32_t kAttnOut = kQHeads * kAttnDim;     // 4096 floats
constexpr std::uint32_t kQFull = 2 * kAttnOut;             // query and gate, 8192 floats
constexpr std::uint32_t kKv = kKvHeads * kAttnDim;         // K or V of one token, 512 floats
constexpr std::uint32_t kRopeDims = 64;                    // qwen4exp.rope.dimension_count
constexpr std::uint32_t kIdxHeads = 4;                     // attention.indexer.head_count
constexpr std::uint32_t kIdxDim = 128;                     // attention.indexer.key_length
constexpr std::uint32_t kIdxTopK = 2048;                   // attention.indexer.top_k, tokens
constexpr std::uint32_t kIdxBlock = 4;                     // attention.compress_ratios
constexpr std::uint32_t kIdxQuery = kIdxHeads * kIdxDim;   // 512 floats
constexpr std::uint32_t kTopBlocks = kIdxTopK / kIdxBlock; // blocks a token reads, 512
// Up to this many tokens every block is among the kTopBlocks best, so none is ranked. After it the
// indexer picks them, and the steps from there on use kernels of their own.
constexpr std::uint32_t kKeepAll = kIdxTopK;
// The most tokens an engine can be made for, and how many it is made for if not told.
constexpr std::uint32_t kMaxLength = 32768;
constexpr std::uint32_t kDefaultLength = 16384;
// A step up to kKeepAll only looks at the rows in use, in steps of 256 cells and 64 blocks. These
// are the lengths of llama.cpp's mask and block list, and of the dumps at any length.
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
constexpr std::uint32_t kIdxRows = active_blocks(kKeepAll); // 576

constexpr int kPleLayer = 1;              // the only entry of qwen4exp.ple.layers
constexpr std::uint32_t kPleNgram = 3;    // qwen4exp.ple.ngram_size, tokens hashed together
constexpr std::uint32_t kPlePerNgram = 8; // qwen4exp.ple.heads_per_ngram
constexpr std::uint32_t kPleHeads = (kPleNgram - 1) * kPlePerNgram; // 8 for 2-grams, 8 for 3-grams
constexpr std::uint32_t kPleHeadDim = 128;                    // embedding_length_per_layer_input
constexpr std::uint32_t kPleEmbd = kPleHeads * kPleHeadDim;   // 2048 floats
constexpr std::uint32_t kPleRowBytes = kPleHeadDim / 32 * 18; // one IQ4_NL row of the table, 72 B
constexpr std::uint32_t kPleRowFloats = kPleRowBytes / 4;     // the room a buffer needs for one
constexpr std::uint32_t kPleTaps = 4;                         // qwen4exp.ple.conv_kernel
// The conv is dilated by the n-gram size, so it reads back 3, 6 and 9 tokens.
constexpr std::uint32_t kPleHist = (kPleTaps - 1) * kPleNgram;
constexpr float kPleMinAbs = 1e-6F; // clamp under the gate's square root, build_ple

// A prompt is read in batches of this many tokens. What is left goes in one
// smaller batch, or one token at a time if it is less than kBatchMin.
//
// note(johnkimec): more tokens share more experts. an expert used in a batch has 11.7 choices on
// average with 256 tokens and 19.1 with 512, on a prompt of 1048 tokens.
constexpr std::uint32_t kBatch = 512;
// note(johnkimec): a batch of 4 takes as long as 4 tokens one at a time, about 100 ms as the first
// of a prompt, and one of 5 or more is faster.
constexpr std::uint32_t kBatchMin = 5;
// note(johnkimec): only the last batch of a prompt is smaller. so every batch starts at a multiple
// of kBatch, where an indexer block and a step of cells start. all its tokens get the active cells
// of its last one. for the earlier tokens the cells after their own add nothing, see
// qsa_attn_batch.
static_assert(kBatch % kCellStep == 0 && kKeepAll % kBatch == 0);
static_assert(kBatch % kIdxBlock == 0);
// Rows of the caches of an engine for max_tokens tokens, one per token. Whole batches.
constexpr std::uint32_t cache_cells(std::uint32_t max_tokens) {
    return round_up(max_tokens, kBatch);
}

// What differs between the tiny and the real model, plus the two constants the kernels take.
struct Config {
    std::vector<bool> recurrent; // per layer, DeltaNet if true, else QSA
    std::uint32_t n_experts = 0;
    float eps = 0;       // of the RMS norms
    float freq_base = 0; // of RoPE
};

// Reads the config and checks every width the code has built in. Throws if the model does not fit.
Config read_config(const gguf::File &f);

} // namespace qwen4
