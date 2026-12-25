#include "encode.h"

#include <algorithm>
#include <cmath>
#include <variant>

namespace qwen4 {

void dispatch_elementwise(Encoder &enc, std::uint32_t n) {
    enc.dispatchThreads(MTL::Size(n, 1, 1), MTL::Size(std::min(n, kEltThreads), 1, 1));
}

void encode_hc_mix(Encoder &enc, const Pipelines &p, const HcMixWeights &w, MTL::Buffer *streams,
                   const HcMixBuffers &b, float eps) {
    const HcMixArgs args{kEmbd, kStreams, kLowRank, kLowRank + w.n_inject, eps};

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
    const bool q8_0 = w.up.type == gguf::Type::Q8_0;
    enc.setComputePipelineState(q8_0 ? p.hc_down_q8_0 : p.hc_down_bf16);
    w.weights.bind(enc, w.down_inject, 0);
    enc.setBuffer(b.hc_norm, 0, 1);
    enc.setBuffer(b.lo_inject, 0, 2);
    enc.setBuffer(b.lo, 0, 3);
    enc.setBytes(&args, sizeof(args), 4);
    enc.dispatchThreadgroups(MTL::Size(args.n_down, 1, 1), MTL::Size(kSimdWidth, 1, 1));

    // hc_gate, back up to 8192, and hc_mixed, each stream times sigmoid(its gate), then the mean
    // of the streams.
    enc.setComputePipelineState(q8_0 ? p.hc_up_mix_q8_0 : p.hc_up_mix_bf16);
    w.weights.bind(enc, w.up, 0);
    enc.setBuffer(b.lo, 0, 1);
    enc.setBuffer(b.hc_norm, 0, 2);
    enc.setBuffer(b.gate, 0, 3);
    enc.setBuffer(b.mixed, 0, 4);
    enc.setBytes(&args, sizeof(args), 5);
    enc.dispatchThreadgroups(MTL::Size(kEmbd / kSimdGroups, 1, 1),
                             MTL::Size(NS::UInteger{kSimdGroups} * kSimdWidth, 1, 1));
}

namespace {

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

// y[s] = W[ids[s]] x[s] for the 8 chosen experts, x_stride floats between slots' x.
void encode_experts(Encoder &enc, const Pipelines &p, const Weights &weights, const gguf::Tensor &w,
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
void encode_head_norm(Encoder &enc, const Pipelines &p, const Weights &weights,
                      const gguf::Tensor &w, MTL::Buffer *x, MTL::Buffer *norm, MTL::Buffer *y,
                      std::uint32_t n_heads, std::uint32_t dim, float eps) {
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
    const std::uint32_t n = n_heads * dim;
    const RopeArgs args{n, dim, kRopeDims, freq_base, static_cast<float>(pos)};
    const RopeBatchArgs rounded_args{n, dim, kRopeDims, freq_base, pos, 1};
    enc.setComputePipelineState(pos < kKeepAll ? p.rope : p.rope_rounded);
    enc.setBuffer(x, 0, 0);
    enc.setBuffer(y, 0, 1);
    if (pos < kKeepAll) {
        enc.setBytes(&args, sizeof(args), 2);
    } else {
        enc.setBytes(&rounded_args, sizeof(rounded_args), 2);
    }
    dispatch_elementwise(enc, n);
}

} // namespace

void encode_store(Encoder &enc, const Pipelines &p, MTL::Buffer *x, MTL::Buffer *cache,
                  std::uint32_t first, std::uint32_t n, std::uint32_t n_zero) {
    const StoreArgs args{n, n_zero};
    enc.setComputePipelineState(p.store_f16);
    enc.setBuffer(x, 0, 0);
    enc.setBuffer(cache, std::size_t{first} * sizeof(std::uint16_t), 1);
    enc.setBytes(&args, sizeof(args), 2);
    dispatch_elementwise(enc, n + n_zero);
}

void encode_top_attn(Encoder &enc, const Pipelines &p, const QsaBuffers &cache, const TopAttn &t) {
    const std::uint32_t run = t.n_tokens == 1 ? 1 : kTopRunBatch;
    const std::uint32_t n_parts = top_parts(run);
    const std::uint32_t last_blocks = (t.pos + t.n_tokens) / kIdxBlock; // of the last token
    const TopArgs score_args{t.pos, t.row, run, n_parts,
                             1.0F / std::sqrt(static_cast<float>(kIdxDim))};
    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(kAttnDim));
    const AttnArgs merge_args{kQHeads, kKvHeads, kAttnDim, n_parts * kAttnChunk, attn_scale};

    enc.setComputePipelineState(p.indexer_scores);
    enc.setBuffer(cache.idx_cache, 0, 0);
    enc.setBuffer(t.idx_q, 0, 1);
    enc.setBuffer(t.score, 0, 2);
    enc.setBytes(&score_args, sizeof(score_args), 3);
    enc.dispatchThreadgroups(
        MTL::Size((last_blocks + kScoreChunk - 1) / kScoreChunk, t.n_tokens, 1),
        MTL::Size(kSimdWidth, 1, 1));

    enc.setComputePipelineState(p.top_blocks);
    enc.setBuffer(t.score, 0, 0);
    enc.setBuffer(t.blocks, 0, 1);
    enc.setBytes(&score_args, sizeof(score_args), 2);
    enc.dispatchThreadgroups(MTL::Size(t.n_tokens, 1, 1), MTL::Size(kTopThreads, 1, 1));

    // The attention and its merge, kAttnRun tokens at a time.
    for (std::uint32_t first = 0; first < t.n_tokens; first += kAttnRun) {
        const std::uint32_t n = std::min(kAttnRun, t.n_tokens - first);
        const std::size_t offset = std::size_t{first} * kAttnOut * sizeof(float);
        const TopArgs attn_args{t.pos + first, t.row, run, n_parts, attn_scale};

        enc.setComputePipelineState(p.qsa_attn_top);
        enc.setBuffer(t.q, offset, 0);
        enc.setBuffer(cache.k_cache, 0, 1);
        enc.setBuffer(cache.v_cache, 0, 2);
        enc.setBuffer(t.blocks, std::size_t{first} * kTopBlocks * sizeof(std::uint32_t), 3);
        enc.setBuffer(t.parts, 0, 4);
        enc.setBytes(&attn_args, sizeof(attn_args), 5);
        enc.dispatchThreadgroups(MTL::Size(n_parts, NS::UInteger{n} * kKvHeads, 1),
                                 MTL::Size(kSimdWidth, 1, 1));

        enc.setComputePipelineState(p.qsa_attn_merge);
        enc.setBuffer(t.parts, 0, 0);
        enc.setBuffer(t.pregate, offset, 1);
        enc.setBytes(&merge_args, sizeof(merge_args), 2);
        enc.dispatchThreadgroups(MTL::Size(NS::UInteger{n} * kQHeads, 1, 1),
                                 MTL::Size(kSimdWidth, 1, 1));
    }
}

namespace {

// The indexer (build_qsa_sel): the block keys, the query and, up to kKeepAll tokens, which cache
// rows the attention reads, as b.mask. x is hc_mixed-N.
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
        .n_cells = active_cells(pos + 1),
        .scale = 1.0F / std::sqrt(static_cast<float>(kIdxDim)),
        .eps = eps,
        .n_rot = kRopeDims,
        .freq_base = freq_base,
    };

    enc.group("attention");
    // indexer_k_raw-N, stored with an empty pooled slot after it.
    encode_matvec(enc, p.bf16_matvec, weights, *w.idx_k, x, b.idx_raw, kEmbd, kIdxDim);
    encode_store(enc, p, b.f16.idx_raw, b.idx_cache, pos * 2 * kIdxDim, kIdxDim, kIdxDim);

    // indexer_pool_k_new-N: the mean of the block's raw keys, normed (norm-N.3) and turned to the
    // position of its first token. Stored with its last token.
    enc.setComputePipelineState(p.indexer_new_key);
    enc.setBuffer(b.idx_cache, 0, 0);
    weights.bind(enc, *w.idx_k_norm, 1);
    enc.setBuffer(b.idx_mean, 0, 2);
    enc.setBuffer(b.idx_norm, 0, 3);
    enc.setBuffer(b.idx_normed, 0, 4);
    enc.setBuffer(b.idx_new, 0, 5);
    enc.setBytes(&args, sizeof(args), 6);
    enc.dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(kIdxDim, 1, 1));
    encode_store(enc, p, b.f16.idx_pool, b.idx_cache, ((2 * slot) + 1) * kIdxDim, kIdxDim);

    // indexer_q-N, 4 heads of 128, with norm-N.4 on the way.
    encode_matvec(enc, p.bf16_matvec, weights, *w.idx_q, x, b.idx_q_raw, kEmbd, kIdxQuery);
    encode_head_norm(enc, p, weights, *w.idx_q_norm, b.idx_q_raw, b.idx_q_norm, b.idx_q_normed,
                     kIdxHeads, kIdxDim, eps);
    encode_rope(enc, p, b.idx_q_normed, b.idx_q, kIdxHeads, kIdxDim, freq_base, pos);
    if (pos >= kKeepAll) {
        return; // encode_top_attn does the rest
    }

    // indexer_k-N, the pooled keys, one row per block. Then indexer_score-N and indexer_sel-N,
    // which kq_mask_qsa-N repeats.
    enc.setComputePipelineState(p.indexer_select);
    enc.setBuffer(b.idx_cache, 0, 0);
    enc.setBuffer(b.f16.idx_q, 0, 1);
    enc.setBuffer(b.idx_k, 0, 2);
    enc.setBuffer(b.score, 0, 3);
    enc.setBuffer(b.mask, 0, 4);
    enc.setBytes(&args, sizeof(args), 5);
    enc.dispatchThreadgroups(MTL::Size(n_rows, 1, 1), MTL::Size(kSimdWidth, 1, 1));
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
    if (pos < kKeepAll) {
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
    } else {
        encode_top_attn(enc, p, b,
                        {.idx_q = b.f16.idx_q,
                         .q = b.f16.q,
                         .score = b.score,
                         .blocks = b.blocks,
                         .parts = b.attn_parts,
                         .pregate = b.pregate,
                         .row = 0,
                         .pos = pos,
                         .n_tokens = 1});
    }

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

} // namespace

void encode_layer(Encoder &enc, const Pipelines &p, const Weights &weights,
                  const DeltaNetLayer &layer, const LayerLinks &links, float eps) {
    const LayerBuffers &b = layer.b;
    encode_attn_blend(enc, p, weights, layer.w, b, links, eps);
    encode_deltanet(enc, p, weights, layer.dw, layer.db, b, eps);
    encode_layer_end(enc, p, weights, layer.w, b, links, eps);
}

void encode_layer(Encoder &enc, const Pipelines &p, const Weights &weights, const QsaLayer &layer,
                  const LayerLinks &links, const QsaStep &t) {
    const LayerBuffers &b = layer.b;
    encode_attn_blend(enc, p, weights, layer.w, b, links, t.eps);
    encode_qsa(enc, p, weights, layer.qw, layer.qb, b, t);
    encode_layer_end(enc, p, weights, layer.w, b, links, t.eps);
}

void encode_ple(Encoder &enc, const Pipelines &p, const Weights &weights, const Ple &e,
                MTL::Buffer *in, float eps) {
    const NormArgs stream_norm_args{kEmbd, eps};
    const EltArgs stream_mul_args{kHc, 0.0F};
    const PleGateArgs ple_gate_args{kEmbd, 1.0F / std::sqrt(static_cast<float>(kEmbd)), kPleMinAbs};
    const PleConvArgs ple_conv_args{kHc};
    // build_ple's grouped_norm. RMS-norms each of the 4 streams on its own, then times w.
    const auto encode_grouped_norm = [&](Encoder &enc, const gguf::Tensor &w, MTL::Buffer *from,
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
    enc.setComputePipelineState(p.ple_unpack);
    enc.setBuffer(e.rows, 0, 0);
    enc.setBuffer(e.embd, 0, 1);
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

} // namespace qwen4
