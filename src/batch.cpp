#include "batch.h"

#include <algorithm>
#include <cmath>
#include <variant>

namespace qwen4 {

BatchBuffers batch_buffers(const NewFloats &floats, std::uint32_t n_experts,
                           std::uint32_t n_cells) {
    const auto batch = [&](std::uint32_t n) { return floats(kBatch * n); };
    constexpr std::uint32_t kBlocks = kBatch / kIdxBlock;
    return BatchBuffers{
        .tokens = batch(1),
        .ple_rows = batch(kPleHeads * kPleRowFloats),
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
        .idx_q = batch(kIdxQuery),
        .idx_q_rope = batch(kIdxQuery),
        // Never read in an engine that keeps every block.
        .score = n_cells > kKeepAll ? batch(n_cells / kIdxBlock) : floats(1),
        .blocks = n_cells > kKeepAll ? batch(kTopBlocks) : floats(1),
        .score_row = n_cells / kIdxBlock,
        .attn_parts = floats(kAttnRun * kQHeads * (kKeepAll / kAttnChunk) * kAttnPart),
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

namespace {

// Records a batch of n_tokens tokens, the first at position pos. The same steps as the one-token
// functions in encode.h, in the same order, on every token. Only what a batch has to do in order is
// written differently, the recurrence and the two convs, and the kernels do that.
class BatchEncoder {
  public:
    BatchEncoder(Encoder &enc, const Pipelines &p, const Weights &weights, const BatchBuffers &b,
                 const QsaStep &first, std::uint32_t n_tokens)
        : enc_(enc), p_(p), weights_(weights), b_(b), t_(first), n_(n_tokens) {}

    // Token ids to the 4 equal streams of each token.
    void embed(const gguf::Tensor &table) {
        const EmbedArgs args{kEmbd, kStreams};
        enc_.group("rest");
        enc_.setComputePipelineState(p_.embed_batch);
        weights_.bind(enc_, table, 0);
        enc_.setBuffer(b_.tokens, 0, 1);
        enc_.setBuffer(b_.streams, 0, 2);
        enc_.setBytes(&args, sizeof(args), 3);
        dispatch_elementwise(enc_, n_ * kEmbd);
    }

    // One layer, from b.streams to b.streams.
    void layer(const Layer &layer, const KeptBatch &kept = {}) {
        if (const auto *deltanet = std::get_if<DeltaNetLayer>(&layer)) {
            attn_blend(deltanet->w);
            deltanet_block(deltanet->dw, deltanet->db);
            end(deltanet->w);
            return;
        }
        const auto &qsa = std::get<QsaLayer>(layer);
        attn_blend(qsa.w);
        qsa_keys(qsa.qw, qsa.qb);
        qsa_attention(qsa.qw, qsa.qb, kept);
        if (kept.pregate != nullptr) {
            const EltArgs args{n_ * kAttnOut, 1.0F};
            enc_.setComputePipelineState(p_.scale);
            enc_.setBuffer(b_.pregate, 0, 0);
            enc_.setBuffer(kept.pregate, 0, 1);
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
        const PleGateArgs gate_args{kEmbd, 1.0F / std::sqrt(static_cast<float>(kEmbd)), kPleMinAbs};
        const PleConvBatchArgs conv_args{n_, kHc};
        enc_.group("rest");
        enc_.setComputePipelineState(p_.ple_unpack);
        enc_.setBuffer(b_.ple_rows, 0, 0);
        enc_.setBuffer(b_.ple_embd, 0, 1);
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
    void matmul(const gguf::Tensor &w, MTL::Buffer *x, MTL::Buffer *y) {
        using gguf::Type;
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
    void norm_mul(const gguf::Tensor &w, MTL::Buffer *x, MTL::Buffer *y, const NormGroups &groups,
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
        enc_.setComputePipelineState(t_.pos < kKeepAll ? p_.rope_batch : p_.rope_rounded);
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
    void qsa_attention(const QsaWeights &w, const QsaBuffers &cache, const KeptBatch &kept = {}) {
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

        if (t_.pos + n_ <= kKeepAll) {
            attn_all(cache);
        } else {
            attn_top(w, cache, kept);
        }

        enc_.setComputePipelineState(p_.attn_gate);
        enc_.setBuffer(b_.pregate, 0, 0);
        enc_.setBuffer(b_.q_gate, 0, 1);
        enc_.setBuffer(b_.gate_sig, 0, 2);
        enc_.setBuffer(b_.gated, 0, 3);
        dispatch_elementwise(enc_, n_ * kAttnOut);
        matmul(*w.out, b_.gated, b_.block_out);
    }

    // attn_pregate where every block is kept, kAttnRun tokens at a time.
    void attn_all(const QsaBuffers &cache) {
        const std::uint32_t n_cells = active_cells(t_.pos + n_);
        const AttnArgs attn_args{kQHeads, kKvHeads, kAttnDim, n_cells,
                                 1.0F / std::sqrt(static_cast<float>(kAttnDim))};
        for (std::uint32_t first = 0; first < n_; first += kAttnRun) {
            const std::uint32_t n = std::min(kAttnRun, n_ - first);
            const std::uint32_t pos = t_.pos + first;
            const std::size_t offset = std::size_t{first} * kAttnOut * sizeof(float);
            enc_.setComputePipelineState(p_.qsa_attn_batch);
            enc_.setBuffer(b_.q_rope, offset, 0);
            enc_.setBuffer(cache.k_cache, 0, 1);
            enc_.setBuffer(cache.v_cache, 0, 2);
            enc_.setBuffer(b_.attn_parts, 0, 3);
            enc_.setBytes(&attn_args, sizeof(attn_args), 4);
            enc_.setBytes(&pos, sizeof(pos), 5);
            enc_.dispatchThreadgroups(
                MTL::Size(n_cells / kAttnChunk,
                          NS::UInteger{(n + kAttnTokens - 1) / kAttnTokens} * kKvHeads, 1),
                MTL::Size(kSimdWidth, 1, 1));
            enc_.setComputePipelineState(p_.qsa_attn_merge);
            enc_.setBuffer(b_.attn_parts, 0, 0);
            enc_.setBuffer(b_.pregate, offset, 1);
            enc_.setBytes(&attn_args, sizeof(attn_args), 2);
            enc_.dispatchThreadgroups(MTL::Size(NS::UInteger{n} * kQHeads, 1, 1),
                                      MTL::Size(kSimdWidth, 1, 1));
        }
    }

    // attn_pregate over each token's best blocks.
    void attn_top(const QsaWeights &w, const QsaBuffers &cache, const KeptBatch &kept) {
        matmul(*w.idx_q, b_.mixed, b_.idx_q);
        norm_mul(*w.idx_q_norm, b_.idx_q, b_.idx_q, {.per_row = kIdxHeads, .dim = kIdxDim}, n_);
        rope(b_.idx_q, b_.idx_q_rope, kIdxQuery, kIdxDim, {.n = n_, .pos_step = 1});
        encode_top_attn(enc_, p_, cache,
                        {.idx_q = b_.idx_q_rope,
                         .q = b_.q_rope,
                         .score = kept.score != nullptr ? kept.score : b_.score,
                         .blocks = kept.blocks != nullptr ? kept.blocks : b_.blocks,
                         .parts = b_.attn_parts,
                         .pregate = b_.pregate,
                         .row = b_.score_row,
                         .pos = t_.pos,
                         .n_tokens = n_});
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
    void experts(const gguf::Tensor &w, MTL::Buffer *x, MTL::Buffer *y, std::uint32_t x_share) {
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

} // namespace

std::uint32_t encode_batch(Encoder &enc, const Pipelines &p, const Weights &weights,
                           const BatchBuffers &b, const QsaStep &first, std::uint32_t n_tokens,
                           const gguf::Tensor &embd, std::span<const Layer> layers, const Ple &ple,
                           std::span<const KeptBatch> kept, bool output) {
    BatchEncoder batch(enc, p, weights, b, first, n_tokens);
    batch.embed(embd);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (i == kPleLayer) {
            batch.ple(ple);
        }
        if (i + 1 < layers.size()) {
            batch.layer(layers[i], kept[i]);
        } else {
            batch.last_layer(layers[i], output);
        }
    }
    return batch.last_row();
}

} // namespace qwen4
