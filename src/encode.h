// Records the steps of one token.
#pragma once

#include "encoder.h"
#include "gguf.h"
#include "kernel_args.h"
#include "layers.h"

#include <Metal/Metal.hpp>

#include <cstdint>
#include <optional>
#include <vector>

namespace qwen4 {

// The weights on the GPU, no-copy buffers over the mapped shards. The PLE table is in none of them,
// so its shard has two.
struct Weights {
    std::vector<MTL::Buffer *> shards; // of the table's shard, only what is before the table
    MTL::Buffer *after_table;          // what comes after it in that shard
    std::uint32_t table_shard;
    std::uint64_t after_offset; // where after_table starts in the file

    // Binds tensor t, any but the table, at its place in its shard.
    void bind(Encoder &enc, const gguf::Tensor &t, NS::UInteger index) const {
        if (t.shard == table_shard && t.offset >= after_offset) {
            enc.setBuffer(after_table, t.offset - after_offset, index);
            return;
        }
        enc.setBuffer(shards.at(t.shard), t.offset, index);
    }
};

// One thread per number, for the element-wise kernels. Buffers and args are set by the caller.
void dispatch_elementwise(Encoder &enc, std::uint32_t n);

// y = W x with a matvec kernel (q8_0, bf16 or f32), W the tensor w (n_in in, n_rows out). R is the
// rows per SIMD group the kernel was built for.
// note(johnkimec): R = 1 but for the LM head. measured in the engine on the real model, R = 4 and 8
// save at most 0.06 ms per token on any of the other matrices (2 to 27 MB), and are up to 5 times
// slower on the wide flat ones (8192 in, 260 out).
template <std::uint32_t R = 1>
void encode_matvec(Encoder &enc, MTL::ComputePipelineState *pso, const Weights &weights,
                   const gguf::Tensor &w, MTL::Buffer *x, MTL::Buffer *y, std::uint32_t n_in,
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
    const gguf::Tensor &gamma;
    const gguf::Tensor &down_inject;
    const gguf::Tensor &up;
    std::uint32_t n_inject = kStreams;
};

// Every kernel the engine runs.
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
    MTL::ComputePipelineState *ple_unpack;
    MTL::ComputePipelineState *ple_gate_value;
    MTL::ComputePipelineState *ple_conv;
    MTL::ComputePipelineState *split_q_gate;
    MTL::ComputePipelineState *mul_head;
    MTL::ComputePipelineState *rope;
    MTL::ComputePipelineState *store_f16;
    MTL::ComputePipelineState *indexer_new_key;
    MTL::ComputePipelineState *indexer_select;
    MTL::ComputePipelineState *qsa_attn;
    MTL::ComputePipelineState *qsa_attn_merge;
    MTL::ComputePipelineState *attn_gate;
    // After kKeepAll tokens, one token or a batch.
    MTL::ComputePipelineState *rope_rounded;
    MTL::ComputePipelineState *indexer_scores;
    MTL::ComputePipelineState *top_blocks;
    MTL::ComputePipelineState *qsa_attn_top;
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
                   const HcMixBuffers &b, float eps);

// The blend that reads the streams next, whose norm encode_hc_post does along with its own step.
struct NextBlend {
    const gguf::Tensor *gamma;
    const HcMixBuffers *mix;
};

// The streams a layer reads, and what the steps around it do for each other.
struct LayerLinks {
    MTL::Buffer *in = nullptr; // the 4 streams (8192 floats), only read
    bool normed = false;       // the layer before did the attention blend's norm
    // The blend after this layer, if nothing changes the streams first.
    std::optional<NextBlend> next;
};

// Writes n floats of x, then n_zero zeros, into an f16 cache, starting at its number first.
void encode_store(Encoder &enc, const Pipelines &p, MTL::Buffer *x, MTL::Buffer *cache,
                  std::uint32_t first, std::uint32_t n, std::uint32_t n_zero = 0);

// The attention of n_tokens tokens after the first kKeepAll, which read the kTopBlocks best blocks.
struct TopAttn {
    MTL::Buffer *idx_q;  // indexer_q, 512 floats per token
    MTL::Buffer *q;      // Qcur, 4096 floats per token
    MTL::Buffer *score;  // row floats per token
    MTL::Buffer *blocks; // uint32, kTopBlocks per token
    MTL::Buffer *parts;
    MTL::Buffer *pregate;
    std::uint32_t row;
    std::uint32_t pos; // the first token's position
    std::uint32_t n_tokens;
};

// From the queries and the caches to attn_pregate.
void encode_top_attn(Encoder &enc, const Pipelines &p, const QsaBuffers &cache, const TopAttn &t);

// What a QSA block needs to know besides its buffers.
struct QsaStep {
    float eps;         // of the RMS norms
    float freq_base;   // of RoPE
    std::uint32_t pos; // the token's position, also its cache row
};

// One DeltaNet layer, from links.in to layer.b.out.
void encode_layer(Encoder &enc, const Pipelines &p, const Weights &weights,
                  const DeltaNetLayer &layer, const LayerLinks &links, float eps);

// One QSA layer, the same way.
void encode_layer(Encoder &enc, const Pipelines &p, const Weights &weights, const QsaLayer &layer,
                  const LayerLinks &links, const QsaStep &t);

// The whole PLE step. in is l_last-0, the result goes to e.streams.
void encode_ple(Encoder &enc, const Pipelines &p, const Weights &weights, const Ple &e,
                MTL::Buffer *in, float eps);

} // namespace qwen4
