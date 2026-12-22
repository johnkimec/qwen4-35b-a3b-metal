// The attention half of a QSA layer (build_layer_attn, build_qsa_sel and build_attn_qsa in
// llama.cpp's src/models/qwen4exp.cpp): RoPE, the f16 caches, the block indexer, the attention and
// its output gate.
#include <metal_stdlib>
using namespace metal;

// Same layout as SplitArgs in tools/bringup.cpp.
struct SplitArgs {
    uint n_heads;
    uint head_dim; // numbers per head in each half
};

// Qcur_full holds head_dim query numbers, then head_dim gate numbers, for each head. Splits them
// into Qcur_reshaped and gate_reshaped.
kernel void split_q_gate(device const float* full [[buffer(0)]],
                         device float* q          [[buffer(1)]],
                         device float* gate       [[buffer(2)]],
                         constant SplitArgs& a    [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= a.n_heads * a.head_dim) {
        return;
    }
    const uint src = (i / a.head_dim) * 2 * a.head_dim + i % a.head_dim;
    q[i] = full[src];
    gate[i] = full[src + a.head_dim];
}

// Same layout as MulHeadArgs in tools/bringup.cpp.
struct MulHeadArgs {
    uint n;        // numbers, all heads
    uint head_dim; // numbers per head, the length of w
};

// y = x * w, the same w for every head.
kernel void mul_head(device const float* x   [[buffer(0)]],
                     device const float* w   [[buffer(1)]],
                     device float* y         [[buffer(2)]],
                     constant MulHeadArgs& a [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < a.n) {
        y[i] = x[i] * w[i % a.head_dim];
    }
}

// Same layout as RopeArgs in tools/bringup.cpp.
struct RopeArgs {
    uint n;          // numbers, all heads
    uint head_dim;   // numbers per head
    uint n_rot;      // numbers per head that turn, the rest are copied
    float freq_base; // qwen4exp.rope.freq_base
    float pos;       // the token's position
};

// Turns the pairs (i, i + n_rot / 2) of each head by pos * freq_base^(-2i / n_rot).
// note(johnkimec): the arithmetic of llama.cpp's kernel_rope_multi (rope.metal). for text all of
// its position sections hold the same number, so one pos is enough.
kernel void rope(device const float* x [[buffer(0)]],
                 device float* y       [[buffer(1)]],
                 constant RopeArgs& a  [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
    if (i >= a.n) {
        return;
    }
    const uint d = i % a.head_dim;
    if (d >= a.n_rot) {
        y[i] = x[i];
        return;
    }
    const uint n_pairs = a.n_rot / 2;
    const uint pair = d % n_pairs;
    const float inv_ndims = -1.0f / float(a.n_rot);
    const float theta = a.pos * pow(a.freq_base, inv_ndims * float(2 * pair));
    const float c = cos(theta);
    const float s = sin(theta);
    const float x0 = x[i - d + pair];
    const float x1 = x[i - d + pair + n_pairs];
    y[i] = d < n_pairs ? x0 * c - x1 * s : x0 * s + x1 * c;
}

// Same layout as StoreArgs in tools/bringup.cpp.
struct StoreArgs {
    uint n;      // numbers to store
    uint n_zero; // zeros written after them
};

// Writes x into one row of an f16 cache. The caller binds dst at the row.
// note(johnkimec): both of llama.cpp's caches are f16 (kernel_set_rows_f32_i64_f16), so K, V and
// the indexer keys are rounded here and nowhere else.
kernel void store_f16(device const float* x [[buffer(0)]],
                      device half* dst      [[buffer(1)]],
                      constant StoreArgs& a [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < a.n) {
        dst[i] = half(x[i]);
    } else if (i < a.n + a.n_zero) {
        dst[i] = 0.0h;
    }
}

// Same layout as IndexerArgs in tools/bringup.cpp.
struct IndexerArgs {
    uint dim;        // numbers per key. a cache row is the raw key, then the pooled key
    uint n_heads;    // query heads
    uint block;      // tokens per block
    uint n_blocks;   // full blocks so far
    uint cell;       // the current token's cache row
    uint pool_first; // first row of the block to pool
    uint pool_step;  // 1, or 0 to pool the same row block times
    float scale;     // 1 / sqrt(dim)
};

// The mean of one block's raw keys, before its norm.
kernel void indexer_pool(device const half* cache [[buffer(0)]],
                         device float* y          [[buffer(1)]],
                         constant IndexerArgs& a  [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= a.dim) {
        return;
    }
    float sum = 0.0f;
    for (uint b = 0; b < a.block; ++b) {
        sum += float(cache[ulong(a.pool_first + b * a.pool_step) * 2 * a.dim + i]);
    }
    y[i] = sum * (1.0f / float(a.block));
}

// indexer_k: one pooled key per row. A block's pooled key is stored with its last token.
// note(johnkimec): rows past the last full block read the current token's slot, as
// set_input_kpool (llama-memory-hybrid-idx.cpp) points them there. their score is -inf.
kernel void indexer_gather(device const half* cache [[buffer(0)]],
                           device float* y          [[buffer(1)]],
                           constant IndexerArgs& a  [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
    const uint row = i / a.dim;
    const uint cell = row < a.n_blocks ? row * a.block + a.block - 1 : a.cell;
    y[i] = float(cache[ulong(cell) * 2 * a.dim + a.dim + i % a.dim]);
}

// indexer_score: per block, the sum over the query heads of max(0, q . k) * scale. -inf for the
// rows past the last full block. One threadgroup of one SIMD group per row, 4 numbers per lane.
// note(johnkimec): q is rounded to f16 first, as in kernel_lightning_indexer (fa_aux.metal). the
// pooled keys already are f16 values.
kernel void indexer_score(device const float4* q  [[buffer(0)]],
                          device const float4* k  [[buffer(1)]],
                          device float* score     [[buffer(2)]],
                          constant IndexerArgs& a [[buffer(3)]],
                          uint row  [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint n4 = a.dim / 4;
    float sum = 0.0f;
    for (uint h = 0; h < a.n_heads; ++h) {
        float d = 0.0f;
        for (uint i = lane; i < n4; i += 32) {
            const half4 qh = half4(q[h * n4 + i]);
            d += dot(float4(qh), k[row * n4 + i]);
        }
        sum += max(simd_sum(d), 0.0f) * a.scale;
    }
    if (lane == 0) {
        score[row] = row < a.n_blocks ? sum : -INFINITY;
    }
}

// indexer_sel: 0 for the cells the attention reads, -inf for the others. Kept are the cells of
// every scored block and the tokens after the last full block.
// note(johnkimec): llama.cpp keeps the 512 best blocks. there are at most 64 here, so all of them
// make the cut and none is ranked. past 512 blocks (2052 tokens) this needs a real top-k.
// note(johnkimec): tests score >= 0, not score > -inf. a scored block is a sum of values >= 0, and
// fast math may assume there is no inf.
kernel void indexer_mask(device const float* score [[buffer(0)]],
                         device float* mask        [[buffer(1)]],
                         constant IndexerArgs& a   [[buffer(2)]],
                         uint c [[thread_position_in_grid]]) {
    const uint b = c / a.block;
    const bool tail = b == a.n_blocks && c <= a.cell;
    const bool keep = tail || (b < a.n_blocks && score[b] >= 0.0f);
    mask[c] = keep ? 0.0f : -INFINITY;
}

// Same layout as AttnArgs in tools/bringup.cpp.
struct AttnArgs {
    uint n_heads;    // query heads
    uint n_kv_heads; // K and V heads, each read by n_heads / n_kv_heads query heads
    uint head_dim;   // 128 or 256
    uint n_cells;    // cache rows
    float scale;     // 1 / sqrt(head_dim)
};

// attn_pregate: softmax(q . k * scale) over the kept cells, times v. One threadgroup per query
// head. Each SIMD group takes 32 cells at a time and keeps its own running max and sum for the
// softmax, then the groups' results are merged.
// Follows kernel_flash_attn_ext_vec with an f16 cache (fa_vec_common.metal), and the merge follows
// kernel_flash_attn_ext_vec_reduce (fa_aux.metal).
// note(johnkimec): q is rounded to f16 before the dots, as that kernel does (FA_TYPES in
// fa_vec_f16.metal). fp32 q alone is rel 3.4e-4 off the reference. scores and sums are fp32.
kernel void qsa_attn(device const float4* q    [[buffer(0)]],
                     device const half4* k     [[buffer(1)]],
                     device const half4* v     [[buffer(2)]],
                     device const float* mask  [[buffer(3)]],
                     device float4* out        [[buffer(4)]],
                     constant AttnArgs& a      [[buffer(5)]],
                     uint h    [[threadgroup_position_in_grid]],
                     uint sg   [[simdgroup_index_in_threadgroup]],
                     uint n_sg [[simdgroups_per_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kChunk = 32;
    constexpr uint kMaxParts = 2;  // float4s per lane, head_dim up to 256
    constexpr uint kMaxGroups = 8; // SIMD groups per threadgroup
    threadgroup float group_top[kMaxGroups];
    threadgroup float group_sum[kMaxGroups];
    threadgroup float4 group_o[kMaxGroups * kMaxParts * 32];
    const uint n4 = a.head_dim / 4;
    const uint parts = n4 / 32;
    const uint row4 = a.n_kv_heads * n4;
    const uint kv4 = (h / (a.n_heads / a.n_kv_heads)) * n4 + lane;

    float4 qh[kMaxParts];
    float4 o[kMaxParts];
    for (uint j = 0; j < parts; ++j) {
        const half4 r = half4(q[h * n4 + lane + 32 * j]);
        qh[j] = float4(r);
        o[j] = float4(0.0f);
    }
    float sum = 0.0f;
    float top = -FLT_MAX / 2;
    for (uint c0 = sg * kChunk; c0 < a.n_cells; c0 += n_sg * kChunk) {
        uint cells[kChunk];
        float s[kChunk];
        uint n = 0;
        for (uint c = c0; c < min(c0 + kChunk, a.n_cells); ++c) {
            if (mask[c] >= 0.0f) {
                cells[n++] = c;
            }
        }
        float new_top = top;
        for (uint t = 0; t < n; ++t) {
            float d = 0.0f;
            for (uint j = 0; j < parts; ++j) {
                d += dot(float4(k[ulong(cells[t]) * row4 + kv4 + 32 * j]), qh[j]);
            }
            s[t] = simd_sum(d) * a.scale;
            new_top = max(new_top, s[t]);
        }
        const float shrink = exp(top - new_top);
        top = new_top;
        sum *= shrink;
        for (uint j = 0; j < parts; ++j) {
            o[j] *= shrink;
        }
        for (uint t = 0; t < n; ++t) {
            const float w = exp(s[t] - top);
            sum += w;
            for (uint j = 0; j < parts; ++j) {
                o[j] += float4(v[ulong(cells[t]) * row4 + kv4 + 32 * j]) * w;
            }
        }
    }

    // The merge. Each group's numbers are relative to its own max, so they are scaled to the
    // largest one first. A group without a kept cell has sum 0 and adds nothing.
    if (lane == 0) {
        group_top[sg] = top;
        group_sum[sg] = sum;
    }
    for (uint j = 0; j < parts; ++j) {
        group_o[(sg * kMaxParts + j) * 32 + lane] = o[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) {
        return;
    }
    float all_top = group_top[0];
    for (uint g = 1; g < n_sg; ++g) {
        all_top = max(all_top, group_top[g]);
    }
    float all_sum = 0.0f;
    float4 all_o[kMaxParts] = {float4(0.0f), float4(0.0f)};
    for (uint g = 0; g < n_sg; ++g) {
        const float shrink = exp(group_top[g] - all_top);
        all_sum += group_sum[g] * shrink;
        for (uint j = 0; j < parts; ++j) {
            all_o[j] += group_o[(g * kMaxParts + j) * 32 + lane] * shrink;
        }
    }
    const float inv = 1.0f / all_sum;
    for (uint j = 0; j < parts; ++j) {
        out[h * n4 + lane + 32 * j] = all_o[j] * inv;
    }
}

// gate_sigmoid and attn_gated.
kernel void attn_gate(device const float* x    [[buffer(0)]],
                      device const float* gate [[buffer(1)]],
                      device float* sig        [[buffer(2)]],
                      device float* y          [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    const float s = 1.0f / (1.0f + exp(-gate[i]));
    sig[i] = s;
    y[i] = x[i] * s;
}
