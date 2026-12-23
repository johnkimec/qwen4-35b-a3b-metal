// The attention half of a QSA layer (build_layer_attn, build_qsa_sel and build_attn_qsa in
// llama.cpp's src/models/qwen4exp.cpp): RoPE, the f16 caches, the block indexer, the attention and
// its output gate.
#include <metal_stdlib>
using namespace metal;

constant uint kKeepAll = 2048; // tokens, as in src/config.h

// Same layout as SplitArgs in src/kernel_args.h.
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

// Same layout as MulHeadArgs in src/kernel_args.h.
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

// Same layout as RopeArgs in src/kernel_args.h.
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

// Same layout as StoreArgs in src/kernel_args.h.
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

// Same layout as IndexerArgs in src/kernel_args.h.
struct IndexerArgs {
    uint dim;        // numbers per key. a cache row is the raw key, then the pooled key
    uint n_heads;    // query heads
    uint block;      // tokens per block
    uint n_blocks;   // full blocks so far
    uint cell;       // the current token's cache row
    uint pool_first; // first row of the block to pool, also the position its key is turned to
    uint pool_step;  // 1, or 0 to pool the same row block times
    uint n_cells;    // cells of the mask, a multiple of 256
    float scale;     // 1 / sqrt(dim)
    float eps;       // of the RMS norm
    uint n_rot;      // as in RopeArgs
    float freq_base;
};

// note(johnkimec): keeps the compiler from merging this product with the one after it, which would
// round differently from llama.cpp's separate steps.
#pragma METAL fp math_mode(safe)
static inline float times(float x, float s) {
    return x * s;
}
#pragma METAL fp math_mode(fast)

// The pooled key of one block, indexer_pool_k_new, in one step. The mean of its raw keys, the RMS
// norm (norm-N.3), the weight w, then rope. The arithmetic of rms_norm, mul_head and rope. One
// threadgroup of dim threads, one per number.
// note(johnkimec): one step instead of four, since each step waits for the one before, and every
// step of the indexer holds back the attention.
kernel void indexer_new_key(device const half* cache [[buffer(0)]],
                            device const float* w    [[buffer(1)]],
                            device float* mean       [[buffer(2)]],
                            device float* norm       [[buffer(3)]],
                            device float* normed     [[buffer(4)]],
                            device float* y          [[buffer(5)]],
                            constant IndexerArgs& a  [[buffer(6)]],
                            uint i    [[thread_index_in_threadgroup]],
                            uint sg   [[simdgroup_index_in_threadgroup]],
                            uint n_sg [[simdgroups_per_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32];
    threadgroup float key[128];
    float sum = 0.0f;
    for (uint b = 0; b < a.block; ++b) {
        sum += float(cache[ulong(a.pool_first + b * a.pool_step) * 2 * a.dim + i]);
    }
    const float m = sum * (1.0f / float(a.block));
    mean[i] = m;

    const float squares = simd_sum(m * m);
    if (lane == 0) {
        partial[sg] = squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < n_sg; ++s) {
        total += partial[s];
    }
    const float n = times(m, 1.0f / sqrt(total / float(a.dim) + a.eps));
    norm[i] = n;
    const float v = n * w[i];
    normed[i] = v;
    key[i] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= a.n_rot) {
        y[i] = v;
        return;
    }
    const uint n_pairs = a.n_rot / 2;
    const uint pair = i % n_pairs;
    const float inv_ndims = -1.0f / float(a.n_rot);
    const float freq = pow(a.freq_base, inv_ndims * float(2 * pair));
    float c;
    float s;
    if (a.pool_first < kKeepAll) {
        const float theta = float(a.pool_first) * freq;
        c = cos(theta);
        s = sin(theta);
    } else { // as in rope_rounded
        const float theta = times(float(a.pool_first), freq);
        c = cos(theta);
        s = sin(theta);
    }
    const float x0 = key[pair];
    const float x1 = key[pair + n_pairs];
    y[i] = i < n_pairs ? x0 * c - x1 * s : x0 * s + x1 * c;
}

// Which cells the attention reads. For each block, its pooled key (indexer_k), its score and the
// mask of its cells. One SIMD group per block, 4 numbers of the key per lane.
//
// indexer_k: a block's pooled key is stored with its last token.
// note(johnkimec): rows past the last full block read the current token's slot, as
// set_input_kpool (llama-memory-hybrid-idx.cpp) points them there. their score is -inf.
//
// indexer_score: the sum over the query heads of max(0, q . k) * scale.
// note(johnkimec): q is rounded to f16 first, as in kernel_lightning_indexer (fa_aux.metal). the
// pooled keys already are f16 values.
//
// indexer_sel: 0 for the cells the attention reads, -inf for the others. Kept are the cells of
// every scored block and the tokens after the last full block.
// note(johnkimec): llama.cpp keeps the 512 best blocks. this kernel runs up to 2048 tokens, which
// have at most 512, so none is ranked. after that indexer_scores and top_blocks run instead.
// note(johnkimec): tests score >= 0, not score > -inf. a scored block is a sum of values >= 0, and
// fast math may assume there is no inf.
kernel void indexer_select(device const half4* cache [[buffer(0)]],
                           device const float4* q    [[buffer(1)]],
                           device float4* k          [[buffer(2)]],
                           device float* score       [[buffer(3)]],
                           device float* mask        [[buffer(4)]],
                           constant IndexerArgs& a   [[buffer(5)]],
                           uint row  [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint n4 = a.dim / 4; // 32, one per lane
    const uint cell = row < a.n_blocks ? row * a.block + a.block - 1 : a.cell;
    const float4 key = float4(cache[ulong(cell) * 2 * n4 + n4 + lane]);
    k[row * n4 + lane] = key;

    float sum = 0.0f;
    for (uint h = 0; h < a.n_heads; ++h) {
        const half4 qh = half4(q[h * n4 + lane]);
        const float d = dot(float4(qh), key);
        sum += max(simd_sum(d), 0.0f) * a.scale;
    }
    if (lane == 0) {
        score[row] = row < a.n_blocks ? sum : -INFINITY;
    }

    const uint c = row * a.block + lane;
    if (lane < a.block && c < a.n_cells) {
        const bool tail = row == a.n_blocks && c <= a.cell;
        const bool keep = tail || (row < a.n_blocks && sum >= 0.0f);
        mask[c] = keep ? 0.0f : -INFINITY;
    }
}

// Same layout as AttnArgs in src/kernel_args.h.
struct AttnArgs {
    uint n_heads;    // query heads
    uint n_kv_heads; // K and V heads, each read by n_heads / n_kv_heads query heads
    uint head_dim;   // 256
    uint n_cells;    // cache rows in use, a multiple of 256
    float scale;     // 1 / sqrt(head_dim)
};

// note(johnkimec): the loops below read 8 cells or blocks before they use any, and are unrolled. a
// loop that reads one and uses it waits for memory at every turn.
#define UNROLL _Pragma("clang loop unroll(full)")
constant uint kParts = 2; // float4s of a head per lane, for a head_dim of 256

// What one SIMD group of qsa_attn leaves for qsa_attn_merge, in float4s. n4 for the weighted sum of
// v, then one with the largest score and the sum of the weights.
inline uint part_size(uint n4) {
    return n4 + 1;
}

// The softmax and the weighted sum of v over 32 cells for one query head. q is the head's query. k
// and v point at the lane's first numbers of its K and V head in the first cell. row4 is a cache
// row in float4s, and bit t of keep is set when cell t is kept. mine gets the result.
// note(johnkimec): lane t keeps the score of cell t and works out its weight. with all 32 scores in
// every lane each weight was worked out 32 times.
inline void attn_chunk(device const float4* q, device const half4* k, device const half4* v,
                       uint row4, uint keep, device float4* mine, constant AttnArgs& a, uint lane) {
    constexpr uint kChunk = 32;
    const uint n4 = a.head_dim / 4;

    // The scores, 8 cells at a time. This lane's part of the 8 dots, then their sums over the
    // lanes.
    float4 qh[kParts];
    UNROLL for (uint j = 0; j < kParts; ++j) {
        const half4 r = half4(q[lane + 32 * j]);
        qh[j] = float4(r);
    }
    float s = 0.0f;
    UNROLL for (uint t0 = 0; t0 < kChunk; t0 += 8) {
        float d[8];
        UNROLL for (uint t = 0; t < 8; ++t) {
            d[t] = 0.0f;
            UNROLL for (uint j = 0; j < kParts; ++j) {
                d[t] += dot(float4(k[(t0 + t) * row4 + 32 * j]), qh[j]);
            }
        }
        UNROLL for (uint t = 0; t < 8; ++t) {
            const float score = simd_sum(d[t]) * a.scale;
            s = lane == t0 + t ? score : s;
        }
    }
    const bool kept = (keep >> lane & 1u) != 0;
    const float top = simd_max(kept ? s : -FLT_MAX / 2);
    const float weight = kept ? exp(s - top) : 0.0f;

    float sum = 0.0f;
    float4 o[kParts] = {float4(0.0f), float4(0.0f)};
    UNROLL for (uint t0 = 0; t0 < kChunk; t0 += 8) {
        half4 vt[8][kParts];
        UNROLL for (uint t = 0; t < 8; ++t) {
            UNROLL for (uint j = 0; j < kParts; ++j) {
                vt[t][j] = v[(t0 + t) * row4 + 32 * j];
            }
        }
        UNROLL for (uint t = 0; t < 8; ++t) {
            const float w = simd_broadcast(weight, ushort(t0 + t));
            sum += w;
            UNROLL for (uint j = 0; j < kParts; ++j) {
                o[j] += float4(vt[t][j]) * w;
            }
        }
    }

    for (uint j = 0; j < kParts; ++j) {
        mine[lane + 32 * j] = o[j];
    }
    if (lane == 0) {
        mine[n4] = float4(top, sum, 0.0f, 0.0f);
    }
}

// The first half of attn_pregate, softmax(q . k * scale) over the kept cells, times v. One SIMD
// group per 32 cells and query head (grid x and y), each with its own max and sum for the softmax.
// Follows kernel_flash_attn_ext_vec with an f16 cache (fa_vec_common.metal), which also cuts the
// cells into blocks of 32 and merges the blocks' results in a second kernel.
// note(johnkimec): q is rounded to f16 before the dots, as that kernel does (FA_TYPES in
// fa_vec_f16.metal). fp32 q alone is rel 3.4e-4 off the reference. scores and sums are fp32.
kernel void qsa_attn(device const float4* q    [[buffer(0)]],
                     device const half4* k     [[buffer(1)]],
                     device const half4* v     [[buffer(2)]],
                     device const float* mask  [[buffer(3)]],
                     device float4* part_out   [[buffer(4)]],
                     constant AttnArgs& a      [[buffer(5)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint sg     [[simdgroup_index_in_threadgroup]],
                     uint n_sg   [[simdgroups_per_threadgroup]],
                     uint lane   [[thread_index_in_simdgroup]]) {
    constexpr uint kChunk = 32;
    const uint chunk = group.x * n_sg + sg;
    const uint c0 = chunk * kChunk;
    if (c0 >= a.n_cells) {
        return;
    }
    const uint h = group.y;
    const uint n4 = a.head_dim / 4;
    const uint row4 = a.n_kv_heads * n4;
    const uint first = c0 * row4 + (h / (a.n_heads / a.n_kv_heads)) * n4 + lane;

    // Bit t is set when cell c0 + t is kept.
    // note(johnkimec): each lane reads one of the 32 mask values. one lane reading them in turn
    // waits for memory 32 times.
    const uint keep = simd_or(mask[c0 + lane] >= 0.0f ? 1u << lane : 0u);

    attn_chunk(q + h * n4, k + first, v + first, row4, keep,
               part_out + (h * (a.n_cells / kChunk) + chunk) * part_size(n4), a, lane);
}

// The second half of attn_pregate, one SIMD group per query head. Each block's numbers are relative
// to its own largest score, so they are scaled to the largest of all before they are added. A block
// without a kept cell has sum 0 and adds nothing.
// Follows kernel_flash_attn_ext_vec_reduce (fa_aux.metal).
kernel void qsa_attn_merge(device const float4* part_in [[buffer(0)]],
                           device float4* out           [[buffer(1)]],
                           constant AttnArgs& a         [[buffer(2)]],
                           uint h    [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint n4 = a.head_dim / 4;
    const uint n_chunks = a.n_cells / 32;
    const uint size = part_size(n4);
    device const float4* mine = part_in + h * n_chunks * size;

    float top = -FLT_MAX / 2;
    for (uint c = lane; c < n_chunks; c += 32) {
        top = max(top, mine[c * size + n4].x);
    }
    top = simd_max(top);

    float sum = 0.0f;
    float4 o[kParts] = {float4(0.0f), float4(0.0f)};
    for (uint c0 = 0; c0 < n_chunks; c0 += 8) {
        float2 r[8];
        float4 oc[8][kParts];
        UNROLL for (uint c = 0; c < 8; ++c) {
            device const float4* block = mine + (c0 + c) * size;
            r[c] = block[n4].xy;
            UNROLL for (uint j = 0; j < kParts; ++j) {
                oc[c][j] = block[lane + 32 * j];
            }
        }
        UNROLL for (uint c = 0; c < 8; ++c) {
            const float shrink = exp(r[c].x - top);
            sum += r[c].y * shrink;
            UNROLL for (uint j = 0; j < kParts; ++j) {
                o[j] += oc[c][j] * shrink;
            }
        }
    }
    const float inv = 1.0f / sum;
    for (uint j = 0; j < kParts; ++j) {
        out[h * n4 + lane + 32 * j] = o[j] * inv;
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

// The steps below are for a batch of tokens, the first at position pos. Every buffer but the
// caches holds one token after the other.

// Same layout as RopeBatchArgs in src/kernel_args.h.
struct RopeBatchArgs {
    uint n;          // numbers per row, all heads
    uint head_dim;   // numbers per head
    uint n_rot;      // numbers per head that turn, the rest are copied
    float freq_base; // qwen4exp.rope.freq_base
    uint pos;        // the first row's position
    uint pos_step;   // from one row to the next, 1 for tokens and 4 for indexer blocks
};

// rope, each row at its own position.
kernel void rope_batch(device const float* x     [[buffer(0)]],
                       device float* y           [[buffer(1)]],
                       constant RopeBatchArgs& a [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    const uint d = i % a.head_dim;
    if (d >= a.n_rot) {
        y[i] = x[i];
        return;
    }
    const uint n_pairs = a.n_rot / 2;
    const uint pair = d % n_pairs;
    const float inv_ndims = -1.0f / float(a.n_rot);
    const float pos = float(a.pos + i / a.n * a.pos_step);
    const float theta = pos * pow(a.freq_base, inv_ndims * float(2 * pair));
    const float c = cos(theta);
    const float s = sin(theta);
    const float x0 = x[i - d + pair];
    const float x1 = x[i - d + pair + n_pairs];
    y[i] = d < n_pairs ? x0 * c - x1 * s : x0 * s + x1 * c;
}

// Same layout as IndexerBatchArgs in src/kernel_args.h.
struct IndexerBatchArgs {
    uint dim;   // numbers per key. a cache row is the raw key, then the pooled key
    uint block; // tokens per block
    uint pos;   // the first token's cache row, a multiple of block
};

// The raw indexer keys of the batch into the f16 cache. One thread per number.
kernel void indexer_store_batch(device const float* x        [[buffer(0)]],
                                device half* cache           [[buffer(1)]],
                                constant IndexerBatchArgs& a [[buffer(2)]],
                                uint i [[thread_position_in_grid]]) {
    cache[ulong(a.pos + i / a.dim) * 2 * a.dim + i % a.dim] = half(x[i]);
}

// indexer_pool for each block of the batch.
kernel void indexer_pool_batch(device const half* cache     [[buffer(0)]],
                               device float* y              [[buffer(1)]],
                               constant IndexerBatchArgs& a [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
    const uint first = a.pos + i / a.dim * a.block;
    float sum = 0.0f;
    for (uint b = 0; b < a.block; ++b) {
        sum += float(cache[ulong(first + b) * 2 * a.dim + i % a.dim]);
    }
    y[i] = sum * (1.0f / float(a.block));
}

// The pooled keys, each stored with the last token of its block.
kernel void indexer_store_pool_batch(device const float* x        [[buffer(0)]],
                                     device half* cache           [[buffer(1)]],
                                     constant IndexerBatchArgs& a [[buffer(2)]],
                                     uint i [[thread_position_in_grid]]) {
    const uint cell = a.pos + i / a.dim * a.block + a.block - 1;
    cache[ulong(cell) * 2 * a.dim + a.dim + i % a.dim] = half(x[i]);
}

constant uint kTokens = 4;     // tokens per SIMD group, as kAttnTokens in src/kernel_args.h
constant uint kTokenHeads = 8; // query heads per token, all that read one K and V head

// qsa_attn for a batch. One SIMD group per 32 cells (grid x) and 32 queries (grid y), the 8 heads
// that read one K and V head for 4 tokens. Lane t holds query t, and for K and V cell t.
// qsa_attn_merge finishes the queries as if they were heads of one token.
// note(johnkimec): follows kernel_flash_attn_ext (fa_common.metal in ggml-metal), which also takes
// 8x8 matrix products for the scores and for the weighted sum of v. fp32 here, half there.
// note(johnkimec): K and V are read once for 32 queries. qsa_attn reads them once per query. the
// sums run in another order than there, so the last bits differ from the one-token path.
// note(johnkimec): with fewer than 4 tokens left the rest of the 4 are worked out too, from
// whatever q holds there. part_out has room for them and nothing reads them.
// note(johnkimec): a token reads the cells up to its own. every block is kept up to 2048 tokens, so
// the indexer's scores are not needed here. qsa_attn_top is for the tokens after that.
kernel void qsa_attn_batch(device const float4* q  [[buffer(0)]],
                           device const half4* k   [[buffer(1)]],
                           device const half4* v   [[buffer(2)]],
                           device float4* part_out [[buffer(3)]],
                           constant AttnArgs& a    [[buffer(4)]],
                           constant uint& pos      [[buffer(5)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint lane   [[thread_index_in_simdgroup]]) {
    constexpr uint kN = 32; // queries, cells and numbers of a head per turn
    constexpr uint kN4 = kN / 4;
    const uint n4 = a.head_dim / 4;
    const uint c0 = group.x * kN;
    const uint kv_head = group.y % a.n_kv_heads;
    const uint token = group.y / a.n_kv_heads * kTokens + lane / kTokenHeads;
    const uint query = token * a.n_heads + kv_head * kTokenHeads + lane % kTokenHeads;
    const uint last = pos + token; // the token's own cell
    device float4* mine = part_out + (query * (a.n_cells / kN) + group.x) * part_size(n4);
    if (simd_all(c0 > last)) {
        // No cell to read. A sum of 0 adds nothing in qsa_attn_merge.
        for (uint i = 0; i < n4; ++i) {
            mine[i] = float4(0.0f);
        }
        mine[n4] = float4(-FLT_MAX / 2, 0.0f, 0.0f, 0.0f);
        return;
    }
    const uint row4 = a.n_kv_heads * n4;
    q += query * n4;
    k += (c0 + lane) * row4 + kv_head * n4;
    v += (c0 + lane) * row4 + kv_head * n4;

    // Row t is lane t's. rows holds the queries, then the weighted sums of v. cells holds k, then
    // v. scores holds the scores, then the weights, query by cell.
    threadgroup float rows[kN * kN];
    threadgroup float cells[kN * kN];
    threadgroup float scores[kN * kN];
    threadgroup float4* my_row = (threadgroup float4*)(rows + lane * kN);
    threadgroup float4* my_cell = (threadgroup float4*)(cells + lane * kN);
    threadgroup float* my_scores = scores + lane * kN;

    simdgroup_float8x8 acc[4][4]; // query by cell
    UNROLL for (uint i = 0; i < 4; ++i) {
        UNROLL for (uint j = 0; j < 4; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }
    for (uint d4 = 0; d4 < n4; d4 += kN4) {
        half4 qh[kN4]; // f16 as in qsa_attn
        half4 kh[kN4];
        UNROLL for (uint i = 0; i < kN4; ++i) {
            qh[i] = half4(q[d4 + i]);
            kh[i] = k[d4 + i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint i = 0; i < kN4; ++i) {
            my_row[i] = float4(qh[i]);
            my_cell[i] = float4(kh[i]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint e = 0; e < 4; ++e) {
            simdgroup_float8x8 qm[4];
            simdgroup_float8x8 km[4];
            UNROLL for (uint i = 0; i < 4; ++i) {
                simdgroup_load(qm[i], rows + i * 8 * kN + e * 8, kN);
                simdgroup_load(km[i], cells + i * 8 * kN + e * 8, kN, ulong2(0), true);
            }
            UNROLL for (uint i = 0; i < 4; ++i) {
                UNROLL for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], qm[i], km[j], acc[i][j]);
                }
            }
        }
    }
    UNROLL for (uint i = 0; i < 4; ++i) {
        UNROLL for (uint j = 0; j < 4; ++j) {
            simdgroup_store(acc[i][j], scores + i * 8 * kN + j * 8, kN);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // The softmax over the kept cells of this block, each lane for its own query.
    const uint n_keep = c0 > last ? 0 : min(last - c0 + 1, kN);
    float w[kN];
    float top = -FLT_MAX / 2;
    UNROLL for (uint c = 0; c < kN; ++c) {
        w[c] = my_scores[c] * a.scale;
        top = c < n_keep ? max(top, w[c]) : top;
    }
    float sum = 0.0f;
    UNROLL for (uint c = 0; c < kN; ++c) {
        w[c] = c < n_keep ? exp(w[c] - top) : 0.0f;
        sum += w[c];
    }
    UNROLL for (uint c = 0; c < kN; ++c) {
        my_scores[c] = w[c];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 weights[4][4]; // query by cell
    UNROLL for (uint i = 0; i < 4; ++i) {
        UNROLL for (uint j = 0; j < 4; ++j) {
            simdgroup_load(weights[i][j], scores + i * 8 * kN + j * 8, kN);
        }
    }
    for (uint d4 = 0; d4 < n4; d4 += kN4) {
        half4 vh[kN4];
        UNROLL for (uint i = 0; i < kN4; ++i) {
            vh[i] = v[d4 + i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint i = 0; i < kN4; ++i) {
            my_cell[i] = float4(vh[i]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint e = 0; e < 4; ++e) {
            simdgroup_float8x8 vm[4];
            UNROLL for (uint j = 0; j < 4; ++j) {
                simdgroup_load(vm[j], cells + j * 8 * kN + e * 8, kN);
            }
            UNROLL for (uint i = 0; i < 4; ++i) {
                simdgroup_float8x8 o = make_filled_simdgroup_matrix<float, 8>(0.0f);
                UNROLL for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(o, weights[i][j], vm[j], o);
                }
                simdgroup_store(o, rows + i * 8 * kN + e * 8, kN);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint i = 0; i < kN4; ++i) {
            mine[d4 + i] = my_row[i];
        }
    }
    mine[n4] = float4(top, sum, 0.0f, 0.0f);
}

// The steps below are for tokens at position 2048 or later, one of them or a batch. A token reads
// the 512 best blocks (build_qsa_sel) and the up to 3 tokens after the last full block.

// rope_batch with the angle as an fp32 number before its cos and sin, as in llama.cpp's
// kernel_rope_multi, where it goes through a branch (rope_yarn in rope.metal).
// note(johnkimec): rope and rope_batch leave the product to fast math, which works it into the first
// step of cos and sin. the last bit of an angle grows with the position, so their results are 2e-5
// off llama.cpp's at 2046 tokens and 1.6e-4 at 16300. these are bit-equal.
kernel void rope_rounded(device const float* x     [[buffer(0)]],
                         device float* y           [[buffer(1)]],
                         constant RopeBatchArgs& a [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    const uint d = i % a.head_dim;
    if (d >= a.n_rot) {
        y[i] = x[i];
        return;
    }
    const uint n_pairs = a.n_rot / 2;
    const uint pair = d % n_pairs;
    const float inv_ndims = -1.0f / float(a.n_rot);
    const float pos = float(a.pos + i / a.n * a.pos_step);
    const float theta = times(pos, pow(a.freq_base, inv_ndims * float(2 * pair)));
    const float c = cos(theta);
    const float s = sin(theta);
    const float x0 = x[i - d + pair];
    const float x1 = x[i - d + pair + n_pairs];
    y[i] = d < n_pairs ? x0 * c - x1 * s : x0 * s + x1 * c;
}

constant uint kTop = 512;       // blocks a token reads, as kTopBlocks in src/config.h
constant uint kBlockCells = 4;  // tokens per block, as kIdxBlock
constant uint kAttnDim4 = 64;   // float4s of a query, K or V head
constant uint kRowDim4 = 128;   // float4s of a K or V cache row, 2 heads
constant uint kHeadsPerKv = 8;  // query heads that read one K and V head

// Same layout as TopArgs in src/kernel_args.h.
struct TopArgs {
    uint pos;     // the first token's position
    uint row;     // scores per token in the score buffer
    uint run;     // chunks of 32 cells per SIMD group in qsa_attn_top
    uint n_parts; // parts per query, a multiple of 8
    float scale;  // 1 / sqrt(numbers per head)
};

// indexer_score of each full block, as in indexer_select. One SIMD group per 32 blocks (grid x) and
// token (grid y).
// note(johnkimec): lane t keeps the score of block t, and 8 keys are read before any is used, as in
// attn_chunk.
kernel void indexer_scores(device const half4* cache [[buffer(0)]],
                           device const float4* q    [[buffer(1)]],
                           device float* score       [[buffer(2)]],
                           constant TopArgs& a       [[buffer(3)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint lane   [[thread_index_in_simdgroup]]) {
    constexpr uint kN4 = 32; // half4s of a key, one per lane. a cache row is two keys
    constexpr uint kHeads = 4;
    const uint n_blocks = (a.pos + group.y + 1) / kBlockCells;
    const uint b0 = group.x * 32;
    if (b0 >= n_blocks) {
        return;
    }
    float4 qh[kHeads];
    UNROLL for (uint h = 0; h < kHeads; ++h) {
        const half4 r = half4(q[(group.y * kHeads + h) * kN4 + lane]);
        qh[h] = float4(r);
    }
    device const half4* keys = cache + ulong(b0) * kBlockCells * 2 * kN4;
    float mine = 0.0f;
    UNROLL for (uint t0 = 0; t0 < 32; t0 += 8) {
        half4 key[8];
        UNROLL for (uint t = 0; t < 8; ++t) {
            // The pooled key is the second half of the block's last row.
            key[t] = keys[((t0 + t) * kBlockCells + kBlockCells - 1) * 2 * kN4 + kN4 + lane];
        }
        UNROLL for (uint t = 0; t < 8; ++t) {
            float sum = 0.0f;
            UNROLL for (uint h = 0; h < kHeads; ++h) {
                sum += max(simd_sum(dot(qh[h], float4(key[t]))), 0.0f) * a.scale;
            }
            mine = lane == t0 + t ? sum : mine;
        }
    }
    if (b0 + lane < n_blocks) {
        score[group.y * a.row + b0 + lane] = mine;
    }
}

// The kTop blocks with the largest scores, their numbers rising. One threadgroup per token.
// Follows kernel_top_k_f32_i32 (argsort.metal in ggml-metal). 4 passes over the scores' bits find
// the smallest score that is kept, 8 bits at a time from the top. If more blocks have exactly that
// score than there is room for, the lowest numbers are kept.
// note(johnkimec): a score is a sum of values >= 0, so its bits order as the number does. the sign
// is masked off, since fast math may turn 0 into -0.
kernel void top_blocks(device const uint* score [[buffer(0)]],
                       device uint* blocks      [[buffer(1)]],
                       constant TopArgs& a      [[buffer(2)]],
                       uint token [[threadgroup_position_in_grid]],
                       uint tid   [[thread_index_in_threadgroup]],
                       uint n_tid [[threads_per_threadgroup]],
                       uint sg    [[simdgroup_index_in_threadgroup]],
                       uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint kBins = 256;
    constexpr uint kSign = 0x7fffffff;
    threadgroup atomic_uint bins[kBins];
    threadgroup uint found[2]; // the bin of the last score kept, and the scores in the bins above
    const uint n = (a.pos + token + 1) / kBlockCells;
    device const uint* mine = score + ulong(token) * a.row;
    device uint* out = blocks + ulong(token) * kTop;

    uint cut = 0;     // the bits of the smallest score kept, found so far
    uint room = kTop; // blocks still to take from the scores that start with these bits
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint b = tid; b < kBins; b += n_tid) {
            atomic_store_explicit(&bins[b], 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint above = shift == 24 ? 0 : 0xffffffff << (shift + 8);
        for (uint b = tid; b < n; b += n_tid) {
            const uint s = mine[b] & kSign;
            if ((s & above) == cut) {
                atomic_fetch_add_explicit(&bins[s >> shift & 0xff], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            // Each lane has 8 bins, the largest scores first.
            uint count[8];
            uint sum = 0;
            for (uint j = 0; j < 8; ++j) {
                count[j] = atomic_load_explicit(&bins[kBins - 1 - 8 * lane - j],
                                                memory_order_relaxed);
                sum += count[j];
            }
            uint before = simd_prefix_exclusive_sum(sum);
            if (before < room && before + sum >= room) {
                uint j = 0;
                while (before + count[j] < room) {
                    before += count[j];
                    ++j;
                }
                found[0] = kBins - 1 - 8 * lane - j;
                found[1] = before;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cut |= found[0] << shift;
        room -= found[1];
    }

    // Each thread has a stretch of blocks. The blocks kept in the stretches before give its place.
    threadgroup uint2 totals[8]; // per SIMD group, the scores above the cut and at it
    const uint each = (n + n_tid - 1) / n_tid;
    const uint first = min(tid * each, n);
    const uint last = min(first + each, n);
    uint2 kept = 0;
    for (uint b = first; b < last; ++b) {
        const uint s = mine[b] & kSign;
        kept += uint2(s > cut, s == cut);
    }
    uint2 before = simd_prefix_exclusive_sum(kept);
    const uint2 all = simd_sum(kept);
    if (lane == 0) {
        totals[sg] = all;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < sg; ++s) {
        before += totals[s];
    }
    for (uint b = first; b < last; ++b) {
        const uint s = mine[b] & kSign;
        if (s > cut || (s == cut && before.y < room)) {
            out[before.x + min(before.y, room)] = b;
        }
        before += uint2(s > cut, s == cut);
    }
}

// qsa_attn over the cells of a token's blocks. One SIMD group for a.run chunks of 32 cells (grid x)
// and the 8 query heads of a token that read one K and V head (grid y). qsa_attn_merge finishes the
// queries as if they were heads of one token.
// Chunks 0 to 63 are 8 blocks each, chunk 64 the tokens after the last full block. There is no
// other, and a part without a cell adds nothing in the merge.
// note(johnkimec): each token has blocks of its own, so tokens do not share the reads of K and V as
// in qsa_attn_batch. in the real model 4 tokens in a row need 1.24 times the blocks of one at 2916
// tokens.
kernel void qsa_attn_top(device const float4* q    [[buffer(0)]],
                         device const half4* k     [[buffer(1)]],
                         device const half4* v     [[buffer(2)]],
                         device const uint* blocks [[buffer(3)]],
                         device float4* part_out   [[buffer(4)]],
                         constant TopArgs& a       [[buffer(5)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint lane   [[thread_index_in_simdgroup]]) {
    constexpr uint kN = 32;     // cells per chunk, and numbers of a head per turn
    constexpr uint kN4 = kN / 4;
    constexpr uint kQ = kHeadsPerKv;
    constexpr uint kMaxRun = 4;
    constexpr uint kTailChunk = kTop * kBlockCells / kN;
    const uint token = group.y / 2;
    const uint kv_head = group.y % 2;
    const uint query = (token * 2 + kv_head) * kQ;
    const uint pos = a.pos + token;
    const uint n_tail = (pos + 1) % kBlockCells;
    const uint size = part_size(kAttnDim4);
    const uint first = group.x * a.run;
    const uint n_chunks = kTailChunk + (n_tail > 0 ? 1 : 0);
    const uint n_run = first < n_chunks ? min(a.run, n_chunks - first) : 0;
    device float4* mine = part_out + (query * a.n_parts + group.x) * size;
    if (n_run == 0) {
        UNROLL for (uint h = 0; h < kQ; ++h) {
            for (uint i = lane; i < kAttnDim4; i += kN) {
                mine[h * a.n_parts * size + i] = float4(0.0f);
            }
            if (lane == 0) {
                mine[h * a.n_parts * size + kAttnDim4] = float4(-FLT_MAX / 2, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    threadgroup float queries[kQ * kN];       // query by number
    threadgroup float cells[kN * kN];         // cell by number, lane t has cell t
    threadgroup float scores[kQ * kN * kMaxRun]; // query by cell
    threadgroup float4 weights[kN * kMaxRun * kQ / 4]; // cell by query
    threadgroup uint rows[kN * kMaxRun];      // cache rows
    threadgroup float4* my_cell = (threadgroup float4*)(cells + lane * kN);
    bool kept[kMaxRun];
    q += query * kAttnDim4;
    k += kv_head * kAttnDim4;
    v += kv_head * kAttnDim4 + lane;

    for (uint r = 0; r < n_run; ++r) {
        const uint chunk = first + r;
        uint row;
        if (chunk < kTailChunk) {
            row = blocks[token * kTop + chunk * (kN / kBlockCells) + lane / kBlockCells] *
                      kBlockCells + lane % kBlockCells;
            kept[r] = true;
        } else {
            kept[r] = lane < n_tail;
            row = kept[r] ? pos + 1 - n_tail + lane : pos;
        }
        rows[r * kN + lane] = row;
        device const half4* my_k = k + ulong(row) * kRowDim4;

        simdgroup_float8x8 acc[4]; // query by cell
        UNROLL for (uint j = 0; j < 4; ++j) {
            acc[j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        for (uint d4 = 0; d4 < kAttnDim4; d4 += kN4) {
            half4 qh[2]; // f16 as in qsa_attn
            half4 kh[kN4];
            UNROLL for (uint i = 0; i < 2; ++i) {
                const uint e = lane * 2 + i;
                qh[i] = half4(q[e / kN4 * kAttnDim4 + d4 + e % kN4]);
            }
            UNROLL for (uint i = 0; i < kN4; ++i) {
                kh[i] = my_k[d4 + i];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL for (uint i = 0; i < 2; ++i) {
                ((threadgroup float4*)queries)[lane * 2 + i] = float4(qh[i]);
            }
            UNROLL for (uint i = 0; i < kN4; ++i) {
                my_cell[i] = float4(kh[i]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL for (uint e = 0; e < 4; ++e) {
                simdgroup_float8x8 qm;
                simdgroup_float8x8 km[4];
                simdgroup_load(qm, queries + e * 8, kN);
                UNROLL for (uint j = 0; j < 4; ++j) {
                    simdgroup_load(km[j], cells + j * 8 * kN + e * 8, kN, ulong2(0), true);
                }
                UNROLL for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(acc[j], qm, km[j], acc[j]);
                }
            }
        }
        UNROLL for (uint j = 0; j < 4; ++j) {
            simdgroup_store(acc[j], scores + r * kN + j * 8, kN * kMaxRun);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // The softmax over all of these cells. Each lane has one cell of every chunk.
    float top[kQ];
    float sum[kQ];
    UNROLL for (uint h = 0; h < kQ; ++h) {
        top[h] = -FLT_MAX / 2;
        for (uint r = 0; r < n_run; ++r) {
            const float s = scores[(h * kMaxRun + r) * kN + lane] * a.scale;
            top[h] = kept[r] ? max(top[h], s) : top[h];
        }
        top[h] = simd_max(top[h]);
        sum[h] = 0.0f;
    }
    for (uint r = 0; r < n_run; ++r) {
        float4 w[kQ / 4];
        UNROLL for (uint h = 0; h < kQ; ++h) {
            const float s = scores[(h * kMaxRun + r) * kN + lane] * a.scale;
            const float weight = kept[r] ? exp(s - top[h]) : 0.0f;
            w[h / 4][h % 4] = weight;
            sum[h] += weight;
        }
        UNROLL for (uint i = 0; i < kQ / 4; ++i) {
            weights[(r * kN + lane) * (kQ / 4) + i] = w[i];
        }
    }
    UNROLL for (uint h = 0; h < kQ; ++h) {
        sum[h] = simd_sum(sum[h]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // The weighted sums of v. Each lane has 8 numbers of the head.
    float4 o[kQ][kParts];
    UNROLL for (uint h = 0; h < kQ; ++h) {
        UNROLL for (uint j = 0; j < kParts; ++j) {
            o[h][j] = float4(0.0f);
        }
    }
    for (uint c0 = 0; c0 < n_run * kN; c0 += 8) {
        half4 vt[8][kParts];
        UNROLL for (uint c = 0; c < 8; ++c) {
            device const half4* row = v + ulong(rows[c0 + c]) * kRowDim4;
            UNROLL for (uint j = 0; j < kParts; ++j) {
                vt[c][j] = row[32 * j];
            }
        }
        UNROLL for (uint c = 0; c < 8; ++c) {
            float4 w[kQ / 4];
            UNROLL for (uint i = 0; i < kQ / 4; ++i) {
                w[i] = weights[(c0 + c) * (kQ / 4) + i];
            }
            UNROLL for (uint h = 0; h < kQ; ++h) {
                UNROLL for (uint j = 0; j < kParts; ++j) {
                    o[h][j] += float4(vt[c][j]) * w[h / 4][h % 4];
                }
            }
        }
    }
    UNROLL for (uint h = 0; h < kQ; ++h) {
        UNROLL for (uint j = 0; j < kParts; ++j) {
            mine[h * a.n_parts * size + lane + 32 * j] = o[h][j];
        }
        if (lane == 0) {
            mine[h * a.n_parts * size + kAttnDim4] = float4(top[h], sum[h], 0.0f, 0.0f);
        }
    }
}
