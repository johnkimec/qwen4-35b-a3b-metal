// FFN steps that are not matvecs.
#include <metal_stdlib>
using namespace metal;

// Same layout as EltArgs in tools/bringup.cpp.
struct EltArgs {
    uint n;  // numbers
    float s; // unused here
};

// y[i] = x[i] x sigmoid(g[0]), the shared expert scaled by its own gate (one number per token).
// Thread 0 also writes sigmoid(g[0]) to sig, for the dump. One thread per number.
kernel void shexp_gate(device const float* x [[buffer(0)]],
                       device const float* g [[buffer(1)]],
                       device float* sig     [[buffer(2)]],
                       device float* y       [[buffer(3)]],
                       constant EltArgs& e   [[buffer(4)]],
                       uint i [[thread_position_in_grid]]) {
    const float s = 1.0f / (1.0f + exp(-g[0]));
    if (i == 0) {
        sig[0] = s;
    }
    if (i < e.n) {
        y[i] = x[i] * s;
    }
}

// Same layout as RouterArgs in tools/bringup.cpp and tests/moe_router.cpp.
struct RouterArgs {
    uint n_expert;  // router logits, a multiple of 4, at most 256
    uint n_used;    // experts chosen per token
    float min_sum;  // the chosen weights' sum is clamped to at least this
};

// The MoE router after its logits matvec, one SIMD group for the token.
// probs = softmax(logits), then the n_used largest probs in falling order. ids gets the expert
// numbers and weights gets, packed, the chosen probs, their sum, the clamped sum, and the probs
// divided by the clamped sum.
// Lane l holds logits 4l to 4l + 3, and 128 + 4l to 128 + 4l + 3 when there are more than 128.
// note(johnkimec): the softmax follows llama.cpp's Metal kernel_soft_max_4 (softmax.metal), which
// runs 32 threads for up to 128 logits and 64 for 256. each thread adds its 4 exps in order, then
// comes a simd_sum per 128 logits, then the sum of those. The sum of the chosen probs is in rank
// order, as kernel_sum_rows_short does.
// note(johnkimec): equal probs go lower expert number first, as in llama.cpp's fused router
// (kernel_topk_moe_f32). Metal's bitonic argsort does not promise an order for ties.
inline void route(device const float4* logits, device float4* probs, device uint* ids,
                  device float* weights, constant RouterArgs& a, uint lane) {
    constexpr uint kParts = 2; // float4s per lane
    const uint n4 = a.n_expert / 4;

    float top = -FLT_MAX;
    for (uint j = 0; j < kParts; ++j) {
        const uint g = lane + 32 * j;
        if (g < n4) {
            const float4 l4 = logits[g];
            top = max(top, max(max(l4[0], l4[1]), max(l4[2], l4[3])));
        }
    }
    top = simd_max(top);

    float4 p4[kParts];
    float sum = 0.0f;
    for (uint j = 0; j < kParts; ++j) {
        const uint g = lane + 32 * j;
        p4[j] = g < n4 ? exp(logits[g] - top) : float4(0.0f);
        const float part = simd_sum(p4[j][0] + p4[j][1] + p4[j][2] + p4[j][3]);
        sum = j == 0 ? part : sum + part;
    }
    const float inv_sum = 1.0f / sum;
    for (uint j = 0; j < kParts; ++j) {
        const uint g = lane + 32 * j;
        if (g < n4) {
            p4[j] *= inv_sum;
            probs[g] = p4[j];
        } else {
            p4[j] = float4(-1.0f); // below every prob, so never picked
        }
    }

    // One expert per round. Each lane offers its best, the SIMD group takes the largest, and the
    // lane that held it takes it out.
    float w_sum = 0.0f;
    for (uint r = 0; r < a.n_used; ++r) {
        uint mine = 4 * lane;
        float mine_p = -1.0f;
        for (uint j = 0; j < kParts; ++j) {
            for (uint c = 0; c < 4; ++c) {
                if (p4[j][c] > mine_p) {
                    mine_p = p4[j][c];
                    mine = 4 * (lane + 32 * j) + c;
                }
            }
        }
        const float best_p = simd_max(mine_p);
        const uint best = simd_min(mine_p == best_p ? mine : UINT_MAX);
        if (best / 4 % 32 == lane) {
            p4[best / 128][best % 4] = -1.0f;
        }
        w_sum += best_p;
        if (lane == 0) {
            ids[r] = best;
            weights[r] = best_p;
        }
    }
    if (lane != 0) {
        return;
    }
    const float clamped = max(w_sum, a.min_sum);
    weights[a.n_used] = w_sum;
    weights[a.n_used + 1] = clamped;
    for (uint r = 0; r < a.n_used; ++r) {
        weights[a.n_used + 2 + r] = weights[r] / clamped;
    }
}

kernel void moe_router(device const float4* logits [[buffer(0)]],
                       device float4* probs        [[buffer(1)]],
                       device uint* ids            [[buffer(2)]],
                       device float* weights       [[buffer(3)]],
                       constant RouterArgs& a      [[buffer(4)]],
                       uint lane [[thread_index_in_simdgroup]]) {
    route(logits, probs, ids, weights, a, lane);
}

// The router for a batch of tokens, one SIMD group each.
kernel void moe_router_batch(device const float4* logits [[buffer(0)]],
                             device float4* probs        [[buffer(1)]],
                             device uint* ids            [[buffer(2)]],
                             device float* weights       [[buffer(3)]],
                             constant RouterArgs& a      [[buffer(4)]],
                             uint t    [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    route(logits + t * (a.n_expert / 4), probs + t * (a.n_expert / 4), ids + t * a.n_used,
          weights + t * (2 * a.n_used + 2), a, lane);
}

// Same layout as CombineArgs in tools/bringup.cpp.
struct CombineArgs {
    uint n_embd; // numbers per expert output
    uint n_used; // experts chosen per token
};

// The routed experts' outputs mixed by their weights, then the shared expert added. One thread per
// number i: weighted[s][i] = down[s][i] x w[s], moe_out[i] = the weighted sum over s in slot order,
// ffn_out[i] = moe_out[i] + shexp[i].
// note(johnkimec): slot order, as llama.cpp adds ffn_moe_weighted's views one by one
// (build_moe_ffn in src/llama-graph.cpp), so the float sums round the same way.
kernel void moe_combine(device const float* down [[buffer(0)]],
                        device const float* w    [[buffer(1)]],
                        device const float* shexp [[buffer(2)]],
                        device float* weighted   [[buffer(3)]],
                        device float* moe_out    [[buffer(4)]],
                        device float* ffn_out    [[buffer(5)]],
                        constant CombineArgs& a  [[buffer(6)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= a.n_embd) {
        return;
    }
    float sum = 0.0f;
    for (uint s = 0; s < a.n_used; ++s) {
        const float v = down[s * a.n_embd + i] * w[s];
        weighted[s * a.n_embd + i] = v;
        sum = s == 0 ? v : sum + v;
    }
    moe_out[i] = sum;
    ffn_out[i] = sum + shexp[i];
}

// shexp_gate for a batch of tokens, one gate number each. One thread per number.
kernel void shexp_gate_batch(device const float* x [[buffer(0)]],
                             device const float* g [[buffer(1)]],
                             device float* y       [[buffer(2)]],
                             constant EltArgs& e   [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    y[i] = x[i] * (1.0f / (1.0f + exp(-g[i / e.n])));
}

// moe_combine for a batch of tokens, only the final sum. w is all of the router's weights output.
// The ones used here, divided by their sum, are a token's last n_used. One thread per number.
kernel void moe_combine_batch(device const float* down [[buffer(0)]],
                              device const float* w    [[buffer(1)]],
                              device const float* shexp [[buffer(2)]],
                              device float* ffn_out    [[buffer(3)]],
                              constant CombineArgs& a  [[buffer(4)]],
                              uint i [[thread_position_in_grid]]) {
    const uint t = i / a.n_embd;
    device const float* wt = w + t * (2 * a.n_used + 2) + a.n_used + 2;
    device const float* dt = down + t * a.n_used * a.n_embd + i % a.n_embd;
    float sum = 0.0f;
    for (uint s = 0; s < a.n_used; ++s) {
        const float v = dt[s * a.n_embd] * wt[s];
        sum = s == 0 ? v : sum + v;
    }
    ffn_out[i] = sum + shexp[i];
}

// Same layout as TileArgs in tools/bringup.cpp.
struct TileArgs {
    uint n_experts; // at most 256
    uint max_tile;  // most choices per tile
    uint stride;    // places per expert in order, the most choices one expert can get
};

// The expert choices of a batch (tokens x 8 slots) put together by expert, for q4k_experts_batch.
// Choice c is token x 8 + slot. Expert e's choices go to order[e x stride] and on, count[e] of
// them. count must be 0 before. One thread per choice.
// note(johnkimec): the threads of one expert take their places in any order. that decides which
// choices share a tile, not what any of them gets.
kernel void expert_order(device const uint* ids    [[buffer(0)]],
                         device uint* order        [[buffer(1)]],
                         device atomic_uint* count [[buffer(2)]],
                         constant TileArgs& a      [[buffer(3)]],
                         uint c [[thread_position_in_grid]]) {
    const uint e = ids[c];
    const uint place = atomic_fetch_add_explicit(&count[e], 1u, memory_order_relaxed);
    order[e * a.stride + place] = c;
}

// Cuts each expert's choices into tiles of at most max_tile. tiles[0] is how many there are, then 3
// numbers for each, the expert, its first place in order and its choices. Sets count back to 0 for
// the next layer. One threadgroup of 256 threads, one per expert.
// note(johnkimec): follows the tile list of kernel_mul_mm_id_map0 (mul_mm.metal in ggml-metal).
// that one counts in one threadgroup, without atomics.
kernel void expert_tiles(device uint* count   [[buffer(0)]],
                         device uint* tiles   [[buffer(1)]],
                         constant TileArgs& a [[buffer(2)]],
                         uint e    [[thread_index_in_threadgroup]],
                         uint sg   [[simdgroup_index_in_threadgroup]],
                         uint n_sg [[simdgroups_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[32]; // tiles per SIMD group
    const uint n = e < a.n_experts ? count[e] : 0;
    const uint mine = (n + a.max_tile - 1) / a.max_tile;
    uint at = simd_prefix_exclusive_sum(mine);
    const uint sum = simd_sum(mine);
    if (lane == 0) {
        sums[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = 0;
    for (uint s = 0; s < n_sg; ++s) {
        at += s < sg ? sums[s] : 0;
        total += sums[s];
    }
    if (e == 0) {
        tiles[0] = total;
    }
    for (uint k = 0; k < n; k += a.max_tile) {
        tiles[1 + 3 * at] = e;
        tiles[2 + 3 * at] = e * a.stride + k;
        tiles[3 + 3 * at] = min(n - k, a.max_tile);
        ++at;
    }
    if (e < a.n_experts) {
        count[e] = 0;
    }
}
