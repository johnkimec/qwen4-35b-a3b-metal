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

// Same layout as RouterArgs in tools/bringup.cpp.
struct RouterArgs {
    uint n_expert;  // router logits, a multiple of 4, at most 128
    uint n_used;    // experts chosen per token, at most 16
    float min_sum;  // the chosen weights' sum is clamped to at least this
};

// The MoE router after its logits matvec, one SIMD group for the token.
// probs = softmax(logits), then the n_used largest probs in falling order. ids gets the expert
// numbers and weights gets, packed, the chosen probs, their sum, the clamped sum, and the probs
// divided by the clamped sum.
// note(johnkimec): the softmax follows llama.cpp's Metal kernel_soft_max_4 (softmax.metal) with
// 32 threads, so lane l takes logits 4l to 4l + 3, and the sum adds each lane's 4 exps in order,
// then simd_sum. The sum of the chosen probs is in rank order, as kernel_sum_rows_short does.
// note(johnkimec): equal probs go lower expert number first. Metal's bitonic argsort does not
// promise an order for ties.
kernel void moe_router(device const float4* logits [[buffer(0)]],
                       device float4* probs        [[buffer(1)]],
                       device uint* ids            [[buffer(2)]],
                       device float* weights       [[buffer(3)]],
                       constant RouterArgs& a      [[buffer(4)]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint n4 = a.n_expert / 4;
    const float4 l4 = lane < n4 ? logits[lane] : float4(-INFINITY);
    const float max_val = simd_max(max(max(l4[0], l4[1]), max(l4[2], l4[3])));
    const float4 e4 = lane < n4 ? exp(l4 - max_val) : float4(0.0f);
    const float sum = simd_sum(e4[0] + e4[1] + e4[2] + e4[3]);
    const float4 p4 = e4 * (1.0f / sum);
    if (lane < n4) {
        probs[lane] = p4;
    }

    // Every lane gathers all probs. Lane 0 picks and writes.
    float p[128];
    for (uint j = 0; j < n4; ++j) {
        const float4 q = simd_shuffle(p4, ushort(j));
        p[4 * j] = q[0];
        p[4 * j + 1] = q[1];
        p[4 * j + 2] = q[2];
        p[4 * j + 3] = q[3];
    }
    if (lane != 0) {
        return;
    }
    uint chosen[16];
    float w_sum = 0.0f;
    for (uint r = 0; r < a.n_used; ++r) {
        uint best = 0;
        float best_p = -INFINITY;
        for (uint i = 0; i < a.n_expert; ++i) {
            bool taken = false;
            for (uint k = 0; k < r; ++k) {
                taken = taken || chosen[k] == i;
            }
            if (!taken && p[i] > best_p) {
                best = i;
                best_p = p[i];
            }
        }
        chosen[r] = best;
        ids[r] = best;
        weights[r] = best_p;
        w_sum += best_p;
    }
    const float clamped = max(w_sum, a.min_sum);
    weights[a.n_used] = w_sum;
    weights[a.n_used + 1] = clamped;
    for (uint r = 0; r < a.n_used; ++r) {
        weights[a.n_used + 2 + r] = weights[r] / clamped;
    }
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
