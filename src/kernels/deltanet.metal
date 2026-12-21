// Gated DeltaNet, one token at a time (decode).
#include <metal_stdlib>
using namespace metal;

// Same layout as GateArgs in tools/bringup.cpp.
struct GateArgs {
    uint n_heads; // value heads
};

// The two numbers per value head h that steer its state update.
//   beta[h] = sigmoid(ba[h]), how strongly this token writes into the state
//   gate[h] = ssm_a[h] x softplus(ba[n_heads + h] + dt[h]), the log of how much the state decays
// ba is the ssm_beta_alpha matvec, beta for each head, then alpha for each head. One thread per
// head.
// note(johnkimec): ssm_a is stored as -exp(A_log) (all 32 values negative in the tiny GGUF), so
// gate is at most 0 and exp(gate) is a decay between 0 and 1.
// note(johnkimec): softplus returns x above 20, as ggml's CPU op does.
kernel void gdn_gates(device const float* ba       [[buffer(0)]],
                      device const float* dt       [[buffer(1)]],
                      device const float* ssm_a    [[buffer(2)]],
                      device float* beta           [[buffer(3)]],
                      device float* a_softplus     [[buffer(4)]],
                      device float* gate           [[buffer(5)]],
                      constant GateArgs& a         [[buffer(6)]],
                      uint h [[thread_position_in_grid]]) {
    if (h >= a.n_heads) {
        return;
    }
    beta[h] = 1.0f / (1.0f + exp(-ba[h]));
    const float v = ba[a.n_heads + h] + dt[h];
    const float sp = v > 20.0f ? v : log(1.0f + exp(v));
    a_softplus[h] = sp;
    gate[h] = sp * ssm_a[h];
}
