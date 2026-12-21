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
