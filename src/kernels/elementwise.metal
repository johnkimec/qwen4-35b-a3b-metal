// Element-wise ops on fp32 vectors, one thread per number.
#include <metal_stdlib>
using namespace metal;

// Same layout as EltArgs in tools/bringup.cpp.
struct EltArgs {
    uint n;  // numbers
    float s; // the factor, for scale only
};

// y[i] = a[i] times b[i].
kernel void mul_f32(device const float* a [[buffer(0)]],
                    device const float* b [[buffer(1)]],
                    device float* y       [[buffer(2)]],
                    constant EltArgs& e   [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < e.n) {
        y[i] = a[i] * b[i];
    }
}

// y[i] = x[i] times s. x and y may be the same buffer.
kernel void scale_f32(device const float* x [[buffer(0)]],
                      device float* y       [[buffer(1)]],
                      constant EltArgs& e   [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < e.n) {
        y[i] = x[i] * e.s;
    }
}

// y = silu(x) = x / (1 + exp(-x)).
kernel void silu_f32(device const float* x [[buffer(0)]],
                     device float* y       [[buffer(1)]],
                     constant EltArgs& e   [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < e.n) {
        const float v = x[i];
        y[i] = v / (1.0f + exp(-v));
    }
}

// y[i] = silu(gate[i]) x up[i], the SwiGLU of an FFN.
kernel void swiglu_f32(device const float* gate [[buffer(0)]],
                       device const float* up   [[buffer(1)]],
                       device float* y          [[buffer(2)]],
                       constant EltArgs& e      [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i < e.n) {
        const float g = gate[i];
        y[i] = (g / (1.0f + exp(-g))) * up[i];
    }
}
