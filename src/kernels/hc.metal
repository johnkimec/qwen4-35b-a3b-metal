// Hyper-connection steps around each block. hc_pre_gated mixes the residual streams into the
// block's input.
#include <metal_stdlib>
using namespace metal;

// Same layout as HcArgs in tools/bringup.cpp.
struct HcArgs {
    uint n_embd;    // numbers per stream
    uint n_streams;
};

// mixed[i] is the mean over streams s of x[s][i] times sigmoid(gate[s][i]). x and gate hold the
// streams one after another, n_embd numbers each. One thread per output number.
// note(johnkimec): sums the streams, then scales once, as ggml's fused dsv4_hc_pre does on the CPU.
kernel void hc_pre_gated(device const float* x    [[buffer(0)]],
                         device const float* gate [[buffer(1)]],
                         device float* mixed      [[buffer(2)]],
                         constant HcArgs& a       [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= a.n_embd) {
        return;
    }
    float sum = 0.0f;
    for (uint s = 0; s < a.n_streams; ++s) {
        const uint j = s * a.n_embd + i;
        sum += x[j] * (1.0f / (1.0f + exp(-gate[j])));
    }
    mixed[i] = sum * (1.0f / float(a.n_streams));
}
