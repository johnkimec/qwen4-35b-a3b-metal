// Hyper-connection steps around each block. hc_pre_gated mixes the residual streams into the
// block's input, hc_post adds the block's output back into each stream.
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

// out[s][i] = residual[s][i] + block[i] x 2 sigmoid(inject[s]). Each stream adds the same block
// output, scaled by its own weight. One thread per number of one stream (n_embd x n_streams).
// note(johnkimec): 2 sigmoid centres the weights on 1, so a zero inject is a plain residual add
// (build_hc_combine in llama.cpp's qwen4exp.cpp).
kernel void hc_post(device const float* residual [[buffer(0)]],
                    device const float* block    [[buffer(1)]],
                    device const float* inject   [[buffer(2)]],
                    device float* out            [[buffer(3)]],
                    constant HcArgs& a           [[buffer(4)]],
                    uint j [[thread_position_in_grid]]) {
    if (j >= a.n_embd * a.n_streams) {
        return;
    }
    const uint s = j / a.n_embd;
    const float w = (1.0f / (1.0f + exp(-inject[s]))) * 2.0f;
    out[j] = block[j % a.n_embd] * w + residual[j];
}
