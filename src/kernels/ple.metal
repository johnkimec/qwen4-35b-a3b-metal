// PLE, the n-gram embedding added at the start of layer 1 (build_inp_ple and build_ple in
// llama.cpp's src/models/qwen4exp.cpp).
#include <metal_stdlib>
using namespace metal;

// Same layout as ggml's block_iq4_nl, 32 weights in 18 bytes.
struct block_iq4_nl {
    half d;        // scale
    uchar qs[16];  // two 4-bit codes per byte, weight = d x kLevels[code]
};

// note(johnkimec): kvalues_iq4nl_f in ggml-metal/kernels/common.h. the levels are uneven, closer
// together near 0.
constant float kLevels[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                              1,    13,   25,  38,  53,  69,  89,  113};

// Same layout as PleLookupArgs in tools/bringup.cpp.
struct PleLookupArgs {
    uint head_dim; // weights per row, a multiple of 32
};

// ple_embd: the rows numbered in rows, unpacked to fp32 and laid end to end. One thread per output
// number. table is the whole per_layer_token_embd tensor.
kernel void ple_lookup(device const block_iq4_nl* table [[buffer(0)]],
                       device const uint* rows          [[buffer(1)]],
                       device float* out                [[buffer(2)]],
                       constant PleLookupArgs& a        [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    const uint col = i % a.head_dim;
    const ulong first = ulong(rows[i / a.head_dim]) * (a.head_dim / 32);
    device const block_iq4_nl& b = table[first + col / 32];
    // The low halves of the 16 bytes are weights 0 to 15, the high halves 16 to 31.
    const uint j = col % 32;
    const uchar q = b.qs[j % 16];
    const uint code = j < 16 ? (q & 0xF) : (q >> 4);
    out[i] = float(b.d) * kLevels[code];
}

// Same layout as PleGateArgs in tools/bringup.cpp.
struct PleGateArgs {
    uint n_embd;   // numbers per stream
    float scale;   // 1 / sqrt(n_embd)
    float min_abs; // |s| is raised to at least this before the square root
};

// The PLE gate of each stream, then the value scaled by it. For stream h, s = dot(key[h],
// query[h]) x scale, gate[h] = sigmoid(sign(s) x sqrt(|s|)), gated[h][i] = value[i] x gate[h].
// One threadgroup per stream, at most 1024 threads. key and query hold the streams end to end,
// normed already. value is one vector shared by all streams.
kernel void ple_gate(device const float* key   [[buffer(0)]],
                     device const float* query [[buffer(1)]],
                     device const float* value [[buffer(2)]],
                     device float* gate        [[buffer(3)]],
                     device float* gated       [[buffer(4)]],
                     constant PleGateArgs& a   [[buffer(5)]],
                     uint h         [[threadgroup_position_in_grid]],
                     uint tid       [[thread_index_in_threadgroup]],
                     uint n_threads [[threads_per_threadgroup]],
                     uint sg        [[simdgroup_index_in_threadgroup]],
                     uint n_sg      [[simdgroups_per_threadgroup]],
                     uint lane      [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32]; // one per SIMD group
    const ulong first = ulong(h) * a.n_embd;

    float sum = 0.0f;
    for (uint i = tid; i < a.n_embd; i += n_threads) {
        sum += key[first + i] * query[first + i];
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint k = 0; k < n_sg; ++k) {
        total += partial[k];
    }

    const float s = total * a.scale;
    const float root = sign(s) * sqrt(max(fabs(s), a.min_abs));
    const float g = 1.0f / (1.0f + exp(-root));
    if (tid == 0) {
        gate[h] = g;
    }
    for (uint i = tid; i < a.n_embd; i += n_threads) {
        gated[first + i] = value[i] * g;
    }
}

// Same layout as PleConvArgs in tools/bringup.cpp.
struct PleConvArgs {
    uint n_channels; // all streams end to end
};

constant uint kDilation = 3; // qwen4exp.ple.ngram_size
constant uint kHist = 9;     // inputs kept per channel, (4 taps - 1) x kDilation

// A bf16 is the top 16 bits of a float, so widening one is a shift.
inline float bf16_to_float(ushort u) {
    return as_type<float>(uint(u) << 16);
}

// a + (b + c), added in that order.
// note(johnkimec): Metal's default fast math regroups this to (a + b) + c (seen against NumPy).
// llama.cpp adds in two ops, which cannot be regrouped.
inline float add_right_first(float a, float b, float c) {
#pragma METAL fp math_mode(safe)
    return a + (b + c);
}

// The dilated causal convolution over each channel c, then silu, then the sum into the streams.
//   acc    = hist[c][0] w[c][0] + hist[c][3] w[c][1] + hist[c][6] w[c][2] + x[c] w[c][3]
//   out[c] = silu(acc)
//   sum[c] = streams[c] + (gated[c] + out[c])
// hist holds the 9 inputs before this token per channel, oldest first, and is moved on by one in
// place. So the taps read the tokens 9, 6 and 3 back and the current one. x is the normed gated
// value, w is ple_conv1d (BF16), 4 taps per channel. One thread per channel, so each thread owns
// its history row.
// note(johnkimec): the taps are summed from the oldest, as kernel_conv_2d_dw does in
// ggml-metal/kernels/conv.metal.
kernel void ple_conv(device const float* x       [[buffer(0)]],
                     device const ushort* w      [[buffer(1)]],
                     device float* hist          [[buffer(2)]],
                     device const float* streams [[buffer(3)]],
                     device const float* gated   [[buffer(4)]],
                     device float* out           [[buffer(5)]],
                     device float* sum           [[buffer(6)]],
                     constant PleConvArgs& a     [[buffer(7)]],
                     uint c [[thread_position_in_grid]]) {
    if (c >= a.n_channels) {
        return;
    }
    device float* h = hist + ulong(c) * kHist;
    device const ushort* wc = w + ulong(c) * 4;
    const float xc = x[c];
    float acc = 0.0f;
    for (uint k = 0; k < 3; ++k) {
        acc += h[k * kDilation] * bf16_to_float(wc[k]);
    }
    acc += xc * bf16_to_float(wc[3]);
    const float v = acc / (1.0f + exp(-acc));
    out[c] = v;
    sum[c] = add_right_first(streams[c], gated[c], v);

    for (uint k = 0; k + 1 < kHist; ++k) {
        h[k] = h[k + 1];
    }
    h[kHist - 1] = xc;
}

// The two steps of PLE that are not plain matrix products or norms, for a batch of tokens. Every
// buffer but the history holds one token after the other.

// ple_gate, without its own output. One threadgroup per token and stream.
kernel void ple_gate_batch(device const float* key   [[buffer(0)]],
                           device const float* query [[buffer(1)]],
                           device const float* value [[buffer(2)]],
                           device float* gated       [[buffer(3)]],
                           constant PleGateArgs& a   [[buffer(4)]],
                           uint g         [[threadgroup_position_in_grid]],
                           uint tid       [[thread_index_in_threadgroup]],
                           uint n_threads [[threads_per_threadgroup]],
                           uint sg        [[simdgroup_index_in_threadgroup]],
                           uint n_sg      [[simdgroups_per_threadgroup]],
                           uint lane      [[thread_index_in_simdgroup]]) {
    constexpr uint kStreams = 4;
    threadgroup float partial[32]; // one per SIMD group
    const uint first = g * a.n_embd;
    float sum = 0.0f;
    for (uint i = tid; i < a.n_embd; i += n_threads) {
        sum += key[first + i] * query[first + i];
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint k = 0; k < n_sg; ++k) {
        total += partial[k];
    }
    const float s = total * a.scale;
    const float root = sign(s) * sqrt(max(fabs(s), a.min_abs));
    const float gate = 1.0f / (1.0f + exp(-root));
    for (uint i = tid; i < a.n_embd; i += n_threads) {
        gated[first + i] = value[g / kStreams * a.n_embd + i] * gate;
    }
}

// Same layout as PleConvBatchArgs in tools/bringup.cpp.
struct PleConvBatchArgs {
    uint n_tokens;
    uint n_channels; // all streams end to end
};

// ple_conv, only the final sum. One thread per channel takes the tokens in order.
kernel void ple_conv_batch(device const float* x         [[buffer(0)]],
                           device const ushort* w        [[buffer(1)]],
                           device float* hist            [[buffer(2)]],
                           device const float* streams   [[buffer(3)]],
                           device const float* gated     [[buffer(4)]],
                           device float* sum             [[buffer(5)]],
                           constant PleConvBatchArgs& a  [[buffer(6)]],
                           uint c [[thread_position_in_grid]]) {
    device float* h = hist + ulong(c) * kHist;
    float in[kHist + 1]; // the 9 inputs before the token, then its own
    for (uint k = 0; k < kHist; ++k) {
        in[k] = h[k];
    }
    for (uint t = 0; t < a.n_tokens; ++t) {
        const uint i = t * a.n_channels + c;
        in[kHist] = x[i];
        float acc = 0.0f;
        for (uint k = 0; k < 4; ++k) {
            acc += in[k * kDilation] * bf16_to_float(w[ulong(c) * 4 + k]);
        }
        const float v = acc / (1.0f + exp(-acc));
        sum[i] = add_right_first(streams[i], gated[i], v);
        for (uint k = 0; k < kHist; ++k) {
            in[k] = in[k + 1];
        }
    }
    for (uint k = 0; k < kHist; ++k) {
        h[k] = in[k];
    }
}
