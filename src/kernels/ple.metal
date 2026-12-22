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
