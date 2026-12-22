// PLE, the n-gram embedding added at the start of layer 1 (build_inp_ple in llama.cpp's
// src/models/qwen4exp.cpp).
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
