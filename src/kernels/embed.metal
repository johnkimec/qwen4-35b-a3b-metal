// Token embedding, one row of a Q8_0 table unpacked to fp32. Writes the row once (model.input_embed)
// and once per residual stream (hc_init).
#include <metal_stdlib>
using namespace metal;

// Same layout as ggml's block_q8_0, 32 weights in 34 bytes.
struct block_q8_0 {
    half d;       // scale
    char qs[32];  // weight = d x qs[i]
};

// Same layout as EmbedArgs in tools/bringup.cpp.
struct EmbedArgs {
    uint n_embd;    // weights per row, a multiple of 32
    uint n_streams; // residual streams
};

// One thread per output number. table is the whole token_embd tensor.
// note(johnkimec): the token id comes from a buffer, not from the host as a constant, so later the
// GPU's own pick of the next token can feed this kernel with no CPU round trip.
kernel void embed_q8_0(device const block_q8_0* table [[buffer(0)]],
                       device const uint* token       [[buffer(1)]],
                       device float* x                [[buffer(2)]],
                       device float* streams          [[buffer(3)]],
                       constant EmbedArgs& a          [[buffer(4)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= a.n_embd) {
        return;
    }
    const uint blocks_per_row = a.n_embd / 32;
    device const block_q8_0& b = table[ulong(token[0]) * blocks_per_row + i / 32];
    const float v = float(b.d) * float(b.qs[i % 32]);
    x[i] = v;
    for (uint s = 0; s < a.n_streams; ++s) {
        streams[s * a.n_embd + i] = v;
    }
}

// The embeddings of a batch of tokens, each as its 4 equal streams, for reading a prompt in batches.
// One thread per number of one stream.
kernel void embed_batch(device const block_q8_0* table [[buffer(0)]],
                        device const uint* tokens      [[buffer(1)]],
                        device float* streams          [[buffer(2)]],
                        constant EmbedArgs& a          [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    const uint t = i / a.n_embd;
    const uint c = i % a.n_embd;
    device const block_q8_0& b = table[ulong(tokens[t]) * (a.n_embd / 32) + c / 32];
    const float v = float(b.d) * float(b.qs[c % 32]);
    for (uint s = 0; s < a.n_streams; ++s) {
        streams[(t * a.n_streams + s) * a.n_embd + c] = v;
    }
}
