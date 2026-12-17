// Position-dependent hash of a byte range, to check that the GPU reads the bytes the CPU sees.
// CAR-7. tools/gguf_map.cpp computes the same hash on the CPU.
#include <metal_stdlib>
using namespace metal;

// Same layout as HashArgs in tools/gguf_map.cpp.
struct HashArgs {
    ulong n_words;    // 4-byte words to hash, from the start of the bound range
    uint chunk_words; // words per threadgroup, a multiple of 4
};

// note(johnkimec): the hash is a sum, so threads can add in any order. each term mixes in the
// word's index, so a read from the wrong offset, or two swapped words, changes the result
// (a plain xor would not see swaps). the index is the low 32 bits, same as the CPU side.
static inline uint mix(uint w, uint i) { return (w ^ (i * 0x9E3779B1u)) * 0x85EBCA77u; }

// One threadgroup per chunk. out[group] is the sum of mix(word i, i) over the chunk's words.
kernel void hash_chunks(device const uint4* src [[buffer(0)]],
                        device uint* out        [[buffer(1)]],
                        constant HashArgs& a    [[buffer(2)]],
                        uint tid   [[thread_position_in_threadgroup]],
                        uint group [[threadgroup_position_in_grid]],
                        uint tgs   [[threads_per_threadgroup]],
                        uint lane  [[thread_index_in_simdgroup]],
                        uint sg    [[simdgroup_index_in_threadgroup]],
                        uint n_sg  [[simdgroups_per_threadgroup]]) {
    const ulong begin = ulong(group) * a.chunk_words;
    const ulong end = min(begin + a.chunk_words, a.n_words);

    // Whole 16-byte words. A group streams its chunk front to back, like read_bw_block.
    device const uint4* p = src + begin / 4;
    const uint n4 = uint(end / 4 - begin / 4);
    const uint base = uint(begin);
    uint h = 0;
    for (uint j = tid; j < n4; j += tgs) {
        const uint4 w = p[j];
        const uint i = base + j * 4;
        h += mix(w.x, i) + mix(w.y, i + 1) + mix(w.z, i + 2) + mix(w.w, i + 3);
    }
    // The last 1-3 words when n_words is not a multiple of 4.
    if (tid == 0) {
        device const uint* words = (device const uint*)src;
        for (ulong i = end / 4 * 4; i < end; ++i) {
            h += mix(words[i], uint(i));
        }
    }

    threadgroup uint partial[32];
    h = simd_sum(h);
    if (lane == 0) {
        partial[sg] = h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint total = 0;
        for (uint s = 0; s < n_sg; ++s) {
            total += partial[s];
        }
        out[group] = total;
    }
}
