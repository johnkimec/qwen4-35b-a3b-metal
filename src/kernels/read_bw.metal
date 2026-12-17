// Streaming reads for the bandwidth test. CAR-7.
#include <metal_stdlib>
using namespace metal;

// note(johnkimec): both kernels xor what they read. out[gid] is the thread's xor, and the xor of
// all out[] is the xor of the whole range for any grid size, so the host can check that the GPU
// read every byte. four accumulators keep four loads in flight per thread.

// Grid-stride: thread gid reads 16-byte words gid, gid + nt, gid + 2 nt, ...
// note(johnkimec): a SIMD group reads 512 consecutive bytes per load, but each thread's loads are
// nt * 16 bytes apart, so a wave of resident threads touches thin strips across the whole range.
kernel void read_bw(device const uint4* src [[buffer(0)]],
                    device uint* out        [[buffer(1)]],
                    constant ulong& n16     [[buffer(2)]],
                    uint gid [[thread_position_in_grid]],
                    uint nt  [[threads_per_grid]]) {
    uint4 a0 = 0;
    uint4 a1 = 0;
    uint4 a2 = 0;
    uint4 a3 = 0;
    const ulong step = nt;
    ulong i = gid;
    for (; i + 3 * step < n16; i += 4 * step) {
        a0 ^= src[i];
        a1 ^= src[i + step];
        a2 ^= src[i + 2 * step];
        a3 ^= src[i + 3 * step];
    }
    for (; i < n16; i += step) {
        a0 ^= src[i];
    }
    const uint4 a = a0 ^ a1 ^ a2 ^ a3;
    out[gid] = a.x ^ a.y ^ a.z ^ a.w;
}

// Block: threadgroup g reads its own contiguous chunk, g * n16 / groups onward.
// note(johnkimec): each group streams one region front to back, the way a matvec reads a
// weight row. 32-bit indices inside the chunk, so less 64-bit math per load.
kernel void read_bw_block(device const uint4* src [[buffer(0)]],
                          device uint* out        [[buffer(1)]],
                          constant ulong& n16     [[buffer(2)]],
                          uint gid    [[thread_position_in_grid]],
                          uint tid    [[thread_position_in_threadgroup]],
                          uint group  [[threadgroup_position_in_grid]],
                          uint tgs    [[threads_per_threadgroup]],
                          uint groups [[threadgroups_per_grid]]) {
    const ulong per = (n16 + groups - 1) / groups;
    const ulong begin = min(ulong(group) * per, n16);
    const ulong end = min(begin + per, n16);
    device const uint4* p = src + begin;
    const uint len = uint(end - begin);
    uint4 a0 = 0;
    uint4 a1 = 0;
    uint4 a2 = 0;
    uint4 a3 = 0;
    uint i = tid;
    for (; i + 3 * tgs < len; i += 4 * tgs) {
        a0 ^= p[i];
        a1 ^= p[i + tgs];
        a2 ^= p[i + 2 * tgs];
        a3 ^= p[i + 3 * tgs];
    }
    for (; i < len; i += tgs) {
        a0 ^= p[i];
    }
    const uint4 a = a0 ^ a1 ^ a2 ^ a3;
    out[gid] = a.x ^ a.y ^ a.z ^ a.w;
}
