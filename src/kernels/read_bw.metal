// Streaming read for the bandwidth test. CAR-7.
#include <metal_stdlib>
using namespace metal;

// note(johnkimec): thread gid reads 16-byte words gid, gid + nt, gid + 2 nt, ... so a SIMD group
// reads 512 consecutive bytes per load. four accumulators keep four loads in flight.
// out[gid] is the thread's xor. the xor of all out[] is the xor of the whole buffer for any
// grid size, so the host can check that the GPU read every byte.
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
