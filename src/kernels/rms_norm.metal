// RMSNorm over groups of n numbers, y = x / sqrt(mean(x^2) + eps), each group on its own. No
// weight here, a mul after it applies one.
#include <metal_stdlib>
using namespace metal;

// Same layout as NormArgs in tools/bringup.cpp.
struct NormArgs {
    uint n;    // numbers per group
    float eps;
};

// One threadgroup per group. Each thread sums the squares of every n_threads-th number, the SIMD
// groups add up their sums through threadgroup memory, then each thread scales the same numbers.
// note(johnkimec): mean then 1 / sqrt, as ggml's CPU rms_norm does, so the scale rounds the same.
kernel void rms_norm(device const float* x  [[buffer(0)]],
                     device float* y        [[buffer(1)]],
                     constant NormArgs& a   [[buffer(2)]],
                     uint group     [[threadgroup_position_in_grid]],
                     uint tid       [[thread_index_in_threadgroup]],
                     uint n_threads [[threads_per_threadgroup]],
                     uint sg        [[simdgroup_index_in_threadgroup]],
                     uint n_sg      [[simdgroups_per_threadgroup]],
                     uint lane      [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32]; // one per SIMD group, at most 1024 threads
    device const float* xg = x + ulong(group) * a.n;
    device float* yg = y + ulong(group) * a.n;

    float sum = 0.0f;
    for (uint i = tid; i < a.n; i += n_threads) {
        sum += xg[i] * xg[i];
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < n_sg; ++s) {
        total += partial[s];
    }

    const float scale = 1.0f / sqrt(total / float(a.n) + a.eps);
    for (uint i = tid; i < a.n; i += n_threads) {
        yg[i] = xg[i] * scale;
    }
}
