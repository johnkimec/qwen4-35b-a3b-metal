// RMSNorm over groups of n numbers, y = x / sqrt(mean(x^2) + eps), each group on its own. rms_norm
// has no weight, a mul after it applies one. rms_norm_mul does both.
#include <metal_stdlib>
using namespace metal;

// Same layout as NormArgs in src/kernel_args.h.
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

// Same layout as NormMulArgs in src/kernel_args.h.
struct NormMulArgs {
    uint n;    // numbers per group
    float eps;
    uint n_w;  // groups that w holds, after them it starts over
};

// note(johnkimec): Metal's fast math may turn (x * scale) * w into x * (scale * w), which rounds
// differently. safe math keeps the order.
#pragma METAL fp math_mode(safe)
static inline float mul3(float x, float scale, float w) {
    return (x * scale) * w;
}
#pragma METAL fp math_mode(fast)

// rms_norm, then times w, in one pass, for batches of tokens. The same sums and roundings as
// rms_norm and mul_head. kPer is the numbers per thread, n / threads per threadgroup.
// note(johnkimec): follows the norm and mul that llama.cpp fuses (ggml-metal-fusion.cpp). in two
// passes the blends' norms took 10 ms per batch of 512 tokens instead of 4.
#define UNROLL _Pragma("clang loop unroll(full)")
template <uint kPer>
kernel void rms_norm_mul(device const float* x     [[buffer(0)]],
                         device const float* w     [[buffer(1)]],
                         device float* y           [[buffer(2)]],
                         constant NormMulArgs& a   [[buffer(3)]],
                         uint group     [[threadgroup_position_in_grid]],
                         uint tid       [[thread_index_in_threadgroup]],
                         uint n_threads [[threads_per_threadgroup]],
                         uint sg        [[simdgroup_index_in_threadgroup]],
                         uint n_sg      [[simdgroups_per_threadgroup]],
                         uint lane      [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32]; // one per SIMD group
    device const float* xg = x + ulong(group) * a.n + tid;
    device const float* wg = w + group % a.n_w * a.n + tid;
    device float* yg = y + ulong(group) * a.n + tid;

    float v[kPer];
    float g[kPer];
    UNROLL for (uint k = 0; k < kPer; ++k) {
        v[k] = xg[k * n_threads];
        g[k] = wg[k * n_threads];
    }
    float sum = 0.0f;
    UNROLL for (uint k = 0; k < kPer; ++k) {
        sum += v[k] * v[k];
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
    UNROLL for (uint k = 0; k < kPer; ++k) {
        yg[k * n_threads] = mul3(v[k], scale, g[k]);
    }
}
typedef decltype(rms_norm_mul<1>) rms_norm_mul_t;
template [[host_name("rms_norm_mul_1")]] kernel rms_norm_mul_t rms_norm_mul<1>;
template [[host_name("rms_norm_mul_8")]] kernel rms_norm_mul_t rms_norm_mul<8>;
