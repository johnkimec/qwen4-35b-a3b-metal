// Hyper-connection steps around each block. hc_norm, hc_down and hc_up_mix turn the residual streams
// into the block's input (build_hc_mix in llama.cpp's qwen4exp.cpp), hc_post adds the block's output
// back into each stream. hc_post_norm is hc_post and the next blend's hc_norm in one.
#include <metal_stdlib>
using namespace metal;

// Same layout as HcArgs in src/kernel_args.h.
struct HcArgs {
    uint n_embd;    // numbers per stream
    uint n_streams;
};

// Same layout as HcMixArgs in src/kernel_args.h.
struct HcMixArgs {
    uint n_embd;    // numbers per stream
    uint n_streams; // 4
    uint n_low;     // the low rank, 256
    uint n_down;    // rows of the down matrix, n_low then one inject row per stream
    float eps;      // of the RMS norm
};

// note(johnkimec): the loops marked UNROLL send many reads out before the first one is needed. a
// loop that reads one number and uses it waits for memory at every turn.
#define UNROLL _Pragma("clang loop unroll(full)")

// Step 1. Each stream RMS-normed on its own (norm), then times gamma (hc_norm). One threadgroup per
// stream, the same sums in the same order as rms_norm in rms_norm.metal.
kernel void hc_norm(device const float* x     [[buffer(0)]],
                    device const float* gamma [[buffer(1)]],
                    device float* norm        [[buffer(2)]],
                    device float* y           [[buffer(3)]],
                    constant HcMixArgs& a     [[buffer(4)]],
                    uint stream    [[threadgroup_position_in_grid]],
                    uint tid       [[thread_index_in_threadgroup]],
                    uint n_threads [[threads_per_threadgroup]],
                    uint sg        [[simdgroup_index_in_threadgroup]],
                    uint n_sg      [[simdgroups_per_threadgroup]],
                    uint lane      [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32]; // one per SIMD group
    constexpr uint kPer = 8;       // numbers per thread, n_embd / n_threads
    const uint first = stream * a.n_embd + tid;

    float v[kPer];
    float g[kPer];
    UNROLL for (uint k = 0; k < kPer; ++k) {
        v[k] = x[first + k * n_threads];
        g[k] = gamma[first + k * n_threads];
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

    const float scale = 1.0f / sqrt(total / float(a.n_embd) + a.eps);
    UNROLL for (uint k = 0; k < kPer; ++k) {
        const float n = v[k] * scale;
        norm[first + k * n_threads] = n;
        y[first + k * n_threads] = n * g[k];
    }
}

// Part p of a matrix row, 8 weights, dotted with its 8 numbers of x. The two types of the blends'
// matrices, Q8_0 (attention blend) and BF16 (FFN blend and final mix).
// note(johnkimec): the same arithmetic as q8_0_matvec.metal and bf16_matvec.metal.
struct RowQ8_0 {
    struct Block {
        half d;      // scale
        char qs[32]; // weight = d x qs[i]
    };
    static uint row_bytes(uint n_in) {
        return n_in / 32 * sizeof(Block);
    }
    static float part(device const char* row, uint p, float4 x0, float4 x1) {
        device const Block& b = reinterpret_cast<device const Block*>(row)[p / 4];
        device const packed_char4* q =
            reinterpret_cast<device const packed_char4*>(b.qs + (p % 4) * 8);
        return float(b.d) * (dot(float4(char4(q[0])), x0) + dot(float4(char4(q[1])), x1));
    }
};

struct RowBf16 {
    static uint row_bytes(uint n_in) {
        return n_in * 2;
    }
    static float part(device const char* row, uint p, float4 x0, float4 x1) {
        device const ushort4* w = reinterpret_cast<device const ushort4*>(row) + p * 2;
        return dot(as_type<float4>(uint4(w[0]) << 16), x0) +
               dot(as_type<float4>(uint4(w[1]) << 16), x1);
    }
};

// Step 2. low = down x hc_norm / n_streams. The first n_low numbers are lo, the rest hc_inject, and
// lo also goes through silu. One threadgroup of one SIMD group per row.
// note(johnkimec): a row is long (8192 weights) and there are only 260, so the last rows decide the
// time. in groups of 4 rows, one of the 32 cores got 3 groups and the others 2. rows of their own
// and 4 parts per turn instead of 8 took the 80 blends' hc_down from 1.39 to 1.16 ms per token
// (Dec 22).
template <typename Row>
kernel void hc_down(device const char* w      [[buffer(0)]],
                    device const float4* x    [[buffer(1)]],
                    device float* low         [[buffer(2)]],
                    device float* lo_silu     [[buffer(3)]],
                    constant HcMixArgs& a     [[buffer(4)]],
                    uint row  [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint n_in = a.n_embd * a.n_streams;
    device const char* wr = w + ulong(row) * Row::row_bytes(n_in);
    float acc = 0.0f;
    // 4 parts of 8 numbers per turn, 8 turns for 8192 numbers.
    for (uint p0 = lane; p0 < n_in / 8; p0 += 4 * 32) {
        UNROLL for (uint k = 0; k < 4; ++k) {
            const uint p = p0 + k * 32;
            acc += Row::part(wr, p, x[p * 2], x[p * 2 + 1]);
        }
    }
    const float v = simd_sum(acc) * (1.0f / float(a.n_streams));
    if (lane == 0) {
        low[row] = v;
        if (row < a.n_low) {
            lo_silu[row] = v / (1.0f + exp(-v));
        }
    }
}

// Step 3. gate = up x silu(lo), one row per number of each stream, then hc_mixed, the mean over the
// streams of hc_norm times sigmoid(gate). One SIMD group per output number i computes its 4 rows,
// i of every stream, from one read of lo.
// note(johnkimec): sums the streams, then scales once, as ggml's fused dsv4_hc_pre does on the CPU.
template <typename Row>
kernel void hc_up_mix(device const char* w       [[buffer(0)]],
                      device const float4* lo    [[buffer(1)]],
                      device const float* normed [[buffer(2)]],
                      device float* gate         [[buffer(3)]],
                      device float* mixed        [[buffer(4)]],
                      constant HcMixArgs& a      [[buffer(5)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint sg    [[simdgroup_index_in_threadgroup]],
                      uint n_sg  [[simdgroups_per_threadgroup]],
                      uint lane  [[thread_index_in_simdgroup]]) {
    constexpr uint kStreams = 4;
    const uint i = group * n_sg + sg;
    if (i >= a.n_embd) {
        return;
    }
    const uint row_bytes = Row::row_bytes(a.n_low);
    float acc[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint p = lane; p < a.n_low / 8; p += 32) {
        const float4 x0 = lo[p * 2];
        const float4 x1 = lo[p * 2 + 1];
        UNROLL for (uint s = 0; s < kStreams; ++s) {
            acc[s] += Row::part(w + ulong(s * a.n_embd + i) * row_bytes, p, x0, x1);
        }
    }
    const float4 g = simd_sum(float4(acc[0], acc[1], acc[2], acc[3]));
    if (lane == 0) {
        float sum = 0.0f;
        UNROLL for (uint s = 0; s < kStreams; ++s) {
            const uint j = s * a.n_embd + i;
            gate[j] = g[s];
            sum += normed[j] * (1.0f / (1.0f + exp(-g[s])));
        }
        mixed[i] = sum * (1.0f / float(kStreams));
    }
}

typedef decltype(hc_down<RowQ8_0>) hc_down_t;
template [[host_name("hc_down_q8_0")]] kernel hc_down_t hc_down<RowQ8_0>;
template [[host_name("hc_down_bf16")]] kernel hc_down_t hc_down<RowBf16>;
typedef decltype(hc_up_mix<RowQ8_0>) hc_up_mix_t;
template [[host_name("hc_up_mix_q8_0")]] kernel hc_up_mix_t hc_up_mix<RowQ8_0>;
template [[host_name("hc_up_mix_bf16")]] kernel hc_up_mix_t hc_up_mix<RowBf16>;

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

// note(johnkimec): keeps the compiler from merging this product with the ones after it, which would
// round differently from hc_norm.
#pragma METAL fp math_mode(safe)
static inline float times(float x, float s) {
    return x * s;
}
#pragma METAL fp math_mode(fast)

// hc_post, then hc_norm on its result for the blend that comes next, with the arithmetic of both.
// One threadgroup per stream, as hc_norm.
// note(johnkimec): one step instead of two, since each step waits for the one before. the 80 blends
// of a token took 2.66 ms instead of 2.83 on the real weights (Dec 22).
kernel void hc_post_norm(device const float* residual [[buffer(0)]],
                         device const float* block    [[buffer(1)]],
                         device const float* inject   [[buffer(2)]],
                         device const float* gamma    [[buffer(3)]],
                         device float* out            [[buffer(4)]],
                         device float* norm           [[buffer(5)]],
                         device float* y              [[buffer(6)]],
                         constant HcMixArgs& a        [[buffer(7)]],
                         uint stream    [[threadgroup_position_in_grid]],
                         uint tid       [[thread_index_in_threadgroup]],
                         uint n_threads [[threads_per_threadgroup]],
                         uint sg        [[simdgroup_index_in_threadgroup]],
                         uint n_sg      [[simdgroups_per_threadgroup]],
                         uint lane      [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32]; // one per SIMD group
    constexpr uint kPer = 8;       // numbers per thread, n_embd / n_threads
    const uint first = stream * a.n_embd + tid;

    float v[kPer];
    float b[kPer];
    float g[kPer];
    UNROLL for (uint k = 0; k < kPer; ++k) {
        v[k] = residual[first + k * n_threads];
        b[k] = block[tid + k * n_threads];
        g[k] = gamma[first + k * n_threads];
    }
    const float w = (1.0f / (1.0f + exp(-inject[stream]))) * 2.0f;
    float sum = 0.0f;
    UNROLL for (uint k = 0; k < kPer; ++k) {
        v[k] = b[k] * w + v[k];
        out[first + k * n_threads] = v[k];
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

    const float scale = 1.0f / sqrt(total / float(a.n_embd) + a.eps);
    UNROLL for (uint k = 0; k < kPer; ++k) {
        const float n = times(v[k], scale);
        norm[first + k * n_threads] = n;
        y[first + k * n_threads] = n * g[k];
    }
}

// The blends for a batch of tokens. The matrix products between these steps are matmul's, and every
// buffer holds one token after the other. The arithmetic is that of the kernels above.

// What hc_down does after its sums: low times 1 / n_streams, in place, and silu of its first n_low
// numbers. One thread per number of low.
kernel void hc_low_batch(device float* low       [[buffer(0)]],
                         device float* lo_silu   [[buffer(1)]],
                         constant HcMixArgs& a   [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    const uint t = i / a.n_down;
    const uint row = i % a.n_down;
    const float v = low[i] * (1.0f / float(a.n_streams));
    low[i] = v;
    if (row < a.n_low) {
        lo_silu[t * a.n_low + row] = v / (1.0f + exp(-v));
    }
}

// What hc_up_mix does after its sums: the mean over the streams of hc_norm times sigmoid(gate). One
// thread per number of the result.
kernel void hc_mix_batch(device const float* gate   [[buffer(0)]],
                         device const float* normed [[buffer(1)]],
                         device float* mixed        [[buffer(2)]],
                         constant HcMixArgs& a      [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    const uint first = i / a.n_embd * a.n_embd * a.n_streams + i % a.n_embd;
    float sum = 0.0f;
    for (uint s = 0; s < a.n_streams; ++s) {
        const uint j = first + s * a.n_embd;
        sum += normed[j] * (1.0f / (1.0f + exp(-gate[j])));
    }
    mixed[i] = sum * (1.0f / float(a.n_streams));
}

// hc_post, with each token's inject weights after the n_low numbers of its row of low.
kernel void hc_post_batch(device const float* residual [[buffer(0)]],
                          device const float* block    [[buffer(1)]],
                          device const float* low      [[buffer(2)]],
                          device float* out            [[buffer(3)]],
                          constant HcMixArgs& a        [[buffer(4)]],
                          uint j [[thread_position_in_grid]]) {
    const uint s = j / a.n_embd;
    const uint t = s / a.n_streams;
    const float inject = low[t * a.n_down + a.n_low + s % a.n_streams];
    const float w = (1.0f / (1.0f + exp(-inject))) * 2.0f;
    out[j] = block[t * a.n_embd + j % a.n_embd] * w + residual[j];
}
