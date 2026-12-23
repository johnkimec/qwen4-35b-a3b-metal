// Gated DeltaNet, one token at a time (decode).
#include <metal_stdlib>
using namespace metal;

// Same layout as GateArgs in src/kernel_args.h.
struct GateArgs {
    uint n_heads; // value heads
};

// log(1 + x) for x >= 0.
// note(johnkimec): ggml_metal_log1p in ggml-metal/kernels/unary.metal. for small x, 1 + x drops the
// low digits of x, so up to 1 this sums the series 2 (y + y^3 / 3 + y^5 / 5 + ...), y = x / (2 + x).
inline float log1p_f32(float x) {
    if (x > 1.0f) {
        return precise::log(1.0f + x);
    }
    const float y = x / (2.0f + x);
    const float y2 = y * y;
    float p = 1.0f / 13.0f;
    p = p * y2 + 1.0f / 11.0f;
    p = p * y2 + 1.0f / 9.0f;
    p = p * y2 + 1.0f / 7.0f;
    p = p * y2 + 1.0f / 5.0f;
    p = p * y2 + 1.0f / 3.0f;
    p = p * y2 + 1.0f;
    return 2.0f * y * p;
}

// The two numbers per value head h that steer its state update.
//   beta[h] = sigmoid(ba[h]), how strongly this token writes into the state
//   gate[h] = ssm_a[h] x softplus(ba[n_heads + h] + dt[h]), the log of how much the state decays
// ba is the ssm_beta_alpha matvec, beta for each head, then alpha for each head. One thread per
// head.
// note(johnkimec): ssm_a is stored as -exp(A_log) (all 32 values negative in the tiny GGUF), so
// gate is at most 0 and exp(gate) is a decay between 0 and 1.
// note(johnkimec): softplus returns x above 20, as ggml's Metal and CPU ops do.
kernel void gdn_gates(device const float* ba       [[buffer(0)]],
                      device const float* dt       [[buffer(1)]],
                      device const float* ssm_a    [[buffer(2)]],
                      device float* beta           [[buffer(3)]],
                      device float* a_softplus     [[buffer(4)]],
                      device float* gate           [[buffer(5)]],
                      constant GateArgs& a         [[buffer(6)]],
                      uint h [[thread_position_in_grid]]) {
    if (h >= a.n_heads) {
        return;
    }
    beta[h] = 1.0f / (1.0f + exp(-ba[h]));
    const float v = ba[a.n_heads + h] + dt[h];
    const float sp = v > 20.0f ? v : log1p_f32(precise::exp(v));
    a_softplus[h] = sp;
    gate[h] = sp * ssm_a[h];
}

// note(johnkimec): keeps the compiler from merging this product with the ones around it, which
// would round differently from llama.cpp's separate steps.
#pragma METAL fp math_mode(safe)
static inline float times(float x, float s) {
    return x * s;
}
#pragma METAL fp math_mode(fast)

// 1 / sqrt(mean(v^2) + eps) over a head of dim numbers, one thread per number. The same sums in the
// same order as rms_norm in rms_norm.metal. partial holds one number per SIMD group.
static inline float head_scale(float v, uint dim, float eps, threadgroup float* partial, uint sg,
                               uint n_sg, uint lane) {
    const float sum = simd_sum(v * v);
    if (lane == 0) {
        partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < n_sg; ++s) {
        total += partial[s];
    }
    return 1.0f / sqrt(total / float(dim) + eps);
}

// Same layout as ConvArgs in src/kernel_args.h.
struct ConvArgs {
    uint n_qk;     // q and k channels, the first ones, which are scaled to unit length
    uint head_dim; // channels per head
    float eps;     // of the RMS norm
    float s;       // 1 / sqrt(head_dim), makes the RMS norm a unit length
};

// The short causal convolution over the last 4 inputs of each channel c, then silu.
//   raw[c] = state[c][0] w[c][0] + state[c][1] w[c][1] + state[c][2] w[c][2] + x[c] w[c][3]
//   out[c] = silu(raw[c])
// state holds the 3 inputs before this token per channel, oldest first, and is moved on by one
// in place (the oldest drops out, x[c] goes in last). w is ssm_conv1d, 4 taps per channel. Then
// every q and k head of out scaled to unit length, unit = out / sqrt(sum(out^2) + eps x head_dim).
// One threadgroup per head and one thread per channel, so each thread owns its state row.
// note(johnkimec): the taps are summed in order from the oldest, as ggml's CPU ssm_conv does.
// note(johnkimec): conv, norm and scale in one step instead of three, since each step waits for the
// one before. with gdn_norm_gate the 30 recurrences of a token took 0.73 ms, not 0.92 (Dec 22).
kernel void gdn_conv_norm(device const float* x     [[buffer(0)]],
                          device const float* w     [[buffer(1)]],
                          device float* state       [[buffer(2)]],
                          device float* raw         [[buffer(3)]],
                          device float* out         [[buffer(4)]],
                          device float* unit        [[buffer(5)]],
                          constant ConvArgs& a      [[buffer(6)]],
                          uint head [[threadgroup_position_in_grid]],
                          uint tid  [[thread_index_in_threadgroup]],
                          uint sg   [[simdgroup_index_in_threadgroup]],
                          uint n_sg [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32];
    const uint c = head * a.head_dim + tid;
    device float* s = state + ulong(c) * 3;
    device const float* wc = w + ulong(c) * 4;
    const float s0 = s[0];
    const float s1 = s[1];
    const float s2 = s[2];
    const float xc = x[c];
    float sum = 0.0f;
    sum += s0 * wc[0];
    sum += s1 * wc[1];
    sum += s2 * wc[2];
    sum += xc * wc[3];
    const float v = sum / (1.0f + exp(-sum));
    raw[c] = sum;
    out[c] = v;
    s[0] = s1;
    s[1] = s2;
    s[2] = xc;
    if (c >= a.n_qk) {
        return;
    }
    const float scale = head_scale(v, a.head_dim, a.eps, partial, sg, n_sg, lane);
    unit[c] = times(times(v, scale), a.s);
}

// Same layout as RecurrentArgs in src/kernel_args.h.
struct RecurrentArgs {
    uint n_heads;   // value heads
    uint n_k_heads; // q and k heads
    float scale;    // 1 / sqrt(head size)
};

// The gated delta rule for one token. Each value head h keeps a 128 x 128 state M, stored as
// M[j][i] with j over v and i over k (ggml's layout), and reads q and k head h % n_k_heads.
//   M      = M x exp(gate[h])
//   d[j]   = (v[j] - M[j] . k) x beta[h]
//   M[j]  += k x d[j]
//   out[j] = (M[j] . q) x scale
// Each row j only needs its own d[j], so one SIMD group runs one row, 4 numbers per lane, and
// writes the row back in place.
// note(johnkimec): 128 numbers per head is 32 lanes x one float4, so the kernel works for head
// size 128 only (qwen4exp.ssm.state_size).
// note(johnkimec): q and k heads are tiled (h % 16, not h / 2), as in ggml's CPU
// gated_delta_net, after the converter's V head reorder.
kernel void gdn_recurrent(device const float* q     [[buffer(0)]],
                          device const float* k     [[buffer(1)]],
                          device const float* v     [[buffer(2)]],
                          device const float* gate  [[buffer(3)]],
                          device const float* beta  [[buffer(4)]],
                          device float* state       [[buffer(5)]],
                          device float* out         [[buffer(6)]],
                          constant RecurrentArgs& a [[buffer(7)]],
                          uint tg   [[threadgroup_position_in_grid]],
                          uint sg   [[simdgroup_index_in_threadgroup]],
                          uint n_sg [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kDim = 128;
    const uint row = tg * n_sg + sg;
    if (row >= a.n_heads * kDim) {
        return;
    }
    const uint h = row / kDim;
    const uint j = row % kDim;
    const uint kh = h % a.n_k_heads;

    device float4* m_row = reinterpret_cast<device float4*>(state + ulong(row) * kDim) + lane;
    const float4 kv = reinterpret_cast<device const float4*>(k + kh * kDim)[lane];
    const float4 qv = reinterpret_cast<device const float4*>(q + kh * kDim)[lane];

    float4 m = *m_row * exp(gate[h]);
    const float mk = simd_sum(dot(m, kv));
    const float d = (v[row] - mk) * beta[h];
    m += kv * d;
    *m_row = m;
    const float o = simd_sum(dot(m, qv));
    if (lane == 0) {
        out[row] = o * a.scale;
    }
}

// Same layout as OutGateArgs in src/kernel_args.h.
struct OutGateArgs {
    uint head_dim; // numbers per head, the length of w
    float eps;     // of the RMS norm
};

// Each head of the attention output x RMS-normed on its own (norm), then its weight and the output
// gate, y[i] = norm[i] x w[i % head_dim] x sigmoid(z[i]). w is ssm_norm, shared by every head. One
// threadgroup per head, one thread per number.
// note(johnkimec): sigmoid, not silu. the one numerical change from Qwen3.5's DeltaNet
// (build_norm_gated in llama.cpp's qwen4exp.cpp).
kernel void gdn_norm_gate(device const float* x   [[buffer(0)]],
                          device const float* w   [[buffer(1)]],
                          device const float* z   [[buffer(2)]],
                          device float* norm      [[buffer(3)]],
                          device float* y         [[buffer(4)]],
                          constant OutGateArgs& a [[buffer(5)]],
                          uint head [[threadgroup_position_in_grid]],
                          uint tid  [[thread_index_in_threadgroup]],
                          uint sg   [[simdgroup_index_in_threadgroup]],
                          uint n_sg [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32];
    const uint i = head * a.head_dim + tid;
    const float v = x[i];
    const float wv = w[tid];
    const float zv = z[i];
    const float n = times(v, head_scale(v, a.head_dim, a.eps, partial, sg, n_sg, lane));
    norm[i] = n;
    y[i] = (n * wv) * (1.0f / (1.0f + exp(-zv)));
}

// The same steps for a batch of tokens. Every buffer but the states holds one token after the
// other, and the arithmetic is that of the kernels above.
// note(johnkimec): the last turn may read and write past the batch's last token, up to a multiple
// of 8. the buffers have room for that, and nothing reads those places. the states must not see
// them.
constant uint kAhead = 8; // tokens read before the first is used
#define UNROLL _Pragma("clang loop unroll(full)")

// gdn_gates. One thread per token and head.
kernel void gdn_gates_batch(device const float* ba    [[buffer(0)]],
                            device const float* dt    [[buffer(1)]],
                            device const float* ssm_a [[buffer(2)]],
                            device float* beta        [[buffer(3)]],
                            device float* gate        [[buffer(4)]],
                            constant GateArgs& a      [[buffer(5)]],
                            uint i [[thread_position_in_grid]]) {
    const uint h = i % a.n_heads;
    const uint first = i / a.n_heads * 2 * a.n_heads;
    beta[i] = 1.0f / (1.0f + exp(-ba[first + h]));
    const float v = ba[first + a.n_heads + h] + dt[h];
    const float sp = v > 20.0f ? v : log1p_f32(precise::exp(v));
    gate[i] = sp * ssm_a[h];
}

// Same layout as ConvBatchArgs in src/kernel_args.h.
struct ConvBatchArgs {
    uint n_tokens;
    uint n_channels; // q, k and v channels
    uint n_qk;       // of them q and k
    uint x_stride;   // numbers per token in x
};

// The conv of gdn_conv_norm, q and k written to qk and v to a buffer of its own. One thread per
// channel takes the tokens in order.
kernel void gdn_conv_batch(device const float* x      [[buffer(0)]],
                           device const float* w      [[buffer(1)]],
                           device float* state        [[buffer(2)]],
                           device float* qk           [[buffer(3)]],
                           device float* v            [[buffer(4)]],
                           constant ConvBatchArgs& a  [[buffer(5)]],
                           uint c [[thread_position_in_grid]]) {
    device float* s = state + ulong(c) * 3;
    const float4 wc = reinterpret_cast<device const packed_float4*>(w)[c];
    const bool is_v = c >= a.n_qk;
    device float* out = is_v ? v + (c - a.n_qk) : qk + c;
    const uint stride = is_v ? a.n_channels - a.n_qk : a.n_qk;
    float in[3 + kAhead]; // the 3 inputs before these tokens, then their own
    UNROLL for (uint k = 0; k < 3; ++k) {
        in[k] = s[k];
    }
    for (uint t0 = 0; t0 < a.n_tokens; t0 += kAhead) {
        UNROLL for (uint i = 0; i < kAhead; ++i) {
            in[3 + i] = x[(t0 + i) * a.x_stride + c];
        }
        UNROLL for (uint i = 0; i < kAhead; ++i) {
            float sum = in[i] * wc[0];
            sum += in[i + 1] * wc[1];
            sum += in[i + 2] * wc[2];
            sum += in[i + 3] * wc[3];
            out[(t0 + i) * stride] = sum / (1.0f + exp(-sum));
        }
        const uint n = min(kAhead, a.n_tokens - t0);
        UNROLL for (uint k = 0; k < 3; ++k) {
            in[k] = in[n + k];
        }
    }
    UNROLL for (uint k = 0; k < 3; ++k) {
        s[k] = in[k];
    }
}

// Same layout as RecurrentBatchArgs in src/kernel_args.h.
struct RecurrentBatchArgs {
    uint n_tokens;
    uint n_heads;   // value heads
    uint n_k_heads; // q and k heads
    float scale;    // 1 / sqrt(head size)
};

// gdn_recurrent. qk holds a token's q heads, then its k heads. A SIMD group reads 8 rows of one
// head's state once, takes the tokens in order and writes the rows back once.
// note(johnkimec): every token needs its two sums over the lanes before the next can start. with 1
// row per SIMD group that waiting was most of the time, 48 ms per batch of 512 tokens instead of
// 25. the rows of a head also share q, k and the gates, which are read once for 8 rows now.
kernel void gdn_recurrent_batch(device const float4* qk   [[buffer(0)]],
                                device const float* v     [[buffer(1)]],
                                device const float* gate  [[buffer(2)]],
                                device const float* beta  [[buffer(3)]],
                                device float4* state      [[buffer(4)]],
                                device float* out         [[buffer(5)]],
                                constant RecurrentBatchArgs& a [[buffer(6)]],
                                uint tg   [[threadgroup_position_in_grid]],
                                uint sg   [[simdgroup_index_in_threadgroup]],
                                uint n_sg [[simdgroups_per_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kDim = 128;
    constexpr uint kRows = 8; // as kGdnRows in src/kernel_args.h
    constexpr uint kTokens = 2; // read before the first is used, more need too many registers
    const uint row = (tg * n_sg + sg) * kRows;
    const uint h = row / kDim;
    const uint q4 = a.n_k_heads * (kDim / 4); // float4s of all q heads, k follows
    device const float4* qh = qk + (h % a.n_k_heads) * (kDim / 4) + lane;
    float4 m[kRows];
    UNROLL for (uint r = 0; r < kRows; ++r) {
        m[r] = state[ulong(row + r) * (kDim / 4) + lane];
    }
    for (uint t0 = 0; t0 < a.n_tokens; t0 += kTokens) {
        float4 q[kTokens];
        float4 k[kTokens];
        float vt[kTokens][kRows];
        float decay[kTokens];
        float write[kTokens];
        UNROLL for (uint i = 0; i < kTokens; ++i) {
            const uint t = t0 + i;
            q[i] = qh[t * 2 * q4];
            k[i] = qh[t * 2 * q4 + q4];
            UNROLL for (uint r = 0; r < kRows; ++r) {
                vt[i][r] = v[t * a.n_heads * kDim + row + r];
            }
            decay[i] = gate[t * a.n_heads + h];
            write[i] = beta[t * a.n_heads + h];
        }
        UNROLL for (uint i = 0; i < kTokens; ++i) {
            if (t0 + i >= a.n_tokens) {
                break;
            }
            const float keep = exp(decay[i]);
            float d[kRows];
            float o[kRows];
            UNROLL for (uint r = 0; r < kRows; ++r) {
                m[r] *= keep;
                d[r] = dot(m[r], k[i]);
            }
            UNROLL for (uint r = 0; r < kRows; ++r) {
                d[r] = (vt[i][r] - simd_sum(d[r])) * write[i];
            }
            UNROLL for (uint r = 0; r < kRows; ++r) {
                m[r] += k[i] * d[r];
                o[r] = dot(m[r], q[i]);
            }
            UNROLL for (uint r = 0; r < kRows; ++r) {
                o[r] = simd_sum(o[r]) * a.scale;
            }
            if (lane < kRows) {
                out[(t0 + i) * a.n_heads * kDim + row + lane] = o[lane];
            }
        }
    }
    UNROLL for (uint r = 0; r < kRows; ++r) {
        state[ulong(row + r) * (kDim / 4) + lane] = m[r];
    }
}

// Same layout as OutGateBatchArgs in src/kernel_args.h.
struct OutGateBatchArgs {
    uint n;        // numbers per token, all heads
    uint head_dim; // numbers per head, the length of w
    uint z_stride; // numbers per token in z
};

// The weight and gate of gdn_norm_gate. One thread per number.
kernel void gdn_out_gate_batch(device const float* x        [[buffer(0)]],
                               device const float* w        [[buffer(1)]],
                               device const float* z        [[buffer(2)]],
                               device float* y              [[buffer(3)]],
                               constant OutGateBatchArgs& a [[buffer(4)]],
                               uint i [[thread_position_in_grid]]) {
    const float zi = z[i / a.n * a.z_stride + i % a.n];
    y[i] = (x[i] * w[i % a.head_dim]) * (1.0f / (1.0f + exp(-zi)));
}
