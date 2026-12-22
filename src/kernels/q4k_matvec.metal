// Q4_K matrix x vector, y = W x, with W in GGUF Q4_K blocks, x as T (float or half) and y as
// float.
#include <metal_stdlib>
using namespace metal;

// Same layout as ggml's block_q4_K, 256 weights in 144 bytes.
struct block_q4_K {
    half d;           // multiplies the 8 sub-block scales
    half dmin;        // multiplies the 8 sub-block mins
    uchar scales[12]; // 8 x (6-bit scale, 6-bit min), packed
    uchar qs[128];    // 256 x 4-bit values
};

// Same layout as MatvecArgs in tools/q4k_matvec.cpp.
struct MatvecArgs {
    uint n_in;   // weights per row, a multiple of 256
    uint n_rows; // rows of W, the length of y
};

// Sub-block j's 6-bit scale (x) and min (y).
// note(johnkimec): ggml's get_scale_min_k4. sub-blocks 0-3 keep theirs in the low 6 bits of bytes
// 0-3 and 4-7. sub-blocks 4-7 take the low 4 bits from bytes 8-11 and the top 2 bits from the
// spare high bits of bytes 0-7.
static inline uint2 scale_min(device const uchar* s, uint j) {
    if (j < 4) {
        return uint2(s[j] & 63u, s[j + 4] & 63u);
    }
    return uint2((s[j + 4] & 0xFu) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4));
}

// One part (64 weights, a quarter of block b) dotted with its 64 values of x, given as lo (x for
// weights 0-31), hi (32-63) and their sums x_lo and x_hi.
// note(johnkimec): byte l holds weight l in its low nibble and weight l + 32 in its high nibble.
// word k of the 8 covers bytes 4k to 4k + 3, so its low nibbles pair with lo[k] and its high
// nibbles with hi[k]. sum q * x and x separately, so each sub-block's scale and min apply once,
// since sum((d sc q - dmin m) x) = d sc sum(q x) - dmin m sum(x).
static inline float q4k_part(device const block_q4_K& b, uint part, thread const float4* lo,
                             thread const float4* hi, float x_lo, float x_hi) {
    const uint2 sm_lo = scale_min(b.scales, 2 * part);     // weights 0-31 of the part
    const uint2 sm_hi = scale_min(b.scales, 2 * part + 1); // weights 32-63
    device const uint4* q = (device const uint4*)(b.qs + 32 * part);
    float qx_lo = 0.0f;
    float qx_hi = 0.0f;
    for (uint k = 0; k < 2; ++k) {
        const uint4 v = q[k];
        for (uint u = 0; u < 4; ++u) {
            const uint word = v[u];
            const float4 q_lo = float4(uint4(word & 0xFu, (word >> 8) & 0xFu, (word >> 16) & 0xFu,
                                             (word >> 24) & 0xFu));
            const float4 q_hi = float4(uint4((word >> 4) & 0xFu, (word >> 12) & 0xFu,
                                             (word >> 20) & 0xFu, word >> 28));
            qx_lo += dot(q_lo, lo[k * 4 + u]);
            qx_hi += dot(q_hi, hi[k * 4 + u]);
        }
    }
    const float d = float(b.d);
    const float dmin = float(b.dmin);
    return d * (float(sm_lo.x) * qx_lo + float(sm_hi.x) * qx_hi) -
           dmin * (float(sm_lo.y) * x_lo + float(sm_hi.y) * x_hi);
}

// One SIMD group per R consecutive rows. A row of n_in weights is n_in / 256 blocks, each read as
// 4 parts of 64 weights (32 bytes of qs), and the 32 lanes take the parts in turn.
// note(johnkimec): a lane loads its part of x once and uses it for all R rows, so x is fetched
// once per R rows instead of once per row. with R = 1 the kernel is bound by fetching x (8 KB per
// row in fp32 against 1.15 KB of weights), measured Dec 17.
// note(johnkimec): for a 2048-wide row the 8 blocks are 32 parts, one per lane, so a SIMD group
// reads each row's 1152 bytes as one contiguous stretch.
// note(johnkimec): x is a char pointer cast to T inside, so every instantiation has the same
// signature and they can share one typedef below.
template <typename T, uint R>
kernel void q4k_matvec(device const block_q4_K* w [[buffer(0)]],
                       device const char* x_bytes  [[buffer(1)]],
                       device float* y             [[buffer(2)]],
                       constant MatvecArgs& a      [[buffer(3)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint sg    [[simdgroup_index_in_threadgroup]],
                       uint n_sg  [[simdgroups_per_threadgroup]],
                       uint lane  [[thread_index_in_simdgroup]]) {
    const uint row0 = (group * n_sg + sg) * R;
    if (row0 >= a.n_rows) {
        return;
    }
    device const vec<T, 4>* x4 = (device const vec<T, 4>*)x_bytes;
    const uint nb = a.n_in / 256;

    float acc[R];
    for (uint r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }
    for (uint p = lane; p < nb * 4; p += 32) {
        const uint part = p % 4;

        // This part's 64 values of x, loaded once. Weights 0-31 pair with lo, 32-63 with hi.
        float4 lo[8];
        float4 hi[8];
        float x_lo = 0.0f;
        float x_hi = 0.0f;
        device const vec<T, 4>* xs = x4 + ((p / 4) * 256 + part * 64) / 4;
        for (uint k = 0; k < 8; ++k) {
            lo[k] = float4(xs[k]);
            hi[k] = float4(xs[k + 8]);
            x_lo += lo[k].x + lo[k].y + lo[k].z + lo[k].w;
            x_hi += hi[k].x + hi[k].y + hi[k].z + hi[k].w;
        }

        for (uint r = 0; r < R; ++r) {
            const uint row = row0 + r;
            if (row >= a.n_rows) {
                break;
            }
            acc[r] += q4k_part(w[ulong(row) * nb + p / 4], part, lo, hi, x_lo, x_hi);
        }
    }
    for (uint r = 0; r < R; ++r) {
        const float total = simd_sum(acc[r]);
        if (lane == 0 && row0 + r < a.n_rows) {
            y[row0 + r] = total;
        }
    }
}

// Same layout as ExpertArgs in tools/bringup.cpp.
struct ExpertArgs {
    uint n_in;         // weights per row, a multiple of 256
    uint n_rows;       // rows of one expert
    uint x_stride;     // floats between one slot's x and the next, 0 when all slots share x
    uint expert_bytes; // bytes of one expert's matrix in the 3D tensor
};

// Routed experts, y[s] = W[ids[s]] x[s] for slot s, one slot per threadgroup row of the grid. w is
// the whole 3D expert tensor [n_in, n_rows, experts], and the kernel finds expert ids[s] in it, so
// the host never reads the router's choice. x is fp32, y is n_rows floats per slot.
//
// A SIMD group takes `side` sets of R rows. A 2048-wide row has 32 parts, one per lane, so side is
// 1. A 512-wide row (ffn_down_exps) has only 8, so 4 sets sit side by side, lanes 0-7 on the first
// and so on. With one set, 24 of the 32 lanes would have nothing to do.
// note(johnkimec): llama.cpp's Metal backend runs kernel_mul_mv_id_q4_K_f32 here, which also keeps
// x in fp32 (mul_mv.metal, kernel_mul_mv_q4_K_f32_impl).
template <uint R>
kernel void q4k_matvec_id(device const char* w     [[buffer(0)]],
                          device const float4* x   [[buffer(1)]],
                          device float* y          [[buffer(2)]],
                          device const uint* ids   [[buffer(3)]],
                          constant ExpertArgs& a   [[buffer(4)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint sg     [[simdgroup_index_in_threadgroup]],
                          uint n_sg   [[simdgroups_per_threadgroup]],
                          uint lane   [[thread_index_in_simdgroup]]) {
    const uint slot = group.y;
    const uint nb = a.n_in / 256;
    const uint lanes = min(nb * 4, 32u); // lanes per set of rows
    const uint side = 32 / lanes;
    const uint first = (group.x * n_sg + sg) * side * R;
    if (first >= a.n_rows) {
        return;
    }
    const uint row0 = first + (lane / lanes) * R; // this lane's rows
    device const block_q4_K* we =
        (device const block_q4_K*)(w + ulong(ids[slot]) * a.expert_bytes);
    device const float4* xs4 = x + (slot * a.x_stride) / 4;

    float acc[R];
    for (uint r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }
    for (uint p = lane % lanes; p < nb * 4; p += 32) {
        const uint part = p % 4;
        float4 lo[8];
        float4 hi[8];
        float x_lo = 0.0f;
        float x_hi = 0.0f;
        device const float4* xs = xs4 + ((p / 4) * 256 + part * 64) / 4;
        for (uint k = 0; k < 8; ++k) {
            lo[k] = xs[k];
            hi[k] = xs[k + 8];
            x_lo += lo[k].x + lo[k].y + lo[k].z + lo[k].w;
            x_hi += hi[k].x + hi[k].y + hi[k].z + hi[k].w;
        }
        for (uint r = 0; r < R; ++r) {
            const uint row = row0 + r;
            if (row >= a.n_rows) {
                break;
            }
            acc[r] += q4k_part(we[ulong(row) * nb + p / 4], part, lo, hi, x_lo, x_hi);
        }
    }
    for (uint t = 0; t < side; ++t) {
        for (uint r = 0; r < R; ++r) {
            const float total = simd_sum(lane / lanes == t ? acc[r] : 0.0f);
            const uint row = first + t * R + r;
            if (lane == 0 && row < a.n_rows) {
                y[slot * a.n_rows + row] = total;
            }
        }
    }
}

typedef decltype(q4k_matvec<float, 1>) q4k_matvec_t;
template [[host_name("q4k_matvec_r1_f32")]] kernel q4k_matvec_t q4k_matvec<float, 1>;
template [[host_name("q4k_matvec_r1_f16")]] kernel q4k_matvec_t q4k_matvec<half, 1>;
template [[host_name("q4k_matvec_r4_f32")]] kernel q4k_matvec_t q4k_matvec<float, 4>;
template [[host_name("q4k_matvec_r4_f16")]] kernel q4k_matvec_t q4k_matvec<half, 4>;
template [[host_name("q4k_matvec_r8_f32")]] kernel q4k_matvec_t q4k_matvec<float, 8>;
template [[host_name("q4k_matvec_r8_f16")]] kernel q4k_matvec_t q4k_matvec<half, 8>;

// note(johnkimec): R = 4, as kExpertRows in tools/bringup.cpp. measured on the real model with all
// 24 expert matvecs per layer, 21.7 ms of GPU time per token at R = 1, 20.7 at 4 and 20.8 at 8.
template [[host_name("q4k_matvec_id")]] kernel decltype(q4k_matvec_id<4>) q4k_matvec_id<4>;

// dst[i] = src[i] rounded to half (round to nearest even).
kernel void f32_to_f16(device const float* src [[buffer(0)]],
                       device half* dst        [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    dst[i] = half(src[i]);
}

// Same layout as ExpertBatchArgs in tools/bringup.cpp.
struct ExpertBatchArgs {
    uint n_in;         // weights per row, a multiple of 256
    uint n_rows;       // rows of one expert
    uint x_share;      // choices that share one x, 8 (all of a token's) or 1
    uint expert_bytes; // bytes of one expert's matrix in the 3D tensor
};

// note(johnkimec): for loops that send many reads out before the first is needed.
#define UNROLL _Pragma("clang loop unroll(full)")

constant uint kMaxRun = 32; // as kMaxRun in tools/bringup.cpp

// Weights 32j to 32j + 31 of block b, as fp32.
static inline void q4k_unpack(device const block_q4_K& b, uint j, thread float4* v) {
    const float2 sm = float2(scale_min(b.scales, j)) * float2(b.d, b.dmin);
    device const uint4* q = (device const uint4*)(b.qs + 32 * (j / 2));
    const uint4 q0 = q[0];
    const uint4 q1 = q[1];
    // The low halves of the 32 bytes are sub-block j of an even j, the high halves of an odd one.
    const uint shift = (j % 2) * 4;
    UNROLL for (uint k = 0; k < 8; ++k) {
        const uint word = (k < 4 ? q0[k % 4] : q1[k % 4]) >> shift;
        v[k] = float4(as_type<uchar4>(word & 0x0F0F0F0Fu)) * sm.x - sm.y;
    }
}

// The products of q4k_experts_batch for a run of up to 8 * kRun choices. wr is the lane's own row
// of the expert, part and xs are threadgroup memory. Leaves the result in part, choice by row.
// A lane fetches 8 * kFetch numbers of x per turn. Places past the end of the run repeat its first
// choice and are not written.
template <uint kRun, uint kFetch>
static inline void expert_products(device const block_q4_K* wr, device const float4* x,
                                   device const uint* order, uint n_run,
                                   constant ExpertBatchArgs& a, threadgroup float* part,
                                   threadgroup float4* xs, uint lane) {
    constexpr uint kN = 32;             // rows and columns per turn
    constexpr uint kLanes = 4 / kFetch; // lanes per choice
    const uint place = lane / kLanes;
    device const float4* xc = x + order[place < n_run ? place : 0] / a.x_share * (a.n_in / 4) +
                              lane % kLanes * 2 * kFetch;

    simdgroup_float8x8 acc[kRun][4]; // choice by row
    UNROLL for (uint t = 0; t < kRun; ++t) {
        UNROLL for (uint r = 0; r < 4; ++r) {
            acc[t][r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }
    for (uint c0 = 0; c0 < a.n_in; c0 += kN) {
        float4 v[8];
        float4 xv[2 * kFetch];
        q4k_unpack(wr[c0 / 256], c0 / 32 % 8, v);
        UNROLL for (uint i = 0; i < 2 * kFetch; ++i) {
            xv[i] = xc[c0 / 4 + i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint i = 0; i < kN; ++i) {
            part[i * kN + lane] = v[i / 4][i % 4];
        }
        UNROLL for (uint i = 0; i < 2 * kFetch; ++i) {
            xs[lane * 2 * kFetch + i] = xv[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint c = 0; c < 4; ++c) {
            simdgroup_float8x8 wm[4];
            UNROLL for (uint r = 0; r < 4; ++r) {
                simdgroup_load(wm[r], part + c * 8 * kN + r * 8, kN);
            }
            UNROLL for (uint t = 0; t < kRun; ++t) {
                simdgroup_float8x8 xm;
                simdgroup_load(xm, (threadgroup const float*)xs + t * 8 * kN + c * 8, kN);
                UNROLL for (uint r = 0; r < 4; ++r) {
                    simdgroup_multiply_accumulate(acc[t][r], xm, wm[r], acc[t][r]);
                }
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL for (uint t = 0; t < kRun; ++t) {
        UNROLL for (uint r = 0; r < 4; ++r) {
            simdgroup_store(acc[t][r], part + t * 8 * kN + r * 8, kN);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// q4k_matvec_id for a batch of tokens. y[c] = W[ids[c]] x[c / x_share] for choice c. expert_order
// (ffn.metal) sorts the choices by expert. Grid row p takes the run that starts at place p, up to
// 32 choices of one expert, and one SIMD group makes 32 rows for all of them, as matmul in
// matmul.metal does for 32 tokens.
// note(johnkimec): the products are 8x8, so a run costs as much as the next multiple of 8 choices.
// a longer run saves reading and unpacking the expert's weights again. working out all 32 places
// every time, as llama.cpp's kernel_mul_mm_id does, took 1.5 times as long.
kernel void q4k_experts_batch(device const char* w        [[buffer(0)]],
                              device const float4* x      [[buffer(1)]],
                              device float* y             [[buffer(2)]],
                              device const uint* ids      [[buffer(3)]],
                              device const uint* order    [[buffer(4)]],
                              device const uint* run      [[buffer(5)]],
                              constant ExpertBatchArgs& a [[buffer(6)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane   [[thread_index_in_simdgroup]]) {
    constexpr uint kN = 32;                  // rows and columns per turn
    threadgroup float part[kN * kN];         // unpacked weights, column by row
    threadgroup float4 xs[kMaxRun * kN / 4]; // choice by column
    const uint n_run = run[group.y];
    if (n_run == 0) {
        return;
    }
    order += group.y;
    const uint row0 = group.x * kN;
    device const block_q4_K* wr =
        (device const block_q4_K*)(w + ulong(ids[order[0]]) * a.expert_bytes) +
        ulong(row0 + lane) * (a.n_in / 256);
    if (n_run <= 8) {
        expert_products<1, 1>(wr, x, order, n_run, a, part, xs, lane);
    } else if (n_run <= 16) {
        expert_products<2, 2>(wr, x, order, n_run, a, part, xs, lane);
    } else if (n_run <= 24) {
        expert_products<3, 4>(wr, x, order, n_run, a, part, xs, lane);
    } else {
        expert_products<4, 4>(wr, x, order, n_run, a, part, xs, lane);
    }
    for (uint c = 0; c < n_run; ++c) {
        y[order[c] * a.n_rows + row0 + lane] = part[c * kN + lane];
    }
}
