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

// note(johnkimec): for loops that send many reads out before the first is needed.
#define UNROLL _Pragma("clang loop unroll(full)")

// Sub-block j's 6-bit scale (x) and min (y), from the block's 12 scale bytes as 3 words.
// note(johnkimec): ggml's get_scale_min_k4. sub-blocks 0-3 keep theirs in the low 6 bits of bytes
// 0-3 and 4-7. sub-blocks 4-7 take the low 4 bits from bytes 8-11 and the top 2 bits from the
// spare high bits of bytes 0-7.
static inline uint2 scale_min(uint3 s, uint j) {
    const uint shift = (j % 4) * 8;
    if (j < 4) {
        return uint2((s.x >> shift) & 63u, (s.y >> shift) & 63u);
    }
    const uint low = s.z >> shift;
    return uint2((low & 0xFu) | (((s.x >> shift) & 0xC0u) >> 2),
                 ((low >> 4) & 0xFu) | (((s.y >> shift) & 0xC0u) >> 2));
}

// The 4-bit values at bits 0-3 and 16-19 of v.
// note(johnkimec): 0x6400 is 1024 as half, whose last bit counts 1, so 0x6400 | n is 1024 + n
// exactly. with uchar to float conversions instead, the experts take 3.4 ms per token, not 3.0.
static inline half2 two_nibbles(uint v) {
    return as_type<half2>((v & 0x000F000Fu) | 0x64006400u) - 1024.0h;
}

// One part (64 weights, a quarter of block b) dotted with its 64 values of x, given as lo (x for
// weights 0-31), hi (32-63) and their sums x_lo and x_hi.
// note(johnkimec): byte l holds weight l in its low nibble and weight l + 32 in its high nibble.
// word k of the 8 covers bytes 4k to 4k + 3, so its low nibbles pair with lo[k] and its high
// nibbles with hi[k]. sum q * x and x separately, so each sub-block's scale and min apply once,
// since sum((d sc q - dmin m) x) = d sc sum(q x) - dmin m sum(x).
// note(johnkimec): the block's first 16 bytes (d, dmin, scales) come in one read. they used to be
// up to 8 reads for 64 weights. this and two_nibbles took the experts of one token from 4.2 to
// 3.0 ms on real weights and choices (Dec 22). the results are the same bytes.
static inline float q4k_part(device const block_q4_K& b, uint part, thread const float4* lo,
                             thread const float4* hi, float x_lo, float x_hi) {
    device const uint4* words = reinterpret_cast<device const uint4*>(&b);
    const uint4 head = words[0];
    const uint2 sm_lo = scale_min(head.yzw, 2 * part);     // weights 0-31 of the part
    const uint2 sm_hi = scale_min(head.yzw, 2 * part + 1); // weights 32-63
    device const uint4* q = words + 1 + 2 * part;
    float qx_lo = 0.0f;
    float qx_hi = 0.0f;
    UNROLL for (uint k = 0; k < 2; ++k) {
        const uint4 v = q[k];
        UNROLL for (uint u = 0; u < 4; ++u) {
            const half2 lo02 = two_nibbles(v[u]);
            const half2 lo13 = two_nibbles(v[u] >> 8);
            const half2 hi02 = two_nibbles(v[u] >> 4);
            const half2 hi13 = two_nibbles(v[u] >> 12);
            qx_lo += dot(float4(lo02.x, lo13.x, lo02.y, lo13.y), lo[k * 4 + u]);
            qx_hi += dot(float4(hi02.x, hi13.x, hi02.y, hi13.y), hi[k * 4 + u]);
        }
    }
    const half2 scale = as_type<half2>(head.x); // d and dmin
    const float d = float(scale.x);
    const float dmin = float(scale.y);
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

// Same layout as ExpertArgs in src/kernel_args.h.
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
    const uint p = lane % lanes;                  // its part of each row
    device const block_q4_K* we =
        reinterpret_cast<device const block_q4_K*>(w + ulong(ids[slot]) * a.expert_bytes) +
        row0 * nb + p / 4;
    device const float4* xs = x + (slot * a.x_stride) / 4 + p * 16;

    float4 lo[8];
    float4 hi[8];
    float x_lo = 0.0f;
    float x_hi = 0.0f;
    UNROLL for (uint k = 0; k < 8; ++k) {
        lo[k] = xs[k];
        hi[k] = xs[k + 8];
    }
    UNROLL for (uint k = 0; k < 8; ++k) {
        x_lo += lo[k].x + lo[k].y + lo[k].z + lo[k].w;
        x_hi += hi[k].x + hi[k].y + hi[k].z + hi[k].w;
    }
    float acc[R];
    UNROLL for (uint r = 0; r < R; ++r) {
        acc[r] = q4k_part(we[r * nb], p % 4, lo, hi, x_lo, x_hi);
    }

    // The sum over the lanes of a set, for its R rows. Lane r of the set writes row r.
    device float* yr = y + slot * a.n_rows + row0;
    UNROLL for (uint r = 0; r < R; ++r) {
        float total = acc[r];
        if (side == 1) {
            total = simd_sum(total);
        } else {
            // note(johnkimec): the same pairs in the same order as simd_sum over 8 lanes.
            total += simd_shuffle(total, ushort(lane ^ 1));
            total += simd_shuffle(total, ushort(lane ^ 2));
            total += simd_shuffle(total, ushort(lane ^ 4));
        }
        if (p == r) {
            yr[r] = total;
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

// note(johnkimec): R = 2, as kExpertRows in src/kernel_args.h. the experts of one token take 2.95
// ms at R = 2 and 3.30 at 4 (Dec 22). more rows per read of x do not help, since they are bound by
// the arithmetic. with all weights in the GPU's cache they are only 7 to 9% faster.
template [[host_name("q4k_matvec_id")]] kernel decltype(q4k_matvec_id<2>) q4k_matvec_id<2>;

// dst[i] = src[i] rounded to half (round to nearest even).
kernel void f32_to_f16(device const float* src [[buffer(0)]],
                       device half* dst        [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    dst[i] = half(src[i]);
}

// Same layout as ExpertBatchArgs in src/kernel_args.h.
struct ExpertBatchArgs {
    uint n_in;         // weights per row, a multiple of 256
    uint n_rows;       // rows of one expert
    uint x_share;      // choices that share one x, 8 (all of a token's) or 1
    uint expert_bytes; // bytes of one expert's matrix in the 3D tensor
};

constant uint kMaxTile = 32; // as kMaxTile in src/kernel_args.h

// Weights 32j + 16h to 32j + 16h + 15 of block b, as fp32.
static inline void q4k_unpack(device const block_q4_K& b, uint j, uint h, thread float4* v) {
    const uint4 head = *reinterpret_cast<device const uint4*>(&b); // d, dmin and scales
    const float2 sm = float2(scale_min(head.yzw, j)) * float2(as_type<half2>(head.x));
    const uint4 q = ((device const uint4*)(b.qs + 32 * (j / 2)))[h];
    // The low halves of the 32 bytes are sub-block j of an even j, the high halves of an odd one.
    const uint shift = (j % 2) * 4;
    UNROLL for (uint k = 0; k < 4; ++k) {
        v[k] = float4(as_type<uchar4>((q[k] >> shift) & 0x0F0F0F0Fu)) * sm.x - sm.y;
    }
}

// The products of q4k_experts_batch for a tile of up to 8 * kCols choices, 16 rows per SIMD group.
// wr is the thread's own row of the expert, ws and xs are threadgroup memory. A thread fetches
// 4 * kFetch numbers of x per turn. Places past the end of the tile repeat its first choice and are
// not written.
template <uint kCols, uint kFetch>
static inline void expert_products(device const block_q4_K* wr, device const float4* x,
                                   device float* y, device const uint* order, uint n_tile,
                                   constant ExpertBatchArgs& a, threadgroup float* ws,
                                   threadgroup float4* xs, uint row0, uint tid, uint sg) {
    constexpr uint kN = 32;   // columns per turn
    constexpr uint kRow8 = 8; // blocks of 8 rows in a tile, 2 per SIMD group
    const uint row = tid / 2;
    const uint half_turn = tid % 2; // which 16 of the 32 columns
    const uint first = tid * kFetch;
    const bool fetches = first < kCols * 64;
    const uint place = fetches ? first / 8 : 0;
    const uint col4 = first % 8;
    device const float4* xc =
        x + ulong(order[place < n_tile ? place : 0] / a.x_share) * (a.n_in / 4) + col4;

    simdgroup_float8x8 acc[kCols][2]; // choice by row
    UNROLL for (uint t = 0; t < kCols; ++t) {
        UNROLL for (uint r = 0; r < 2; ++r) {
            acc[t][r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }
    // Both are kept as 8x8 blocks of 64 numbers, by columns first, then by rows or choices.
    for (uint c0 = 0; c0 < a.n_in; c0 += kN) {
        float4 v[4];
        float4 xv[kFetch];
        q4k_unpack(wr[c0 / 256], c0 / kN % 8, half_turn, v);
        UNROLL for (uint i = 0; i < kFetch; ++i) {
            xv[i] = xc[c0 / 4 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint i = 0; i < 16; ++i) {
            const uint c = half_turn * 16 + i;
            ws[(c / 8 * kRow8 + row / 8) * 64 + c % 8 * 8 + row % 8] = v[i / 4][i % 4];
        }
        if (fetches) {
            UNROLL for (uint i = 0; i < kFetch; ++i) {
                const uint c4 = col4 + i;
                xs[(c4 / 2 * kCols + place / 8) * 16 + place % 8 * 2 + c4 % 2] = xv[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint c = 0; c < 4; ++c) {
            simdgroup_float8x8 wm[2];
            simdgroup_float8x8 xm[kCols];
            UNROLL for (uint r = 0; r < 2; ++r) {
                simdgroup_load(wm[r], ws + (c * kRow8 + sg * 2 + r) * 64, 8);
            }
            UNROLL for (uint t = 0; t < kCols; ++t) {
                simdgroup_load(xm[t], (threadgroup const float*)xs + (c * kCols + t) * 64, 8);
            }
            UNROLL for (uint t = 0; t < kCols; ++t) {
                UNROLL for (uint r = 0; r < 2; ++r) {
                    simdgroup_multiply_accumulate(acc[t][r], xm[t], wm[r], acc[t][r]);
                }
            }
        }
    }

    // The result, 8 choices at a time through the SIMD group's own 128 numbers of ws.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lane = tid % 32;
    threadgroup float* mine = ws + sg * 128;
    UNROLL for (uint t = 0; t < kCols; ++t) {
        UNROLL for (uint r = 0; r < 2; ++r) {
            simdgroup_store(acc[t][r], mine + r * 8, 16);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint c = t * 8 + lane / 4;
        if (c < n_tile) {
            device float4* yc = (device float4*)(y + ulong(order[c]) * a.n_rows + row0 + sg * 16);
            yc[lane % 4] = ((threadgroup const float4*)mine)[lane];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// q4k_matvec_id for a batch of tokens. y[c] = W[expert of c] x[c / x_share] for choice c.
// expert_order and expert_tiles (ffn.metal) put the choices in tiles of up to 32 with the same
// expert. One threadgroup of 4 SIMD groups per tile (grid y) and 64 rows (grid x). Per turn its
// threads unpack 32 columns of the 64 rows into threadgroup memory and copy the same 32 numbers of
// each choice's x there, then every SIMD group works out 16 rows for all choices.
// note(johnkimec): follows kernel_mul_mm_id (mul_mm.metal in ggml-metal), with two differences.
// weights and x stay fp32, llama.cpp rounds both to half. and a tile costs as much as the next
// multiple of 8 choices, there 16 or 32.
// note(johnkimec): 1 SIMD group with 32 rows took 398 ms per batch of 512 tokens instead of 279.
// each one fetched x for itself.
// note(johnkimec): the grid has room for the most tiles there can be. the threadgroups past the
// last tile return at once.
kernel void q4k_experts_batch(device const char* w        [[buffer(0)]],
                              device const float4* x      [[buffer(1)]],
                              device float* y             [[buffer(2)]],
                              device const uint* order    [[buffer(3)]],
                              device const uint* tiles    [[buffer(4)]],
                              constant ExpertBatchArgs& a [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint tid    [[thread_index_in_threadgroup]],
                              uint sg     [[simdgroup_index_in_threadgroup]]) {
    constexpr uint kRows = 64;
    threadgroup float ws[kRows * 32];
    threadgroup float4 xs[kMaxTile * 32 / 4];
    if (group.y >= tiles[0]) {
        return;
    }
    device const uint* tile = tiles + 1 + 3 * group.y;
    const uint n_tile = tile[2];
    order += tile[1];
    const uint row0 = group.x * kRows;
    device const block_q4_K* wr = (device const block_q4_K*)(w + ulong(tile[0]) * a.expert_bytes) +
                                  ulong(row0 + tid / 2) * (a.n_in / 256);
    if (n_tile <= 8) {
        expert_products<1, 1>(wr, x, y, order, n_tile, a, ws, xs, row0, tid, sg);
    } else if (n_tile <= 16) {
        expert_products<2, 1>(wr, x, y, order, n_tile, a, ws, xs, row0, tid, sg);
    } else if (n_tile <= 24) {
        expert_products<3, 2>(wr, x, y, order, n_tile, a, ws, xs, row0, tid, sg);
    } else {
        expert_products<4, 2>(wr, x, y, order, n_tile, a, ws, xs, row0, tid, sg);
    }
}
