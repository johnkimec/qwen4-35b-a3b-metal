// Q8_0 matrix x vector, y = W x, with W in GGUF Q8_0 blocks and x and y as float. CAR-9.
#include <metal_stdlib>
using namespace metal;

// Same layout as ggml's block_q8_0, 32 weights in 34 bytes.
struct block_q8_0 {
    half d;      // scale
    char qs[32]; // weight = d x qs[i]
};

// Same layout as MatvecArgs in tools/q8_0_matvec.cpp and tools/bringup.cpp.
struct MatvecArgs {
    uint n_in;   // weights per row, a multiple of 32
    uint n_rows; // rows of W, the length of y
};

// One SIMD group per R consecutive rows. A row of n_in weights is cut into parts of 8 (a quarter
// block), and the 32 lanes take the parts in turn. A lane loads its 8 values of x once and uses
// them for all R rows, as in q4k_matvec.metal.
// note(johnkimec): parts of 8, not whole blocks, so a 256-wide row (hc_attn_up) still has one part
// per lane and a 2048-wide row has 8.
// note(johnkimec): a block is 34 bytes, so qs is only 2-byte aligned. it is read as packed_char4,
// which needs no alignment.
template <uint R>
kernel void q8_0_matvec(device const block_q8_0* w [[buffer(0)]],
                        device const float4* x      [[buffer(1)]],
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
    const uint nb = a.n_in / 32;

    float acc[R];
    for (uint r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }
    for (uint p = lane; p < nb * 4; p += 32) {
        const float4 x0 = x[p * 2];
        const float4 x1 = x[p * 2 + 1];
        for (uint r = 0; r < R; ++r) {
            const uint row = row0 + r;
            if (row >= a.n_rows) {
                break;
            }
            device const block_q8_0& b = w[ulong(row) * nb + p / 4];
            device const packed_char4* q = (device const packed_char4*)(b.qs + (p % 4) * 8);
            const float4 q0 = float4(char4(q[0]));
            const float4 q1 = float4(char4(q[1]));
            acc[r] += float(b.d) * (dot(q0, x0) + dot(q1, x1));
        }
    }
    for (uint r = 0; r < R; ++r) {
        const float total = simd_sum(acc[r]);
        if (lane == 0 && row0 + r < a.n_rows) {
            y[row0 + r] = total;
        }
    }
}

typedef decltype(q8_0_matvec<1>) q8_0_matvec_t;
template [[host_name("q8_0_matvec_r1")]] kernel q8_0_matvec_t q8_0_matvec<1>;
template [[host_name("q8_0_matvec_r4")]] kernel q8_0_matvec_t q8_0_matvec<4>;
template [[host_name("q8_0_matvec_r8")]] kernel q8_0_matvec_t q8_0_matvec<8>;
