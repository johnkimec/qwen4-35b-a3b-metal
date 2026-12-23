// BF16 matrix x vector, y = W x, with W in GGUF BF16 and x and y as float.
#include <metal_stdlib>
using namespace metal;

// Same layout as MatvecArgs in src/kernel_args.h.
struct MatvecArgs {
    uint n_in;   // weights per row, a multiple of 8
    uint n_rows; // rows of W, the length of y
};

// A bf16 is the top 16 bits of a float, so widening one is a shift.
inline float4 bf16x4_to_float4(ushort4 u) {
    return as_type<float4>(uint4(u) << 16);
}

// One SIMD group per R consecutive rows. A row of n_in weights is cut into parts of 8 (16 bytes),
// and the 32 lanes take the parts in turn, as in q8_0_matvec.metal. A lane loads its 8 values of
// x once and uses them for all R rows.
// note(johnkimec): rows are read as ushort4, which needs 8-byte alignment. tensor offsets are
// multiples of 32 bytes and rows are multiples of 16 bytes (n_in is a multiple of 8).
template <uint R>
kernel void bf16_matvec(device const ushort4* w [[buffer(0)]],
                        device const float4* x  [[buffer(1)]],
                        device float* y         [[buffer(2)]],
                        constant MatvecArgs& a  [[buffer(3)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint sg    [[simdgroup_index_in_threadgroup]],
                        uint n_sg  [[simdgroups_per_threadgroup]],
                        uint lane  [[thread_index_in_simdgroup]]) {
    const uint row0 = (group * n_sg + sg) * R;
    if (row0 >= a.n_rows) {
        return;
    }
    const uint w4_per_row = a.n_in / 4;

    float acc[R];
    for (uint r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }
    for (uint p = lane; p < a.n_in / 8; p += 32) {
        const float4 x0 = x[p * 2];
        const float4 x1 = x[p * 2 + 1];
        for (uint r = 0; r < R; ++r) {
            const uint row = row0 + r;
            if (row >= a.n_rows) {
                break;
            }
            device const ushort4* wr = w + ulong(row) * w4_per_row + p * 2;
            acc[r] += dot(bf16x4_to_float4(wr[0]), x0) + dot(bf16x4_to_float4(wr[1]), x1);
        }
    }
    for (uint r = 0; r < R; ++r) {
        const float total = simd_sum(acc[r]);
        if (lane == 0 && row0 + r < a.n_rows) {
            y[row0 + r] = total;
        }
    }
}

typedef decltype(bf16_matvec<1>) bf16_matvec_t;
template [[host_name("bf16_matvec_r1")]] kernel bf16_matvec_t bf16_matvec<1>;
template [[host_name("bf16_matvec_r4")]] kernel bf16_matvec_t bf16_matvec<4>;
template [[host_name("bf16_matvec_r8")]] kernel bf16_matvec_t bf16_matvec<8>;
