// F32 matrix x vector, y = W x, with W, x and y all float.
#include <metal_stdlib>
using namespace metal;

// Same layout as MatvecArgs in src/kernel_args.h.
struct MatvecArgs {
    uint n_in;   // weights per row, a multiple of 4
    uint n_rows; // rows of W, the length of y
};

// One SIMD group per row. The 32 lanes take the row's float4s in turn, then add up.
// note(johnkimec): only small F32 matrices exist (the shared expert's gate is 1 row of 2048, the
// MoE router 16 rows of 2048 in the tiny model and 256 in the real one), so no R rows per SIMD
// group here.
kernel void f32_matvec(device const float4* w [[buffer(0)]],
                       device const float4* x [[buffer(1)]],
                       device float* y        [[buffer(2)]],
                       constant MatvecArgs& a [[buffer(3)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint sg    [[simdgroup_index_in_threadgroup]],
                       uint n_sg  [[simdgroups_per_threadgroup]],
                       uint lane  [[thread_index_in_simdgroup]]) {
    const uint row = group * n_sg + sg;
    if (row >= a.n_rows) {
        return;
    }
    const uint n4 = a.n_in / 4;
    device const float4* wr = w + ulong(row) * n4;
    float acc = 0.0f;
    for (uint p = lane; p < n4; p += 32) {
        acc += dot(wr[p], x[p]);
    }
    const float total = simd_sum(acc);
    if (lane == 0) {
        y[row] = total;
    }
}
