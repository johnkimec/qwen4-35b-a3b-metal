// Matrix x many vectors, Y = X W^T, for reading a prompt in batches of tokens. W is a GGUF Q8_0,
// BF16 or F32 matrix, X and Y are float with one row per token.
#include <metal_stdlib>
using namespace metal;

// Same layout as MatvecArgs in src/kernel_args.h.
struct MatvecArgs {
    uint n_in;   // weights per row, a multiple of 256
    uint n_rows; // rows of W, the numbers per token in Y
};

#define UNROLL _Pragma("clang loop unroll(full)")

// 4 * kCount weights of a row as fp32, from weight 32b + 4 * first on, all in the 32 of block b.
struct RowQ8_0 {
    struct Block {
        half d;      // scale
        char qs[32]; // weight = d x qs[i]
    };
    static uint row_bytes(uint n_in) {
        return n_in / 32 * sizeof(Block);
    }
    template <uint kCount>
    static void read(device const char* row, uint b, uint first, thread float4* v) {
        device const Block& block = reinterpret_cast<device const Block*>(row)[b];
        device const packed_char4* q =
            reinterpret_cast<device const packed_char4*>(block.qs) + first;
        const float d = float(block.d);
        UNROLL for (uint i = 0; i < kCount; ++i) {
            v[i] = float4(char4(q[i])) * d;
        }
    }
};

struct RowBf16 {
    static uint row_bytes(uint n_in) {
        return n_in * 2;
    }
    template <uint kCount>
    static void read(device const char* row, uint b, uint first, thread float4* v) {
        device const ushort4* w =
            reinterpret_cast<device const ushort4*>(row) + b * 8 + first;
        UNROLL for (uint i = 0; i < kCount; ++i) {
            v[i] = as_type<float4>(uint4(w[i]) << 16);
        }
    }
};

struct RowF32 {
    static uint row_bytes(uint n_in) {
        return n_in * 4;
    }
    template <uint kCount>
    static void read(device const char* row, uint b, uint first, thread float4* v) {
        device const float4* w = reinterpret_cast<device const float4*>(row) + b * 8 + first;
        UNROLL for (uint i = 0; i < kCount; ++i) {
            v[i] = w[i];
        }
    }
};

// One threadgroup per 32 rows of W (grid x) and 32 tokens (grid y). Its SIMD groups share the
// columns, each takes an equal stretch of them, and their results are added at the end. Per turn
// each lane unpacks 32 weights of its own row into threadgroup memory, then 8x8 matrix products add
// those 32 columns to the SIMD group's 32 x 32 result.
// note(johnkimec): the weights are read once for 32 tokens. one token at a time reads them 32
// times, and that is where most of its time goes.
// note(johnkimec): 8 SIMD groups per threadgroup, so that a matrix with few rows still fills the
// GPU. the 260 rows of a blend are only 9 threadgroups, and with 1 SIMD group each they took 5
// times as long. matmul_wide below is faster for large matrices and batches.
// note(johnkimec): the threadgroup memory is sized by kSg, since every threadgroup reserves all of
// it. 32 KB for threadgroups of 1 SIMD group made the large matrices 3 to 4 times slower.
// note(johnkimec): with fewer than 32 tokens left the rest of the 32 are worked out too, from
// whatever x holds there. y has room for them and nothing reads them.
// note(johnkimec): follows kernel_mul_mm (ggml-metal/kernels/mul_mm.metal), except that it unpacks
// to fp32. llama.cpp unpacks Q8_0 to half, which rounds every weight.
template <typename Row>
kernel void matmul(device const char* w     [[buffer(0)]],
                   device const float* x    [[buffer(1)]],
                   device float* y          [[buffer(2)]],
                   constant MatvecArgs& a   [[buffer(3)]],
                   uint2 group    [[threadgroup_position_in_grid]],
                   uint tid       [[thread_index_in_threadgroup]],
                   uint2 threads  [[threads_per_threadgroup]],
                   uint sg        [[simdgroup_index_in_threadgroup]],
                   uint lane      [[thread_index_in_simdgroup]]) {
    constexpr uint kN = 32; // rows, tokens and columns per turn
    constexpr uint kSg = 8; // SIMD groups per threadgroup, as kMatmulGroups in src/kernel_args.h
    // The unpacked weights, column by row, and at the end the result, token by row. 4 KB per SIMD
    // group, so 8 of them fill the 32 KB a threadgroup may have.
    threadgroup float shared[kSg * kN * kN];
    threadgroup float* part = shared + sg * kN * kN;
    const uint row0 = group.x * kN;
    x += ulong(group.y * kN) * a.n_in;
    y += ulong(group.y * kN) * a.n_rows;
    // Rows past the end repeat the last one and are not written.
    device const char* wr = w + ulong(min(row0 + lane, a.n_rows - 1)) * Row::row_bytes(a.n_in);

    simdgroup_float8x8 acc[4][4]; // token by row
    UNROLL for (uint t = 0; t < 4; ++t) {
        UNROLL for (uint r = 0; r < 4; ++r) {
            acc[t][r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }
    const uint n_cols = a.n_in / kSg;
    for (uint c0 = sg * n_cols; c0 < (sg + 1) * n_cols; c0 += kN) {
        float4 v[8];
        Row::template read<8>(wr, c0 / kN, 0, v);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint i = 0; i < kN; ++i) {
            part[i * kN + lane] = v[i / 4][i % 4];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint c = 0; c < 4; ++c) {
            simdgroup_float8x8 wm[4];
            simdgroup_float8x8 xm[4];
            UNROLL for (uint i = 0; i < 4; ++i) {
                simdgroup_load(wm[i], part + c * 8 * kN + i * 8, kN);
                simdgroup_load(xm[i], x + ulong(i * 8) * a.n_in + c0 + c * 8, a.n_in);
            }
            UNROLL for (uint t = 0; t < 4; ++t) {
                UNROLL for (uint r = 0; r < 4; ++r) {
                    simdgroup_multiply_accumulate(acc[t][r], xm[t], wm[r], acc[t][r]);
                }
            }
        }
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL for (uint t = 0; t < 4; ++t) {
        UNROLL for (uint r = 0; r < 4; ++r) {
            simdgroup_store(acc[t][r], part + t * 8 * kN + r * 8, kN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < kN * kN; i += threads.x) {
        float sum = shared[i];
        UNROLL for (uint k = 1; k < kSg; ++k) {
            sum += shared[k * kN * kN + i];
        }
        const uint row = row0 + i % kN;
        if (row < a.n_rows) {
            y[ulong(i / kN) * a.n_rows + row] = sum;
        }
    }
}

// matmul for a matrix with many rows, a multiple of 64. One threadgroup of 4 SIMD groups per 64
// rows (grid x) and 64 tokens (grid y). Per turn its threads unpack 32 columns of the 64 rows into
// threadgroup memory and copy the same columns of x there. Every SIMD group takes 32 rows and 32
// tokens.
// note(johnkimec): the weights are read once for 64 tokens. the largest matrix, 2048 x 12288, takes
// 4.2 ms per batch of 512 tokens instead of 4.9. a matrix with few rows gives too few threadgroups
// for the 32 cores this way, the 260 rows of a blend take 1.7 times as long as with matmul.
// note(johnkimec): the threadgroup shape is that of kernel_mul_mm (mul_mm.metal in ggml-metal).
// note(johnkimec): with kStretches 8 the columns are summed in the same 8 stretches as in matmul,
// one after the other here, and the stretches are added in the same order. so both give the same
// bits. kStretches 1 sums all columns in one go, which is 1.3 times as fast and rounds differently.
// which tokens get this kernel depends on the batch length, and with 1 so do the last bits.
// note(johnkimec): 1 only up to 512 columns (kOneSumCols in src/kernel_args.h), where it is rel
// 3e-7 to 4e-7 off matmul. with 2048 and 4096 columns it is 8e-7 to 1e-6 off, and the indexer keys
// of the tiny model then fail batch-check (rel 1.1e-4, limit 1e-4).
template <typename Row, uint kStretches>
kernel void matmul_wide(device const char* w   [[buffer(0)]],
                        device const float* x  [[buffer(1)]],
                        device float* y        [[buffer(2)]],
                        constant MatvecArgs& a [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint tid    [[thread_index_in_threadgroup]],
                        uint sg     [[simdgroup_index_in_threadgroup]]) {
    constexpr uint kStep = 64; // rows and tokens
    constexpr uint kN = 32;    // columns per turn
    constexpr uint kFetch = 4; // float4s of x per thread and turn
    // Both in 8x8 blocks of 64 numbers, by columns first, then by rows or tokens.
    threadgroup float ws[kStep * kN];
    threadgroup float4 xs[kStep * kN / 4];
    const uint row0 = group.x * kStep;
    const uint row = tid / 2;
    const uint half_turn = tid % 2; // which 16 of the 32 columns
    const uint token = tid * kFetch / 8;
    const uint col4 = tid * kFetch % 8;
    device const char* wr = w + ulong(row0 + row) * Row::row_bytes(a.n_in);
    device const float4* xr =
        (device const float4*)(x + ulong(group.y * kStep + token) * a.n_in) + col4;

    const simdgroup_float8x8 one(1.0f);
    simdgroup_float8x8 total[4][4]; // token by row
    simdgroup_float8x8 acc[4][4];
    const uint n_turns = a.n_in / kN / kStretches;
    for (uint s = 0; s < kStretches; ++s) {
        UNROLL for (uint t = 0; t < 4; ++t) {
            UNROLL for (uint r = 0; r < 4; ++r) {
                acc[t][r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }
        for (uint b = s * n_turns; b < (s + 1) * n_turns; ++b) {
            float4 v[4];
            float4 xv[kFetch];
            Row::template read<4>(wr, b, half_turn * 4, v);
            UNROLL for (uint i = 0; i < kFetch; ++i) {
                xv[i] = xr[b * 8 + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL for (uint i = 0; i < 16; ++i) {
                const uint c = half_turn * 16 + i;
                ws[(c / 8 * (kStep / 8) + row / 8) * 64 + c % 8 * 8 + row % 8] = v[i / 4][i % 4];
            }
            UNROLL for (uint i = 0; i < kFetch; ++i) {
                const uint c4 = col4 + i;
                xs[(c4 / 2 * (kStep / 8) + token / 8) * 16 + token % 8 * 2 + c4 % 2] = xv[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL for (uint c = 0; c < 4; ++c) {
                simdgroup_float8x8 wm[4];
                simdgroup_float8x8 xm[4];
                UNROLL for (uint r = 0; r < 4; ++r) {
                    simdgroup_load(wm[r], ws + (c * (kStep / 8) + sg % 2 * 4 + r) * 64, 8);
                }
                UNROLL for (uint t = 0; t < 4; ++t) {
                    simdgroup_load(xm[t],
                                   (threadgroup const float*)xs +
                                       (c * (kStep / 8) + sg / 2 * 4 + t) * 64,
                                   8);
                }
                UNROLL for (uint t = 0; t < 4; ++t) {
                    UNROLL for (uint r = 0; r < 4; ++r) {
                        simdgroup_multiply_accumulate(acc[t][r], xm[t], wm[r], acc[t][r]);
                    }
                }
            }
        }
        // note(johnkimec): Metal has no + for these matrices. acc x 1 + total rounds once, like +.
        UNROLL for (uint t = 0; t < 4; ++t) {
            UNROLL for (uint r = 0; r < 4; ++r) {
                if (s == 0) {
                    total[t][r] = acc[t][r];
                } else {
                    simdgroup_multiply_accumulate(total[t][r], acc[t][r], one, total[t][r]);
                }
            }
        }
    }

    y += ulong(group.y * kStep + sg / 2 * 32) * a.n_rows + row0 + sg % 2 * 32;
    UNROLL for (uint t = 0; t < 4; ++t) {
        UNROLL for (uint r = 0; r < 4; ++r) {
            simdgroup_store(total[t][r], y + ulong(t * 8) * a.n_rows + r * 8, a.n_rows);
        }
    }
}

typedef decltype(matmul<RowQ8_0>) matmul_t;
template [[host_name("matmul_q8_0")]] kernel matmul_t matmul<RowQ8_0>;
template [[host_name("matmul_bf16")]] kernel matmul_t matmul<RowBf16>;
template [[host_name("matmul_f32")]] kernel matmul_t matmul<RowF32>;

typedef decltype(matmul_wide<RowQ8_0, 8>) matmul_wide_t;
template [[host_name("matmul_q8_0_wide")]] kernel matmul_wide_t matmul_wide<RowQ8_0, 8>;
template [[host_name("matmul_bf16_wide")]] kernel matmul_wide_t matmul_wide<RowBf16, 8>;
template [[host_name("matmul_q8_0_wide_one_sum")]] kernel matmul_wide_t matmul_wide<RowQ8_0, 1>;
template [[host_name("matmul_bf16_wide_one_sum")]] kernel matmul_wide_t matmul_wide<RowBf16, 1>;
