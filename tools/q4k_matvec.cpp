// q4k_matvec: run the Q4_K matvec kernel (src/kernels/q4k_matvec.metal) on a real expert tensor,
// check it against a CPU reference and time it, for 1, 4 and 8 rows per SIMD group, each with an
// fp32 and an fp16 input vector. CAR-8.
//
//   build/release/bin/q4k_matvec models/Qwen4-35B-A3B-Q4_K_M-0000?-of-00003.gguf
//   build/release/bin/q4k_matvec --tensor blk.0.ffn_down_exps.weight models/...gguf
//
// The 3D expert tensor [in, out, experts] is one matrix of out x experts rows, since each expert's
// rows follow the one before. The check covers every row. Timing runs the whole tensor, and one
// expert at a time (what a decode step reads). Use the release build, since the CPU reference is
// slow under ASan.

#include "gguf.h"
#include "metal_util.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using qwen4::gguf::File;
using qwen4::gguf::Tensor;
using Clock = std::chrono::steady_clock;

constexpr std::uint32_t kBlockWeights = 256;
constexpr std::uint32_t kBlockBytes = 144;
constexpr std::uint32_t kSimdGroups = 4; // per threadgroup
constexpr std::uint32_t kSimdWidth = 32;
constexpr double kPassRelErr = 1e-4;    // fp32 x must match the CPU this closely (relative L2)
constexpr double kPassRelErrF16 = 1e-2; // fp16 x

// Same layout as MatvecArgs in q4k_matvec.metal.
struct MatvecArgs {
    std::uint32_t n_in;
    std::uint32_t n_rows;
};

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// IEEE half to float, exact.
float half_to_float(std::uint16_t h) {
    const std::uint32_t bits = h;
    const std::uint32_t exp = (bits >> 10U) & 0x1FU;
    const std::uint32_t mant = bits & 0x3FFU;
    double v = 0;
    if (exp == 0) {
        v = std::ldexp(static_cast<double>(mant), -24);
    } else if (exp == 31) {
        v = mant == 0 ? std::numeric_limits<double>::infinity()
                      : std::numeric_limits<double>::quiet_NaN();
    } else {
        v = std::ldexp(static_cast<double>(mant | 0x400U), static_cast<int>(exp) - 25);
    }
    return static_cast<float>((bits & 0x8000U) != 0 ? -v : v);
}

struct ScaleMin {
    std::uint32_t scale;
    std::uint32_t min;
};

// Sub-block j's 6-bit scale and min, as get_scale_min_k4 in ggml and dequant_q4k in
// background/q4k.py.
ScaleMin scale_min(const std::uint8_t *s, std::uint32_t j) {
    const auto at = [s](std::uint32_t i) { return std::uint32_t{s[i]}; };
    if (j < 4) {
        return {at(j) & 63U, at(j + 4) & 63U};
    }
    return {(at(j + 4) & 0xFU) | ((at(j - 4) >> 6U) << 4U),
            (at(j + 4) >> 4U) | ((at(j) >> 6U) << 4U)};
}

// One block's 256 weights, with the formula of background/q4k.py, w = (d sc) q - (dmin m).
// note(johnkimec): this is the straightforward per-weight form. the kernel factors the scales out
// of its sums instead, so the two agree only up to float rounding.
void dequant_block(const std::uint8_t *blk, float *out) {
    std::uint16_t d_bits = 0;
    std::uint16_t dmin_bits = 0;
    std::memcpy(&d_bits, blk, 2);
    std::memcpy(&dmin_bits, blk + 2, 2);
    const float d = half_to_float(d_bits);
    const float dmin = half_to_float(dmin_bits);
    const std::uint8_t *sc = blk + 4;
    const std::uint8_t *qs = blk + 16;
    for (std::uint32_t part = 0; part < 4; ++part) {
        const ScaleMin lo = scale_min(sc, 2 * part);
        const ScaleMin hi = scale_min(sc, (2 * part) + 1);
        const float d_lo = d * static_cast<float>(lo.scale);
        const float m_lo = dmin * static_cast<float>(lo.min);
        const float d_hi = d * static_cast<float>(hi.scale);
        const float m_hi = dmin * static_cast<float>(hi.min);
        for (std::uint32_t l = 0; l < 32; ++l) {
            const std::uint32_t q = qs[(32 * part) + l];
            out[(64 * part) + l] = (d_lo * static_cast<float>(q & 0xFU)) - m_lo;
            out[(64 * part) + 32 + l] = (d_hi * static_cast<float>(q >> 4U)) - m_hi;
        }
    }
}

// y = W x on the CPU for n_rows rows of Q4_K at w, with x.size() weights per row. Dequantized in
// float, summed in double, on all cores.
std::vector<double> cpu_matvec(const std::uint8_t *w, const std::vector<float> &x,
                               std::uint64_t n_rows) {
    const std::uint64_t n_blocks = x.size() / kBlockWeights;
    const std::uint64_t row_bytes = n_blocks * kBlockBytes;
    std::vector<double> y(n_rows);
    const unsigned n_threads = std::max(1U, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (unsigned t = 0; t < n_threads; ++t) {
        pool.emplace_back([&y, &x, w, n_blocks, row_bytes, n_rows, n_threads, t] {
            std::vector<float> wf(kBlockWeights);
            for (std::uint64_t r = t; r < n_rows; r += n_threads) {
                double acc = 0;
                for (std::uint64_t b = 0; b < n_blocks; ++b) {
                    dequant_block(w + (r * row_bytes) + (b * kBlockBytes), wf.data());
                    for (std::uint32_t i = 0; i < kBlockWeights; ++i) {
                        acc += static_cast<double>(wf[i]) *
                               static_cast<double>(x[(b * kBlockWeights) + i]);
                    }
                }
                y[r] = acc;
            }
        });
    }
    for (std::thread &th : pool) {
        th.join();
    }
    return y;
}

struct Err {
    double rel_l2;  // |gpu - cpu| / |cpu|, over the whole vector
    double max_abs; // largest |gpu - cpu| of one row
    double cpu_rms; // typical size of one output, for scale
};

Err compare(const float *gpu, const std::vector<double> &cpu) {
    double diff2 = 0;
    double ref2 = 0;
    double max_abs = 0;
    for (std::size_t i = 0; i < cpu.size(); ++i) {
        const double d = static_cast<double>(gpu[i]) - cpu[i];
        diff2 += d * d;
        ref2 += cpu[i] * cpu[i];
        max_abs = std::max(max_abs, std::abs(d));
    }
    const auto n = static_cast<double>(cpu.size());
    return {std::sqrt(diff2 / ref2), max_abs, std::sqrt(ref2 / n)};
}

// note(johnkimec): random x in [-1, 1), fixed seed, so every run checks the same numbers.
std::vector<float> random_x(std::uint32_t n) {
    std::vector<float> x(n);
    std::uint64_t s = 0x9E3779B97F4A7C15ULL; // splitmix64
    for (float &v : x) {
        s += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = s;
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        z ^= z >> 31U;
        v = static_cast<float>(static_cast<double>(z >> 11U) * 0x1.0p-53 * 2.0 - 1.0);
    }
    return x;
}

// The tensor's shape as a matrix.
struct Shape {
    std::uint32_t n_in;            // weights per row
    std::uint32_t rows_per_expert; // ne[1]
    std::uint32_t n_experts;       // ne[2], 1 for a 2D tensor
    std::uint64_t row_bytes;
    std::uint64_t expert_bytes;
};

struct Variant {
    std::string name;
    MTL::ComputePipelineState *pso;
    MTL::Buffer *x;
    std::uint32_t rows_per_simd; // R in the kernel
    bool fp32;
};

struct Bufs {
    MTL::Buffer *w; // the shard, no-copy
    MTL::Buffer *y;
};

// One dispatch of the kernel over n_rows rows starting at byte w_offset of the shard.
void encode_matvec(MTL::ComputeCommandEncoder *enc, const Variant &v, const Bufs &b,
                   std::uint64_t w_offset, MatvecArgs args) {
    enc->setComputePipelineState(v.pso);
    enc->setBuffer(b.w, w_offset, 0);
    enc->setBuffer(v.x, 0, 1);
    enc->setBuffer(b.y, 0, 2);
    enc->setBytes(&args, sizeof(args), 3);
    const std::uint32_t rows_per_group = v.rows_per_simd * kSimdGroups;
    const std::uint32_t groups = (args.n_rows + rows_per_group - 1) / rows_per_group;
    enc->dispatchThreadgroups(MTL::Size(groups, 1, 1),
                              MTL::Size(NS::UInteger{kSimdGroups} * kSimdWidth, 1, 1));
}

int run_q4k_matvec(int argc, char **argv) {
    std::string tensor_name = "blk.0.ffn_gate_exps.weight";
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--tensor" && i + 1 < argc) {
            tensor_name = argv[++i];
        } else {
            paths.emplace_back(arg);
        }
    }
    if (paths.empty()) {
        std::fprintf(stderr, "usage: q4k_matvec [--tensor name] shard.gguf [shard.gguf ...]\n");
        return 2;
    }

    std::optional<File> file;
    for (const std::string &p : paths) {
        File f = File::open(p);
        if (f.find(tensor_name) != nullptr) {
            file = std::move(f);
            break;
        }
    }
    if (!file) {
        return qwen4::die(("no tensor " + tensor_name + " in the given files").c_str());
    }
    const Tensor &t = *file->find(tensor_name);
    if (t.type != qwen4::gguf::Type::Q4_K || t.ne[0] % kBlockWeights != 0 || t.n_dims > 3) {
        return qwen4::die((tensor_name + " is not a 2D or 3D Q4_K tensor").c_str());
    }
    Shape s{};
    s.n_in = static_cast<std::uint32_t>(t.ne[0]);
    s.rows_per_expert = static_cast<std::uint32_t>(t.ne[1]);
    s.n_experts = static_cast<std::uint32_t>(t.ne[2]);
    s.row_bytes = std::uint64_t{s.n_in} / kBlockWeights * kBlockBytes;
    s.expert_bytes = s.row_bytes * s.rows_per_expert;
    const std::uint32_t n_rows = s.rows_per_expert * s.n_experts;
    std::printf("%s in %s\n  %u in x %u out x %u experts, %.1f MB, %.3f MB per expert\n",
                tensor_name.c_str(), file->path.c_str(), s.n_in, s.rows_per_expert, s.n_experts,
                static_cast<double>(t.nbytes) / 1e6, static_cast<double>(s.expert_bytes) / 1e6);

    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    MTL::Device *device = MTL::CreateSystemDefaultDevice();
    if (device == nullptr) {
        return qwen4::die("no Metal device");
    }
    MTL::ComputePipelineState *to16 =
        qwen4::make_pipeline(device, "q4k_matvec.metal", "f32_to_f16");
    if (to16 == nullptr) {
        return 1;
    }
    MTL::CommandQueue *queue = device->newCommandQueue();

    const std::vector<float> x = random_x(s.n_in);
    MTL::Buffer *w = qwen4::new_no_copy_buffer(device, file->map.data(), file->map.mapped_size());
    MTL::Buffer *x32 = device->newBuffer(x.size() * sizeof(float), MTL::ResourceStorageModeShared);
    MTL::Buffer *x16 = device->newBuffer(x.size() * 2, MTL::ResourceStorageModeShared);
    MTL::Buffer *y =
        device->newBuffer(std::size_t{n_rows} * sizeof(float), MTL::ResourceStorageModeShared);
    if (w == nullptr || x32 == nullptr || x16 == nullptr || y == nullptr) {
        return qwen4::die("buffer allocation failed");
    }
    std::memcpy(x32->contents(), x.data(), x.size() * sizeof(float));
    const std::uint32_t n_in = s.n_in;
    if (qwen4::run(queue, [&](MTL::ComputeCommandEncoder *enc) {
            enc->setComputePipelineState(to16);
            enc->setBuffer(x32, 0, 0);
            enc->setBuffer(x16, 0, 1);
            enc->dispatchThreads(MTL::Size(n_in, 1, 1),
                                 MTL::Size(std::min<NS::UInteger>(n_in, 256), 1, 1));
        }) < 0) {
        return 1;
    }

    auto t0 = Clock::now();
    const std::vector<double> cpu = cpu_matvec(file->map.data() + t.offset, x, n_rows);
    std::printf("  CPU reference: %u rows in %.0f ms\n\n", n_rows, ms_since(t0));

    std::vector<Variant> variants;
    for (const std::uint32_t r : {1U, 4U, 8U}) {
        for (const bool fp32 : {true, false}) {
            const std::string kernel =
                "q4k_matvec_r" + std::to_string(r) + (fp32 ? "_f32" : "_f16");
            MTL::ComputePipelineState *pso =
                qwen4::make_pipeline(device, "q4k_matvec.metal", kernel);
            if (pso == nullptr) {
                return 1;
            }
            variants.push_back({"R=" + std::to_string(r) + (fp32 ? " fp32 x" : " fp16 x"), pso,
                                fp32 ? x32 : x16, r, fp32});
        }
    }

    const Bufs bufs{w, y};
    const auto *gpu = static_cast<const float *>(y->contents());
    bool ok = true;
    std::printf("R = rows per SIMD group\n\n%-12s %10s %10s %8s   %14s   %24s\n", "", "rel error",
                "max |err|", "|y| rms", "whole tensor", "one expert at a time");
    for (const Variant &v : variants) {
        // Check every row of the tensor, in one dispatch.
        const MatvecArgs all{s.n_in, n_rows};
        if (qwen4::run(queue, [&](MTL::ComputeCommandEncoder *enc) {
                encode_matvec(enc, v, bufs, t.offset, all);
            }) < 0) {
            return 1;
        }
        const Err e = compare(gpu, cpu);
        // note(johnkimec): fp16 x is expected to be off by ~2e-4 (rounding x alone, computed from
        // these weights), so it only fails on a gross error.
        if (!(e.rel_l2 < (v.fp32 ? kPassRelErr : kPassRelErrF16))) {
            ok = false;
        }

        // Time the whole tensor.
        const auto whole = qwen4::time_runs(queue, [&](MTL::ComputeCommandEncoder *enc) {
            encode_matvec(enc, v, bufs, t.offset, all);
        });
        // note(johnkimec): each run takes the next expert, so what it reads is not still in the
        // 48 MB system-level cache from the run before (256 experts x 0.59 MB = 151 MB).
        std::uint64_t k = 0;
        const MatvecArgs one{s.n_in, s.rows_per_expert};
        const auto single =
            qwen4::time_runs(queue,
                             [&](MTL::ComputeCommandEncoder *enc) {
                                 const std::uint64_t e_off =
                                     t.offset + ((k++ % s.n_experts) * s.expert_bytes);
                                 encode_matvec(enc, v, bufs, e_off, one);
                             },
                             {.warmup = 3, .iters = 50});
        if (!whole || !single) {
            return 1;
        }
        const double whole_gbs = static_cast<double>(t.nbytes) / 1e9 / (whole->gpu_median_ms / 1e3);
        const double single_gbs =
            static_cast<double>(s.expert_bytes) / 1e9 / (single->gpu_median_ms / 1e3);
        std::printf("%-12s %10.2e %10.2e %8.3f   %8.1f GB/s   %10.1f GB/s, %5.1f us\n",
                    v.name.c_str(), e.rel_l2, e.max_abs, e.cpu_rms, whole_gbs, single_gbs,
                    single->gpu_median_ms * 1e3);
    }
    std::printf("\n%s: every version %s the CPU reference (relative error under %.0e for fp32 x, "
                "%.0e for fp16 x)\n",
                ok ? "OK" : "FAIL", ok ? "matches" : "does not match", kPassRelErr, kPassRelErrF16);

    y->release();
    x16->release();
    x32->release();
    w->release();
    queue->release();
    to16->release();
    for (const Variant &v : variants) {
        v.pso->release();
    }
    device->release();
    pool->release();
    return ok ? 0 : 1;
}

} // namespace

// note(johnkimec): File::open, std::vector and std::thread can throw, and main must not.
int main(int argc, char **argv) {
    try {
        return run_q4k_matvec(argc, argv);
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
