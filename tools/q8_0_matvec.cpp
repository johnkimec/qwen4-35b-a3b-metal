// q8_0_matvec: run the Q8_0 matvec kernel (src/kernels/q8_0_matvec.metal) on a real tensor, check
// every row against a CPU reference and time it, for 1, 4 and 8 rows per SIMD group. CAR-9.
//
//   build/release/bin/q8_0_matvec models/Qwen4-35B-A3B-Q4_K_M-0000?-of-00003.gguf
//   build/release/bin/q8_0_matvec --tensor blk.0.hc_attn_up.weight models/...gguf
//
// The default tensor is the LM head (output.weight, 2048 in x 248320 out, 540 MB), the biggest
// Q8_0 matrix and the best bandwidth test. Use the release build, since the CPU reference is slow
// under ASan.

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

constexpr std::uint32_t kBlockWeights = 32;
constexpr std::uint32_t kBlockBytes = 34;
constexpr std::uint32_t kSimdGroups = 4; // per threadgroup
constexpr std::uint32_t kSimdWidth = 32;
constexpr double kPassRelErr = 1e-5; // relative L2 error allowed against the CPU reference

// Same layout as MatvecArgs in q8_0_matvec.metal.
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

// y = W x on the CPU for n_rows rows of Q8_0 at w, with x.size() weights per row. Each weight is
// d x q in float, as ggml dequantizes it, and the sums are in double. On all cores.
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
            for (std::uint64_t r = t; r < n_rows; r += n_threads) {
                double acc = 0;
                for (std::uint64_t b = 0; b < n_blocks; ++b) {
                    const std::uint8_t *blk = w + (r * row_bytes) + (b * kBlockBytes);
                    std::uint16_t d_bits = 0;
                    std::memcpy(&d_bits, blk, 2);
                    const float d = half_to_float(d_bits);
                    for (std::uint32_t i = 0; i < kBlockWeights; ++i) {
                        std::int8_t q = 0;
                        std::memcpy(&q, blk + 2 + i, 1);
                        const float wf = d * static_cast<float>(q);
                        acc += static_cast<double>(wf) *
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
    return {std::sqrt(diff2 / ref2), max_abs};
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

struct Variant {
    std::uint32_t rows_per_simd; // R in the kernel
    MTL::ComputePipelineState *pso;
};

int run_q8_0_matvec(int argc, char **argv) {
    std::string tensor_name = "output.weight";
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
        std::fprintf(stderr, "usage: q8_0_matvec [--tensor name] shard.gguf [shard.gguf ...]\n");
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
    if (t.type != qwen4::gguf::Type::Q8_0 || t.n_dims != 2 || t.ne[0] % kBlockWeights != 0) {
        return qwen4::die((tensor_name + " is not a 2D Q8_0 tensor").c_str());
    }
    const auto n_in = static_cast<std::uint32_t>(t.ne[0]);
    const auto n_rows = static_cast<std::uint32_t>(t.ne[1]);
    std::printf("%s in %s\n  %u in x %u out, %.1f MB\n", tensor_name.c_str(), file->path.c_str(),
                n_in, n_rows, static_cast<double>(t.nbytes) / 1e6);

    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    MTL::Device *device = MTL::CreateSystemDefaultDevice();
    if (device == nullptr) {
        return qwen4::die("no Metal device");
    }
    std::vector<Variant> variants;
    for (const std::uint32_t r : {1U, 4U, 8U}) {
        MTL::ComputePipelineState *pso =
            qwen4::make_pipeline(device, "q8_0_matvec.metal", "q8_0_matvec_r" + std::to_string(r));
        if (pso == nullptr) {
            return 1;
        }
        variants.push_back({r, pso});
    }
    MTL::CommandQueue *queue = device->newCommandQueue();

    const std::vector<float> x = random_x(n_in);
    MTL::Buffer *w = qwen4::new_no_copy_buffer(device, file->map.data(), file->map.mapped_size());
    MTL::Buffer *xb = device->newBuffer(x.size() * sizeof(float), MTL::ResourceStorageModeShared);
    MTL::Buffer *y =
        device->newBuffer(std::size_t{n_rows} * sizeof(float), MTL::ResourceStorageModeShared);
    if (w == nullptr || xb == nullptr || y == nullptr) {
        return qwen4::die("buffer allocation failed");
    }
    std::memcpy(xb->contents(), x.data(), x.size() * sizeof(float));

    const auto t0 = Clock::now();
    const std::vector<double> cpu = cpu_matvec(file->map.data() + t.offset, x, n_rows);
    std::printf("  CPU reference: %u rows in %.0f ms\n\n", n_rows, ms_since(t0));

    const auto *gpu = static_cast<const float *>(y->contents());
    const MatvecArgs args{n_in, n_rows};
    bool ok = true;
    std::printf("%-6s %10s %10s   %12s %10s\n", "", "rel error", "max |err|", "GB/s", "ms");
    for (const Variant &v : variants) {
        const qwen4::Encode encode = [&](MTL::ComputeCommandEncoder *enc) {
            enc->setComputePipelineState(v.pso);
            enc->setBuffer(w, t.offset, 0);
            enc->setBuffer(xb, 0, 1);
            enc->setBuffer(y, 0, 2);
            enc->setBytes(&args, sizeof(args), 3);
            const std::uint32_t rows_per_group = v.rows_per_simd * kSimdGroups;
            const std::uint32_t groups = (n_rows + rows_per_group - 1) / rows_per_group;
            enc->dispatchThreadgroups(MTL::Size(groups, 1, 1),
                                      MTL::Size(NS::UInteger{kSimdGroups} * kSimdWidth, 1, 1));
        };
        if (qwen4::run(queue, encode) < 0) {
            return 1;
        }
        const Err e = compare(gpu, cpu);
        if (!(e.rel_l2 < kPassRelErr)) {
            ok = false;
        }
        const auto tm = qwen4::time_runs(queue, encode);
        if (!tm) {
            return 1;
        }
        const double gbs = static_cast<double>(t.nbytes) / 1e9 / (tm->gpu_median_ms / 1e3);
        std::printf("R=%-4u %10.2e %10.2e   %7.1f GB/s %10.3f\n", v.rows_per_simd, e.rel_l2,
                    e.max_abs, gbs, tm->gpu_median_ms);
    }
    std::printf("\n%s: every version %s the CPU reference (relative error under %.0e)\n",
                ok ? "OK" : "FAIL", ok ? "matches" : "does not match", kPassRelErr);

    y->release();
    xb->release();
    w->release();
    queue->release();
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
        return run_q8_0_matvec(argc, argv);
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
