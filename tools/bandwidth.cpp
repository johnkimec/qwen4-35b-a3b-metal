// Read bandwidth: how many GB/s a plain streaming read reaches on this GPU. CAR-7.
// Two read patterns x buffer size x thread count. Checks that the GPU read every byte, and prints
// the best result as a % of the 400 GB/s spec.

#include "metal_util.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

namespace {

constexpr double kSpecGBs = 400.0;
constexpr double kBytesPerToken = 3.27e9; // weights read per decode token, counted on Day 2
constexpr std::uint64_t kMB = 1ULL << 20U;
constexpr std::uint64_t kMaxBytes = 4096 * kMB;
constexpr std::uint32_t kMaxThreads = 1U << 20U;

// note(johnkimec): random bytes, so a read that skips data can't pass the xor check by luck.
void fill(std::uint8_t *p, std::uint64_t bytes) {
    std::uint64_t x = 0x9E3779B97F4A7C15ULL; // splitmix64
    for (std::uint64_t i = 0; i + 8 <= bytes; i += 8) {
        x += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = x;
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        z ^= z >> 31U;
        std::memcpy(p + i, &z, 8);
    }
}

// XOR of every 32-bit word, the same value the GPU's per-thread results fold to.
std::uint32_t cpu_xor(const std::uint8_t *p, std::uint64_t bytes) {
    std::uint64_t acc = 0;
    for (std::uint64_t i = 0; i + 8 <= bytes; i += 8) {
        std::uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        acc ^= w;
    }
    return static_cast<std::uint32_t>(acc ^ (acc >> 32U));
}

struct Kernel {
    const char *name;
    MTL::ComputePipelineState *pso;
};

struct Pass {
    std::uint64_t bytes;
    std::uint32_t threads;
};

struct Best {
    double gbs = 0;
    const char *kernel = "";
    Pass pass{0, 0};
};

int run_bandwidth() {
    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();

    MTL::Device *device = MTL::CreateSystemDefaultDevice();
    if (device == nullptr) {
        return qwen4::die("no Metal device");
    }
    std::printf("device: %s\n", device->name()->utf8String());

    const std::vector<Kernel> kernels = {
        {"read_bw", qwen4::make_pipeline(device, "read_bw.metal", "read_bw")},
        {"read_bw_block", qwen4::make_pipeline(device, "read_bw.metal", "read_bw_block")},
    };
    for (const Kernel &k : kernels) {
        if (k.pso == nullptr) {
            return 1;
        }
    }
    MTL::CommandQueue *queue = device->newCommandQueue();

    MTL::Buffer *src = device->newBuffer(kMaxBytes, MTL::ResourceStorageModeShared);
    MTL::Buffer *out = device->newBuffer(std::size_t{kMaxThreads} * sizeof(std::uint32_t),
                                         MTL::ResourceStorageModeShared);
    if (src == nullptr || out == nullptr) {
        return qwen4::die("newBuffer failed");
    }
    auto *bytes = static_cast<std::uint8_t *>(src->contents());
    std::printf("filling %.1f GB...\n", static_cast<double>(kMaxBytes) / 1e9);
    fill(bytes, kMaxBytes);

    // note(johnkimec): every run reads the next slice of the 4 GB buffer, so nothing it reads is
    // still in the 48 MB system-level cache from the run before. every cell is a DRAM number.
    std::uint64_t run_count = 0;
    const auto encode_for = [&](const Kernel &k, Pass p) -> qwen4::Encode {
        const std::uint64_t n16 = p.bytes / 16;
        const std::uint64_t slices = kMaxBytes / p.bytes;
        const NS::UInteger tg =
            std::min<NS::UInteger>(k.pso->maxTotalThreadsPerThreadgroup(), 1024);
        return [=, &run_count](MTL::ComputeCommandEncoder *enc) {
            const std::uint64_t offset = (run_count++ % slices) * p.bytes;
            enc->setComputePipelineState(k.pso);
            enc->setBuffer(src, offset, 0);
            enc->setBuffer(out, 0, 1);
            enc->setBytes(&n16, sizeof(n16), 2);
            enc->dispatchThreads(MTL::Size(p.threads, 1, 1), MTL::Size(tg, 1, 1));
        };
    };

    // Check each kernel on the whole buffer: GPU fold vs CPU fold.
    const std::uint32_t cpu = cpu_xor(bytes, kMaxBytes);
    const auto *words = static_cast<const std::uint32_t *>(out->contents());
    for (const Kernel &k : kernels) {
        const Pass check{kMaxBytes, 1U << 18U};
        if (qwen4::run(queue, encode_for(k, check)) < 0) {
            return 1;
        }
        std::uint32_t gpu = 0;
        for (std::uint32_t i = 0; i < check.threads; ++i) {
            gpu ^= words[i];
        }
        if (gpu != cpu) {
            std::fprintf(stderr, "%s: xor check failed, gpu %08x, cpu %08x\n", k.name, gpu, cpu);
            return 1;
        }
    }
    std::printf("check: both kernels read every byte (xor %08x)\n", cpu);

    const std::vector<std::uint64_t> sizes = {16 * kMB, 64 * kMB, 256 * kMB, 1024 * kMB, kMaxBytes};
    const std::vector<std::uint32_t> grids = {1U << 14U, 1U << 16U, 1U << 18U, kMaxThreads};

    Best best;
    for (const Kernel &k : kernels) {
        std::printf("\n%s, GB/s, median of 20\n%10s", k.name, "size");
        for (const std::uint32_t g : grids) {
            std::printf("%9uK thr", g >> 10U);
        }
        std::printf("\n");
        for (const std::uint64_t size : sizes) {
            std::printf("%7.0f MB", static_cast<double>(size) / static_cast<double>(kMB));
            for (const std::uint32_t g : grids) {
                const Pass p{size, g};
                const auto t = qwen4::time_runs(queue, encode_for(k, p));
                if (!t) {
                    return 1;
                }
                const double gbs = static_cast<double>(size) / 1e9 / (t->gpu_median_ms / 1e3);
                std::printf("%13.1f", gbs);
                if (gbs > best.gbs) {
                    best = {gbs, k.name, p};
                }
            }
            std::printf("\n");
        }
    }

    std::printf("\nbest read: %.1f GB/s = %.0f%% of %.0f GB/s (%s, %.0f MB, %uK threads)\n",
                best.gbs, 100.0 * best.gbs / kSpecGBs, kSpecGBs, best.kernel,
                static_cast<double>(best.pass.bytes) / static_cast<double>(kMB),
                best.pass.threads >> 10U);
    std::printf("decode ceiling at 3.27 GB per token: %.0f tok/s\n",
                best.gbs * 1e9 / kBytesPerToken);

    out->release();
    src->release();
    queue->release();
    for (const Kernel &k : kernels) {
        k.pso->release();
    }
    device->release();
    pool->release();
    return 0;
}

} // namespace

// note(johnkimec): std::vector and std::function can throw, and main must not.
int main() {
    try {
        return run_bandwidth();
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "%s\n", ex.what());
        return 1;
    }
}
