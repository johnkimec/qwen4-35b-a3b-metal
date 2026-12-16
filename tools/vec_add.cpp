// Sanity/functional check for the whole Metal host. Flow on the simplest kernel c = a + b.
// Compiles the kernel, runs it on 16M floats, checks every element against the CPU,
// then times it (warmup, then the median of 20 runs).

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string read_file(const std::string &path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Error paths just exit
int die(const char *what, const NS::Error *err) {
    std::fprintf(stderr, "%s%s%s\n", what, err != nullptr ? ": " : "",
                 err != nullptr ? err->localizedDescription()->utf8String() : "");
    return 1;
}

NS::String *ns(const char *s) { return NS::String::string(s, NS::UTF8StringEncoding); }

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 == 1 ? v[n / 2] : 0.5 * (v[(n / 2) - 1] + v[n / 2]);
}

} // namespace

int main() {
    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();

    MTL::Device *device = MTL::CreateSystemDefaultDevice();
    if (device == nullptr) {
        return die("no Metal device", nullptr);
    }
    std::printf("device: %s\n", device->name()->utf8String());

    const std::string path = std::string(QWEN4_KERNEL_DIR) + "/vec_add.metal";
    const std::string source = read_file(path);
    if (source.empty()) {
        return die(("cannot read " + path).c_str(), nullptr);
    }

    NS::Error *err = nullptr;
    MTL::Library *lib = device->newLibrary(ns(source.c_str()), nullptr, &err);
    if (lib == nullptr) {
        return die("compiling vec_add.metal", err);
    }
    MTL::Function *fn = lib->newFunction(ns("vec_add"));
    if (fn == nullptr) {
        return die("no function vec_add in the library", nullptr);
    }
    MTL::ComputePipelineState *pso = device->newComputePipelineState(fn, &err);
    if (pso == nullptr) {
        return die("building the vec_add pipeline", err);
    }
    MTL::CommandQueue *queue = device->newCommandQueue();

    // CPU and GPU use the same memory, so the CPU fills and checks the buffers
    // through contents() and nothing is copied.
    const std::uint32_t n = 1U << 24U; // 16M floats, 64 MB per buffer
    const std::size_t bytes = std::size_t{n} * sizeof(float);
    MTL::Buffer *a = device->newBuffer(bytes, MTL::ResourceStorageModeShared);
    MTL::Buffer *b = device->newBuffer(bytes, MTL::ResourceStorageModeShared);
    MTL::Buffer *c = device->newBuffer(bytes, MTL::ResourceStorageModeShared);
    if (a == nullptr || b == nullptr || c == nullptr) {
        return die("newBuffer failed", nullptr);
    }
    auto *pa = static_cast<float *>(a->contents());
    auto *pb = static_cast<float *>(b->contents());
    auto *pc = static_cast<float *>(c->contents());
    for (std::uint32_t i = 0; i < n; ++i) {
        pa[i] = static_cast<float>(i % 1000U) * 0.25F;
        pb[i] = 1.0F / static_cast<float>(1U + (i % 7U));
        pc[i] = -1.0F;
    }

    // One run = one command buffer (encode, commit, wait). Returns its GPU time in ms
    // (GPUEndTime - GPUStartTime) or -1 if it failed.
    // commandBuffer() and computeCommandEncoder() are autoreleased, so each run gets its own
    // pool. Without it, they pile up until the outer pool is released.
    const NS::UInteger tg = pso->maxTotalThreadsPerThreadgroup();
    const auto run = [&]() {
        NS::AutoreleasePool *run_pool = NS::AutoreleasePool::alloc()->init();
        MTL::CommandBuffer *cb = queue->commandBuffer();
        MTL::ComputeCommandEncoder *enc = cb->computeCommandEncoder();
        enc->setComputePipelineState(pso);
        enc->setBuffer(a, 0, 0);
        enc->setBuffer(b, 0, 1);
        enc->setBuffer(c, 0, 2);
        enc->setBytes(&n, sizeof(n), 3);
        enc->dispatchThreads(MTL::Size(n, 1, 1), MTL::Size(tg, 1, 1)); // n threads, tg per group
        enc->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
        const bool ok = cb->status() == MTL::CommandBufferStatusCompleted;
        const double ms = (cb->GPUEndTime() - cb->GPUStartTime()) * 1e3;
        run_pool->release();
        return ok ? ms : -1.0;
    };

    // Check one float add rounds the same way on CPU and GPU. Compare exactly.
    if (run() < 0) {
        return die("command buffer failed", nullptr);
    }
    std::uint32_t bad = 0;
    for (std::uint32_t i = 0; i < n; ++i) {
        if (pc[i] != pa[i] + pb[i]) {
            if (bad < 5) {
                std::printf("mismatch at %u: gpu %f, cpu %f\n", i, static_cast<double>(pc[i]),
                            static_cast<double>(pa[i] + pb[i]));
            }
            ++bad;
        }
    }
    if (bad != 0) {
        return die((std::to_string(bad) + " of " + std::to_string(n) + " wrong").c_str(), nullptr);
    }
    std::printf("check: all %u elements match\n", n);

    // Discard warm up runs then take the median of 20.
    // Host time is the full round trip (encode + commit + wait). The gap to GPU time is the
    // per-submit overhead.
    constexpr int kWarmup = 3;
    constexpr int kIters = 20;
    std::vector<double> gpu_ms;
    std::vector<double> host_ms;
    for (int i = 0; i < kWarmup + kIters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const double g = run();
        const std::chrono::duration<double, std::milli> host =
            std::chrono::steady_clock::now() - t0;
        if (g < 0) {
            return die("command buffer failed", nullptr);
        }
        if (i >= kWarmup) {
            gpu_ms.push_back(g);
            host_ms.push_back(host.count());
        }
    }
    const double gpu = median(gpu_ms);
    const double gb = 3.0 * static_cast<double>(bytes) / 1e9; // read a, read b, write c
    std::printf("gpu:  median %.3f ms (min %.3f, max %.3f) -> %.1f GB/s\n", gpu,
                *std::min_element(gpu_ms.begin(), gpu_ms.end()),
                *std::max_element(gpu_ms.begin(), gpu_ms.end()), gb / (gpu / 1e3));
    std::printf("host: median %.3f ms (encode + commit + wait)\n", median(host_ms));

    c->release();
    b->release();
    a->release();
    queue->release();
    pso->release();
    fn->release();
    lib->release();
    device->release();
    pool->release();
    return 0;
}