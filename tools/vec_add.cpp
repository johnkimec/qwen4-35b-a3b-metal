// Sanity/functional check for the whole Metal host. Flow on the simplest kernel c = a + b.
// Compiles the kernel, runs it on 16M floats, checks every element against the CPU,
// then times it (warmup, then the median of 20 runs).

#include "metal_util.h"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>

namespace {

int run() {
    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();

    MTL::Device *device = MTL::CreateSystemDefaultDevice();
    if (device == nullptr) {
        return qwen4::die("no Metal device");
    }
    std::printf("device: %s\n", device->name()->utf8String());

    MTL::ComputePipelineState *pso = qwen4::make_pipeline(device, "vec_add.metal", "vec_add");
    if (pso == nullptr) {
        return 1;
    }
    MTL::CommandQueue *queue = device->newCommandQueue();

    // note(johnkimec): CPU and GPU use the same memory, so the CPU fills and checks the
    // buffers through contents() and nothing is copied.
    const std::uint32_t n = 1U << 24U; // 16M floats, 64 MB per buffer
    const std::size_t bytes = std::size_t{n} * sizeof(float);
    MTL::Buffer *a = device->newBuffer(bytes, MTL::ResourceStorageModeShared);
    MTL::Buffer *b = device->newBuffer(bytes, MTL::ResourceStorageModeShared);
    MTL::Buffer *c = device->newBuffer(bytes, MTL::ResourceStorageModeShared);
    if (a == nullptr || b == nullptr || c == nullptr) {
        return qwen4::die("newBuffer failed");
    }
    auto *pa = static_cast<float *>(a->contents());
    auto *pb = static_cast<float *>(b->contents());
    auto *pc = static_cast<float *>(c->contents());
    for (std::uint32_t i = 0; i < n; ++i) {
        pa[i] = static_cast<float>(i % 1000U) * 0.25F;
        pb[i] = 1.0F / static_cast<float>(1U + (i % 7U));
        pc[i] = -1.0F;
    }

    const NS::UInteger tg = pso->maxTotalThreadsPerThreadgroup();
    const qwen4::Encode encode = [&](MTL::ComputeCommandEncoder *enc) {
        enc->setComputePipelineState(pso);
        enc->setBuffer(a, 0, 0);
        enc->setBuffer(b, 0, 1);
        enc->setBuffer(c, 0, 2);
        enc->setBytes(&n, sizeof(n), 3);
        enc->dispatchThreads(MTL::Size(n, 1, 1), MTL::Size(tg, 1, 1)); // n threads, tg per group
    };

    // note(johnkimec): one float add rounds the same way on CPU and GPU, so compare exactly.
    if (qwen4::run(queue, encode) < 0) {
        return 1;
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
        return qwen4::die((std::to_string(bad) + " of " + std::to_string(n) + " wrong").c_str());
    }
    std::printf("check: all %u elements match\n", n);

    const auto t = qwen4::time_runs(queue, encode);
    if (!t) {
        return 1;
    }
    const double gb = 3.0 * static_cast<double>(bytes) / 1e9; // read a, read b, write c
    std::printf("gpu:  median %.3f ms (min %.3f, max %.3f) -> %.1f GB/s\n", t->gpu_median_ms,
                t->gpu_min_ms, t->gpu_max_ms, gb / (t->gpu_median_ms / 1e3));
    std::printf("host: median %.3f ms (encode + commit + wait)\n", t->host_median_ms);

    c->release();
    b->release();
    a->release();
    queue->release();
    pso->release();
    device->release();
    pool->release();
    return 0;
}

} // namespace

// note(johnkimec): constructing the std::string arguments can throw, and main must not.
int main() {
    try {
        return run();
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "%s\n", ex.what());
        return 1;
    }
}
