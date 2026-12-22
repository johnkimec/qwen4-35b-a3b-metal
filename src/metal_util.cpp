#include "metal_util.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>

namespace qwen4 {

namespace {

std::string read_file(const std::string &path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 == 1 ? v[n / 2] : 0.5 * (v[(n / 2) - 1] + v[n / 2]);
}

} // namespace

int die(const char *what, const NS::Error *err) {
    std::fprintf(stderr, "%s%s%s\n", what, err != nullptr ? ": " : "",
                 err != nullptr ? err->localizedDescription()->utf8String() : "");
    return 1;
}

NS::String *ns(const char *s) { return NS::String::string(s, NS::UTF8StringEncoding); }

MTL::ComputePipelineState *make_pipeline(MTL::Device *device, const std::string &file,
                                         const std::string &kernel, Access *access) {
    // note(johnkimec): QWEN4_KERNEL_DIR comes from CMake: src/kernels. read at runtime, so
    // editing a .metal file needs no rebuild.
    const std::string path = std::string(QWEN4_KERNEL_DIR) + "/" + file;
    const std::string source = read_file(path);
    if (source.empty()) {
        die(("cannot read " + path).c_str());
        return nullptr;
    }

    // Metal source -> library (compiled now) -> function -> pipeline.
    NS::Error *err = nullptr;
    MTL::Library *lib = device->newLibrary(ns(source.c_str()), nullptr, &err);
    if (lib == nullptr) {
        die(("compiling " + file).c_str(), err);
        return nullptr;
    }
    MTL::Function *fn = lib->newFunction(ns(kernel.c_str()));
    if (fn == nullptr) {
        die(("no kernel " + kernel + " in " + file).c_str());
        lib->release();
        return nullptr;
    }
    MTL::AutoreleasedComputePipelineReflection reflection = nullptr;
    MTL::ComputePipelineState *pso =
        device->newComputePipelineState(fn, MTL::PipelineOptionBindingInfo, &reflection, &err);
    if (pso == nullptr) {
        die(("building the " + kernel + " pipeline").c_str(), err);
    }
    if (pso != nullptr && access != nullptr) {
        // note(johnkimec): Metal reads this off the compiled kernel. a `device const` pointer is
        // read only, any other device pointer counts as read and written.
        const NS::Array *bindings = reflection->bindings();
        for (NS::UInteger i = 0; i < bindings->count(); ++i) {
            const auto *b = bindings->object<MTL::Binding>(i);
            if (b->type() != MTL::BindingTypeBuffer || !b->isUsed()) {
                continue;
            }
            const std::uint32_t bit = 1U << b->index();
            access->reads |= bit;
            if (b->access() != MTL::BindingAccessReadOnly) {
                access->writes |= bit;
            }
        }
    }
    // note(johnkimec): the pipeline keeps what it needs, so the library and function can go.
    fn->release();
    lib->release();
    return pso;
}

MTL::Buffer *new_no_copy_buffer(MTL::Device *device, const void *ptr, std::uint64_t bytes) {
    // note(johnkimec): the 4-argument newBuffer is newBufferWithBytesNoCopy. the 3-argument one
    // (pointer, length, options) is newBufferWithBytes, which copies. no deallocator, since
    // the mapping's owner unmaps it.
    return device->newBuffer(ptr, bytes, MTL::ResourceStorageModeShared, nullptr);
}

MTL::ResidencySet *make_resident(MTL::Device *device, std::span<MTL::Buffer *const> buffers) {
    auto *desc = MTL::ResidencySetDescriptor::alloc()->init();
    desc->setInitialCapacity(buffers.size());
    NS::Error *err = nullptr;
    MTL::ResidencySet *set = device->newResidencySet(desc, &err);
    desc->release();
    if (set == nullptr) {
        die("cannot make a residency set", err);
        return nullptr;
    }
    for (const MTL::Buffer *b : buffers) {
        set->addAllocation(b);
    }
    set->commit();
    set->requestResidency();
    return set;
}

double run(MTL::CommandQueue *queue, const Encode &encode) {
    // note(johnkimec): commandBuffer() and computeCommandEncoder() are autoreleased, so each
    // run gets its own pool. without it they pile up across runs.
    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    MTL::CommandBuffer *cb = queue->commandBuffer();
    MTL::ComputeCommandEncoder *enc = cb->computeCommandEncoder();
    encode(enc);
    enc->endEncoding();
    cb->commit();
    cb->waitUntilCompleted();
    const bool ok = cb->status() == MTL::CommandBufferStatusCompleted;
    if (!ok) {
        die("command buffer failed", cb->error());
    }
    const double ms = (cb->GPUEndTime() - cb->GPUStartTime()) * 1e3;
    pool->release();
    return ok ? ms : -1.0;
}

std::optional<Timing> time_runs(MTL::CommandQueue *queue, const Encode &encode,
                                const TimingOpts &opts) {
    std::vector<double> gpu_ms;
    std::vector<double> host_ms;
    for (int i = 0; i < opts.warmup + opts.iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const double g = run(queue, encode);
        const std::chrono::duration<double, std::milli> host =
            std::chrono::steady_clock::now() - t0;
        if (g < 0) {
            return std::nullopt;
        }
        if (i >= opts.warmup) {
            gpu_ms.push_back(g);
            host_ms.push_back(host.count());
        }
    }
    if (gpu_ms.empty()) {
        return std::nullopt;
    }
    return Timing{median(gpu_ms), *std::min_element(gpu_ms.begin(), gpu_ms.end()),
                  *std::max_element(gpu_ms.begin(), gpu_ms.end()), median(host_ms)};
}

} // namespace qwen4
