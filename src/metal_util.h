// Shared Metal host code for the tools: compiling a kernel, running one command buffer,
// timing runs.
#pragma once

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>

namespace qwen4 {

// Prints "what: <error description>" to stderr and returns 1, so `return die(...)` ends main.
// note(johnkimec): error paths just exit. the OS frees everything, so they release nothing.
int die(const char *what, const NS::Error *err = nullptr);

// An NS::String from a C string. Autoreleased: needs a pool around it.
NS::String *ns(const char *s);

// Which buffer indices a kernel reads and which it writes, one bit each.
struct Access {
    std::uint32_t reads = 0;
    std::uint32_t writes = 0;
};

// Reads src/kernels/<file>, compiles it, and builds the pipeline for the kernel function `kernel`.
// Returns nullptr after printing why. The caller owns the pipeline: release() it.
// access, if given, gets the buffers the kernel reads and writes.
MTL::ComputePipelineState *make_pipeline(MTL::Device *device, const std::string &file,
                                         const std::string &kernel, Access *access = nullptr);

// Wraps memory the caller owns (an mmap) in a shared Metal buffer, without copying it.
// `ptr` must be page-aligned and `bytes` whole pages. The memory must outlive the buffer.
// nullptr if Metal refuses (for example when `bytes` is over maxBufferLength). The caller owns
// the buffer and must release() it before unmapping.
MTL::Buffer *new_no_copy_buffer(MTL::Device *device, const void *ptr, std::uint64_t bytes);

// Asks for all buffers to stay mapped for the GPU and returns once they are. Without it the first
// command buffer that uses a buffer waits for that. nullptr after printing why. The caller owns the
// set, adds it to its queue, and must call endResidency() and release() before the buffers go.
MTL::ResidencySet *make_resident(MTL::Device *device, std::span<MTL::Buffer *const> buffers);

// Fills one compute pass: set the pipeline, buffers and bytes, and dispatch.
using Encode = std::function<void(MTL::ComputeCommandEncoder *)>;

// One run = one command buffer (encode, commit, wait). Returns its GPU time in ms
// (GPUEndTime - GPUStartTime) or -1 if it failed.
double run(MTL::CommandQueue *queue, const Encode &encode);

struct TimingOpts {
    int warmup = 3; // first runs pay one-time costs, so they are not counted
    int iters = 20;
};

struct Timing {
    double gpu_median_ms = 0;
    double gpu_min_ms = 0;
    double gpu_max_ms = 0;
    double host_median_ms = 0; // full round trip: encode + commit + wait
};

// Discard warm up runs then take the median of `iters`. Host time is the full round trip
// (encode + commit + wait). The gap to GPU time is the per-submit overhead.
// nullopt (after printing) if a run failed.
std::optional<Timing> time_runs(MTL::CommandQueue *queue, const Encode &encode,
                                const TimingOpts &opts = {});

} // namespace qwen4
