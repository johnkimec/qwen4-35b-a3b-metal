// The compute pass of one token, and an optional profile of it.
#pragma once

#include "metal_util.h"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

// What each pipeline reads and writes, from make_pipeline.
using AccessMap = std::unordered_map<const MTL::ComputePipelineState *, Access>;

// GPU time by group of steps, added up over any number of runs.
// note(johnkimec): an M1 GPU takes timestamps only where a compute encoder starts and ends, not
// between dispatches. so each stretch of one group gets an encoder of its own in the same command
// buffer. that costs a little, so compare the sum with the time of a run without a profile.
class Profile {
  public:
    // by_kernel gives every dispatch its own encoder and splits the groups by kernel and size.
    // That adds much more overhead, so its rows only compare with each other.
    // Throws std::runtime_error if the GPU has no timestamps.
    Profile(MTL::Device *device, bool by_kernel);
    ~Profile();
    Profile(const Profile &) = delete;
    Profile &operator=(const Profile &) = delete;

    // Names a pipeline for the by_kernel rows.
    void name(const MTL::ComputePipelineState *pso, std::string kernel);

    // Drops everything measured so far.
    void clear();

    // Prints ms per run for each group, largest first, and the sum next to the command buffers'.
    void print() const;

  private:
    friend class Encoder;
    friend double finish_pass(MTL::CommandBuffer *cb, Profile *profile);

    struct Row {
        double ms = 0;
        std::uint64_t encoders = 0;
    };

    // A descriptor for one more encoder, timed as key.
    MTL::ComputePassDescriptor *pass(const std::string &key);
    // Reads the timestamps of a finished run.
    void collect(double total_ms);

    MTL::Device *device_;
    bool by_kernel_;
    std::vector<MTL::CounterSampleBuffer *> samples_;
    std::vector<std::string> keys_; // of this run's encoders, in order
    std::map<const MTL::ComputePipelineState *, std::string> names_;
    std::map<std::string, Row> rows_;
    double total_ms_ = 0;
    int runs_ = 0;
};

// What of a record to encode, all of it or one side of its split.
enum class Part : std::uint8_t { kAll, kBeforeSplit, kFromSplit };

// Records the dispatches of one token with Metal's own calls, then encodes them so that dispatches
// which do not depend on each other run at the same time. The record is kept from token to token.
// The steps and what they depend on never change, only some arguments, offsets and sizes do, and
// rewrite() replaces those.
//
// Each dispatch goes into the first batch after everything it depends on. It depends on the last
// writer of each buffer it uses, and for a buffer it writes also on the readers since then. A
// memory barrier separates the batches. llama.cpp does the same with a concurrent encoder and
// barriers (ggml-metal-device.m, ggml_metal_encoder_init and ggml_metal_encoder_memory_barrier).
// note(johnkimec): a buffer counts as a whole, whatever the offset, so two steps on different parts
// of one buffer stay in order.
class Encoder {
  public:
    explicit Encoder(const AccessMap &access) : access_(access) {}

    // What the next dispatches belong to in a profile. name must outlive the encoder.
    void group(const char *name) { group_ = name; }

    void setComputePipelineState(const MTL::ComputePipelineState *pso) { now_.pso = pso; }
    void setBuffer(const MTL::Buffer *b, NS::UInteger offset, NS::UInteger index);
    void setBytes(const void *bytes, NS::UInteger length, NS::UInteger index);
    void dispatchThreads(MTL::Size threads, MTL::Size per_group);
    void dispatchThreadgroups(MTL::Size groups, MTL::Size per_group);

    // The next dispatches run after all recorded so far, and encode() can put the two sides into
    // command buffers of their own, so that the second can wait. Once per record.
    void split() { split_batch_ = batches_.size(), split_dispatch_ = dispatches_.size(); }

    // The number of dispatches so far, the position of the next one.
    std::size_t size() const { return dispatches_.size(); }

    // The next dispatches replace the recorded ones from position first on, until end_rewrite().
    // They must be the same kernels on the same buffers, so every batch stays as it is. Throws
    // std::logic_error on another kernel.
    void rewrite(std::size_t first) { at_ = first; }
    void end_rewrite() { at_.reset(); }

    // Encodes everything recorded into cb. With a profile it keeps the recorded order, one step at
    // a time, so each group's time is its own.
    void encode(MTL::CommandBuffer *cb, Profile *profile, Part part = Part::kAll) const;

  private:
    static constexpr std::size_t kMaxIndex = 8;  // buffer indices a kernel may use
    static constexpr std::size_t kMaxBytes = 64; // the largest args struct

    // One argument, a buffer or (with length > 0) bytes.
    struct Arg {
        const MTL::Buffer *buffer = nullptr;
        NS::UInteger offset = 0;
        NS::UInteger length = 0;
        std::array<std::uint8_t, kMaxBytes> bytes{};
    };

    struct Dispatch {
        const MTL::ComputePipelineState *pso = nullptr;
        std::array<Arg, kMaxIndex> args{};
        std::uint32_t used = 0; // the indices the kernel uses, one bit each
        MTL::Size size;
        MTL::Size per_group;
        bool threads = false; // size counts threads, not threadgroups
        const char *group = nullptr;
    };

    // The first batch that may read, and the first that may write, a buffer.
    struct Free {
        std::size_t read = 0;
        std::size_t write = 0;
    };

    void add(MTL::Size size, MTL::Size per_group, bool threads);
    static void emit(MTL::ComputeCommandEncoder *enc, const Dispatch &d);

    const AccessMap &access_;
    const char *group_ = "rest";
    Dispatch now_;                  // what is bound
    std::optional<std::size_t> at_; // the next dispatch to replace
    std::vector<Dispatch> dispatches_;
    std::vector<std::vector<std::size_t>> batches_; // indices into dispatches_
    std::size_t split_batch_ = 0; // the first batch and the first dispatch after split()
    std::size_t split_dispatch_ = 0;
    std::unordered_map<const MTL::Buffer *, Free> free_;
};

// A command buffer with everything enc holds, ready for run_pass. The caller owns it until then.
// profile may be nullptr. With wait, the GPU does not start it before wait has reached value.
MTL::CommandBuffer *encode_pass(MTL::CommandQueue *queue, const Encoder &enc, Profile *profile,
                                Part part = Part::kAll, const MTL::SharedEvent *wait = nullptr,
                                std::uint64_t value = 0);

// Waits for a committed cb and releases it. Returns its GPU time in ms, or -1 if it failed.
double finish_pass(MTL::CommandBuffer *cb, Profile *profile);

// Commits cb, calls while_running on the CPU, then finish_pass.
double run_pass(MTL::CommandBuffer *cb, const std::function<void()> &while_running,
                Profile *profile);

} // namespace qwen4
