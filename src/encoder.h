// The compute pass of one token, and an optional profile of it.
#pragma once

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace qwen4 {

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
    friend double run_encoder(MTL::CommandQueue *queue,
                              const std::function<void(class Encoder &)> &encode, Profile *profile);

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

// A compute command encoder with Metal's own calls. With a profile it starts a new Metal encoder
// whenever the group changes.
class Encoder {
  public:
    Encoder(MTL::CommandBuffer *cb, Profile *profile);

    // What the next dispatches belong to. name must outlive the encoder.
    void group(const char *name);

    void setComputePipelineState(const MTL::ComputePipelineState *pso);
    void setBuffer(const MTL::Buffer *b, NS::UInteger offset, NS::UInteger index);
    void setBytes(const void *bytes, NS::UInteger length, NS::UInteger index);
    void dispatchThreads(MTL::Size threads, MTL::Size per_group);
    void dispatchThreadgroups(MTL::Size groups, MTL::Size per_group);

    // Ends the pass. Nothing can be encoded after it.
    void end();

  private:
    void before_dispatch(MTL::Size size);

    struct Bound {
        const MTL::Buffer *buffer = nullptr;
        NS::UInteger offset = 0;
    };

    MTL::CommandBuffer *cb_;
    MTL::ComputeCommandEncoder *enc_ = nullptr;
    Profile *profile_;
    const char *group_ = "rest";
    std::string open_key_; // the group the open encoder is timed as
    // With a profile, what is bound, to bind it again in a new encoder.
    const MTL::ComputePipelineState *pso_ = nullptr;
    std::map<NS::UInteger, Bound> buffers_;
    std::map<NS::UInteger, std::vector<std::uint8_t>> bytes_;
};

// One command buffer (encode, commit, wait), as run() in metal_util.h, on an Encoder. Returns its
// GPU time in ms, or -1 if it failed. profile may be nullptr.
double run_encoder(MTL::CommandQueue *queue, const std::function<void(Encoder &)> &encode,
                   Profile *profile);

} // namespace qwen4
