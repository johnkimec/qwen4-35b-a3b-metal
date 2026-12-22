#include "encoder.h"

#include "metal_util.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace qwen4 {

namespace {
// note(johnkimec): Metal caps a sample buffer at 32 KB, which is 4096 timestamps of 8 bytes.
constexpr NS::UInteger kSamples = 4096;
} // namespace

Profile::Profile(MTL::Device *device, bool by_kernel) : device_(device), by_kernel_(by_kernel) {
    if (!device->supportsCounterSampling(MTL::CounterSamplingPointAtStageBoundary)) {
        throw std::runtime_error("this GPU has no timestamps at encoder boundaries");
    }
}

Profile::~Profile() {
    for (MTL::CounterSampleBuffer *b : samples_) {
        b->release();
    }
}

void Profile::name(const MTL::ComputePipelineState *pso, std::string kernel) {
    names_[pso] = std::move(kernel);
}

void Profile::clear() {
    rows_.clear();
    total_ms_ = 0;
    runs_ = 0;
}

MTL::ComputePassDescriptor *Profile::pass(const std::string &key) {
    const NS::UInteger sample = keys_.size() * 2;
    if (sample / kSamples == samples_.size()) {
        MTL::CounterSet *timestamps = nullptr;
        const NS::Array *sets = device_->counterSets();
        for (NS::UInteger i = 0; i < sets->count(); ++i) {
            auto *set = sets->object<MTL::CounterSet>(i);
            if (set->name()->isEqualToString(MTL::CommonCounterSetTimestamp)) {
                timestamps = set;
            }
        }
        auto *d = MTL::CounterSampleBufferDescriptor::alloc()->init();
        d->setCounterSet(timestamps);
        d->setStorageMode(MTL::StorageModeShared);
        d->setSampleCount(kSamples);
        NS::Error *err = nullptr;
        MTL::CounterSampleBuffer *b =
            timestamps == nullptr ? nullptr : device_->newCounterSampleBuffer(d, &err);
        d->release();
        if (b == nullptr) {
            throw std::runtime_error("cannot make a timestamp buffer");
        }
        samples_.push_back(b);
    }
    keys_.push_back(key);
    auto *desc = MTL::ComputePassDescriptor::computePassDescriptor();
    auto *at = desc->sampleBufferAttachments()->object(0);
    at->setSampleBuffer(samples_[sample / kSamples]);
    at->setStartOfEncoderSampleIndex(sample % kSamples);
    at->setEndOfEncoderSampleIndex((sample % kSamples) + 1);
    return desc;
}

void Profile::collect(double total_ms) {
    const std::size_t n = keys_.size() * 2;
    for (std::size_t first = 0; first < n; first += kSamples) {
        const std::size_t count = std::min<std::size_t>(kSamples, n - first);
        const NS::Data *data =
            samples_[first / kSamples]->resolveCounterRange(NS::Range::Make(0, count));
        if (data == nullptr || data->length() < count * sizeof(MTL::CounterResultTimestamp)) {
            throw std::runtime_error("cannot read the timestamps");
        }
        const auto *t = static_cast<const MTL::CounterResultTimestamp *>(data->bytes());
        for (std::size_t i = 0; i < count; i += 2) {
            Row &row = rows_[keys_[(first + i) / 2]];
            // note(johnkimec): in ns on Apple GPUs.
            row.ms += static_cast<double>(t[i + 1].timestamp - t[i].timestamp) / 1e6;
            ++row.encoders;
        }
    }
    keys_.clear();
    total_ms_ += total_ms;
    ++runs_;
}

void Profile::print() const {
    if (runs_ == 0) {
        return;
    }
    std::vector<std::pair<std::string, Row>> rows(rows_.begin(), rows_.end());
    std::ranges::sort(rows, [](const auto &a, const auto &b) { return a.second.ms > b.second.ms; });
    double sum = 0;
    for (const auto &[key, row] : rows) {
        sum += row.ms;
    }
    std::printf("%-52s %8s %6s %9s\n", "GPU time per token", "ms", "%", "encoders");
    for (const auto &[key, row] : rows) {
        std::printf("%-52s %8.3f %6.1f %9.0f\n", key.c_str(), row.ms / runs_, 100 * row.ms / sum,
                    static_cast<double>(row.encoders) / runs_);
    }
    std::printf("%-52s %8.3f\n", "sum", sum / runs_);
    std::printf("%-52s %8.3f\n", "command buffer, with the profile's encoders", total_ms_ / runs_);
}

Encoder::Encoder(MTL::CommandBuffer *cb, Profile *profile) : cb_(cb), profile_(profile) {
    if (profile_ == nullptr) {
        enc_ = cb_->computeCommandEncoder();
    }
}

void Encoder::group(const char *name) { group_ = name; }

void Encoder::setComputePipelineState(const MTL::ComputePipelineState *pso) {
    if (profile_ != nullptr) {
        pso_ = pso;
        return;
    }
    enc_->setComputePipelineState(pso);
}

void Encoder::setBuffer(const MTL::Buffer *b, NS::UInteger offset, NS::UInteger index) {
    if (profile_ != nullptr) {
        buffers_[index] = {.buffer = b, .offset = offset};
        bytes_.erase(index);
        return;
    }
    enc_->setBuffer(b, offset, index);
}

void Encoder::setBytes(const void *bytes, NS::UInteger length, NS::UInteger index) {
    if (profile_ != nullptr) {
        const auto *p = static_cast<const std::uint8_t *>(bytes);
        bytes_[index].assign(p, p + length);
        buffers_.erase(index);
        return;
    }
    enc_->setBytes(bytes, length, index);
}

void Encoder::before_dispatch(MTL::Size size) {
    if (profile_ == nullptr) {
        return;
    }
    std::string key = group_;
    if (profile_->by_kernel_) {
        key += " / " + profile_->names_[pso_] + " " + std::to_string(size.width) + "x" +
               std::to_string(size.height);
    }
    if (enc_ == nullptr || profile_->by_kernel_ || key != open_key_) {
        end();
        enc_ = cb_->computeCommandEncoder(profile_->pass(key));
        open_key_ = std::move(key);
    }
    enc_->setComputePipelineState(pso_);
    for (const auto &[index, b] : buffers_) {
        enc_->setBuffer(b.buffer, b.offset, index);
    }
    for (const auto &[index, b] : bytes_) {
        enc_->setBytes(b.data(), b.size(), index);
    }
}

void Encoder::dispatchThreads(MTL::Size threads, MTL::Size per_group) {
    before_dispatch(threads);
    enc_->dispatchThreads(threads, per_group);
}

void Encoder::dispatchThreadgroups(MTL::Size groups, MTL::Size per_group) {
    before_dispatch(groups);
    enc_->dispatchThreadgroups(groups, per_group);
}

void Encoder::end() {
    if (enc_ != nullptr) {
        enc_->endEncoding();
        enc_ = nullptr;
    }
}

double run_encoder(MTL::CommandQueue *queue, const std::function<void(Encoder &)> &encode,
                   Profile *profile) {
    // note(johnkimec): the command buffer and the encoders are autoreleased, so a pool per run.
    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    MTL::CommandBuffer *cb = queue->commandBuffer();
    Encoder enc(cb, profile);
    encode(enc);
    enc.end();
    cb->commit();
    cb->waitUntilCompleted();
    const bool ok = cb->status() == MTL::CommandBufferStatusCompleted;
    if (!ok) {
        die("command buffer failed", cb->error());
    }
    const double ms = (cb->GPUEndTime() - cb->GPUStartTime()) * 1e3;
    if (ok && profile != nullptr) {
        profile->collect(ms);
    }
    pool->release();
    return ok ? ms : -1.0;
}

} // namespace qwen4
