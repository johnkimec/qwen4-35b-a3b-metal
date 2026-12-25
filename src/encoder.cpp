#include "encoder.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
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

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): the order of Metal's own call
void Encoder::setBuffer(const MTL::Buffer *b, NS::UInteger offset, NS::UInteger index) {
    Arg &arg = now_.args.at(index);
    arg.buffer = b;
    arg.offset = offset;
    arg.length = 0;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): the order of Metal's own call
void Encoder::setBytes(const void *bytes, NS::UInteger length, NS::UInteger index) {
    Arg &arg = now_.args.at(index);
    if (length > arg.bytes.size()) {
        throw std::runtime_error("args struct over 64 bytes");
    }
    std::memcpy(arg.bytes.data(), bytes, length);
    arg.length = length;
}

void Encoder::add(MTL::Size size, MTL::Size per_group, bool threads) {
    const Access access = access_.at(now_.pso);
    now_.used = access.reads | access.writes;
    now_.size = size;
    now_.per_group = per_group;
    now_.threads = threads;
    now_.group = group_;
    if (at_) {
        Dispatch &old = dispatches_.at((*at_)++);
        if (old.pso != now_.pso) {
            throw std::logic_error("rewrite() with another kernel");
        }
        old = now_;
        return;
    }

    const auto each_buffer = [&](const auto &f) {
        for (std::size_t i = 0; i < kMaxIndex; ++i) {
            const Arg &arg = now_.args.at(i);
            if ((now_.used >> i & 1U) != 0 && arg.length == 0) {
                f(free_[arg.buffer], (access.writes >> i & 1U) != 0);
            }
        }
    };
    std::size_t batch = split_batch_;
    each_buffer([&](const Free &b, bool writes) {
        batch = std::max(batch, writes ? std::max(b.read, b.write) : b.read);
    });
    each_buffer([&](Free &b, bool writes) {
        // A write holds back every later use, a read only later writes.
        b.write = std::max(b.write, batch + 1);
        if (writes) {
            b.read = batch + 1;
        }
    });
    if (batch >= batches_.size()) {
        batches_.resize(batch + 1);
    }
    batches_[batch].push_back(dispatches_.size());
    dispatches_.push_back(now_);
}

void Encoder::dispatchThreads(MTL::Size threads, MTL::Size per_group) {
    add(threads, per_group, true);
}

void Encoder::dispatchThreadgroups(MTL::Size groups, MTL::Size per_group) {
    add(groups, per_group, false);
}

void Encoder::emit(MTL::ComputeCommandEncoder *enc, const Dispatch &d) {
    enc->setComputePipelineState(d.pso);
    for (std::size_t i = 0; i < kMaxIndex; ++i) {
        const Arg &arg = d.args.at(i);
        if ((d.used >> i & 1U) == 0) {
            continue;
        }
        if (arg.length > 0) {
            enc->setBytes(arg.bytes.data(), arg.length, i);
        } else {
            enc->setBuffer(arg.buffer, arg.offset, i);
        }
    }
    if (d.threads) {
        enc->dispatchThreads(d.size, d.per_group);
    } else {
        enc->dispatchThreadgroups(d.size, d.per_group);
    }
}

void Encoder::encode(MTL::CommandBuffer *cb, Profile *profile, Part part) const {
    // The first of what part covers and the one after the last, of a list that split() cuts at cut.
    const auto range = [part](std::size_t cut, std::size_t size) {
        return std::pair{part == Part::kFromSplit ? cut : 0,
                         part == Part::kBeforeSplit ? cut : size};
    };
    if (profile == nullptr) {
        auto *enc = cb->computeCommandEncoder(MTL::DispatchTypeConcurrent);
        const auto [first, end] = range(split_batch_, batches_.size());
        for (std::size_t i = first; i < end; ++i) {
            if (i > first) {
                enc->memoryBarrier(MTL::BarrierScopeBuffers);
            }
            for (const std::size_t d : batches_[i]) {
                emit(enc, dispatches_[d]);
            }
        }
        enc->endEncoding();
        return;
    }
    MTL::ComputeCommandEncoder *enc = nullptr;
    std::string open_key; // what the open encoder is timed as
    const auto [first, end] = range(split_dispatch_, dispatches_.size());
    for (std::size_t i = first; i < end; ++i) {
        const Dispatch &d = dispatches_[i];
        std::string key = d.group;
        if (profile->by_kernel_) {
            key += " / " + profile->names_[d.pso] + " " + std::to_string(d.size.width) + "x" +
                   std::to_string(d.size.height);
        }
        if (enc == nullptr || profile->by_kernel_ || key != open_key) {
            if (enc != nullptr) {
                enc->endEncoding();
            }
            enc = cb->computeCommandEncoder(profile->pass(key));
            open_key = std::move(key);
        }
        emit(enc, d);
    }
    if (enc != nullptr) {
        enc->endEncoding();
    }
}

MTL::CommandBuffer *encode_pass(MTL::CommandQueue *queue, const Encoder &enc, Profile *profile,
                                Part part, const MTL::SharedEvent *wait, std::uint64_t value) {
    // note(johnkimec): the command buffer and the encoders are autoreleased, so a pool per pass.
    // retain() keeps the command buffer past it.
    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    MTL::CommandBuffer *cb = queue->commandBuffer()->retain();
    if (wait != nullptr) {
        cb->encodeWait(wait, value);
    }
    enc.encode(cb, profile, part);
    pool->release();
    return cb;
}

double finish_pass(MTL::CommandBuffer *cb, Profile *profile) {
    cb->waitUntilCompleted();
    const bool ok = cb->status() == MTL::CommandBufferStatusCompleted;
    if (!ok) {
        die("command buffer failed", cb->error());
    }
    const double ms = (cb->GPUEndTime() - cb->GPUStartTime()) * 1e3;
    if (ok && profile != nullptr) {
        profile->collect(ms);
    }
    cb->release();
    return ok ? ms : -1.0;
}

double run_pass(MTL::CommandBuffer *cb, const std::function<void()> &while_running,
                Profile *profile) {
    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    cb->commit();
    while_running();
    const double ms = finish_pass(cb, profile);
    pool->release();
    return ms;
}

} // namespace qwen4
