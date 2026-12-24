#include "sampler.h"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>

namespace qwen4 {

Sampling recommended_sampling(const gguf::File &f) {
    const auto number = [&f](const char *key) {
        return static_cast<float>(f.get_float(key).value_or(1));
    };
    return {
        .temperature = number("general.sampling.temp"),
        .top_k = static_cast<std::uint32_t>(f.get_uint("general.sampling.top_k").value_or(0)),
        .top_p = number("general.sampling.top_p"),
        .seed = std::random_device{}(),
    };
}

Sampler::Sampler(const Sampling &sampling) : sampling_(sampling), rng_(sampling.seed) {
    if (!(sampling.temperature > 0) || !(sampling.top_p > 0)) {
        throw std::invalid_argument("the temperature and top-p have to be more than 0");
    }
}

void Sampler::keep_all(std::span<const float> logits) {
    kept_.clear();
    for (std::size_t i = 0; i < logits.size(); ++i) {
        kept_.push_back({static_cast<std::uint32_t>(i), logits[i], 0});
    }
}

// The top_k likeliest tokens, falling.
// note(johnkimec): llama.cpp runs partial_sort over all 248320 tokens. a token that is not above
// the top_k best before it changes nothing there, so it is left out here, a block of 512 at a time
// by the block's largest logit. what partial_sort then gives is the same, equal logits included.
void Sampler::keep_top_k(std::span<const float> logits) {
    constexpr std::size_t kBlock = 512;
    const std::size_t k = std::min<std::size_t>(sampling_.top_k, logits.size());
    best_.assign(logits.begin(), logits.begin() + static_cast<std::ptrdiff_t>(k));
    std::ranges::make_heap(best_, std::ranges::greater{});
    kept_.clear();
    const auto keep = [&](std::size_t i) {
        kept_.push_back({static_cast<std::uint32_t>(i), logits[i], 0});
    };
    for (std::size_t i = 0; i < k; ++i) {
        keep(i);
    }
    for (std::size_t first = k; first < logits.size(); first += kBlock) {
        const auto block = logits.subspan(first, std::min(kBlock, logits.size() - first));
        float largest = 0;
        vDSP_maxv(block.data(), 1, &largest, block.size());
        if (largest <= best_.front()) {
            continue;
        }
        for (std::size_t i = 0; i < block.size(); ++i) {
            if (block[i] > best_.front()) {
                keep(first + i);
                std::ranges::pop_heap(best_, std::ranges::greater{});
                best_.back() = block[i];
                std::ranges::push_heap(best_, std::ranges::greater{});
            }
        }
    }
    std::ranges::partial_sort(kept_, kept_.begin() + static_cast<std::ptrdiff_t>(k),
                              std::ranges::greater{}, &Choice::logit);
    kept_.resize(k);
}

// Of the tokens in kept_, which are falling, only the first ones that have top_p together.
void Sampler::cut_top_p(float largest) {
    // note(johnkimec): fp32 sums in this order, as in keep_top_p.
    float sum = 0;
    for (Choice &c : kept_) {
        c.p = std::exp(c.logit - largest);
        sum += c.p;
    }
    float so_far = 0;
    for (std::size_t i = 0; i < kept_.size(); ++i) {
        so_far += kept_[i].p / sum;
        if (so_far >= sampling_.top_p) {
            kept_.resize(i + 1);
            return;
        }
    }
}

// The likeliest tokens of all, falling, the first ones that have top_p together.
void Sampler::keep_top_p(std::span<const float> logits, float largest) {
    p_.resize(logits.size());
    const float minus_largest = -largest;
    vDSP_vsadd(logits.data(), 1, &minus_largest, p_.data(), 1, logits.size());
    const auto n = static_cast<int>(logits.size());
    vvexpf(p_.data(), p_.data(), &n);
    // note(johnkimec): both sums in fp32 and in this order, as llama.cpp adds them. over 248320
    // small numbers that is up to 0.1% off, which moves the cut from 401 tokens to 372 in one test
    // case.
    const float sum = std::accumulate(p_.begin(), p_.end(), 0.0F);
    // note(johnkimec): sorting all 248320 tokens takes far longer than the rest. nearly always a
    // few likely ones are enough, so only those above a floor are sorted, and the floor goes down
    // until they are.
    for (float floor = 1e-3F;; floor *= 1e-3F) {
        if (floor < 1e-12F) {
            floor = 0;
        }
        kept_.clear();
        for (std::size_t i = 0; i < p_.size(); ++i) {
            if (p_[i] >= floor) {
                kept_.push_back({static_cast<std::uint32_t>(i), logits[i], p_[i]});
            }
        }
        std::ranges::stable_sort(kept_, std::ranges::greater{}, &Choice::logit);
        float so_far = 0;
        for (std::size_t i = 0; i < kept_.size(); ++i) {
            so_far += kept_[i].p / sum;
            if (so_far >= sampling_.top_p) {
                kept_.resize(i + 1);
                return;
            }
        }
        if (floor == 0) {
            return;
        }
    }
}

std::uint32_t Sampler::pick(std::span<const float> logits) {
    float largest = 0;
    vDSP_maxv(logits.data(), 1, &largest, logits.size());
    if (sampling_.top_k > 0) {
        keep_top_k(logits);
        if (sampling_.top_p < 1) {
            cut_top_p(largest);
        }
    } else if (sampling_.top_p < 1) {
        keep_top_p(logits, largest);
    } else {
        keep_all(logits);
    }
    double sum = 0;
    for (Choice &c : kept_) {
        c.p = std::exp((c.logit / sampling_.temperature) - (largest / sampling_.temperature));
        sum += c.p;
    }
    const double drawn = sum * std::uniform_real_distribution<double>(0, 1)(rng_);
    double so_far = 0;
    for (const Choice &c : kept_) {
        so_far += c.p;
        if (so_far >= drawn) {
            return c.id;
        }
    }
    return kept_.back().id;
}

} // namespace qwen4
