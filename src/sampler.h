// Draws the next token from the logits, with a temperature and top-p.
#pragma once

#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace qwen4 {

struct Sampling {
    float temperature = 1; // more than 0. At 0 the most likely token needs no Sampler
    float top_p = 1;       // only the likeliest tokens that have this much probability together
    std::uint32_t seed = 0;
};

// The same choice as llama.cpp's samplers top_p, temp and dist in this order, which is its default
// (llama_sampler_top_p_apply, llama_sampler_temp_impl and llama_sampler_dist_apply in
// src/llama-sampler.cpp). So top-p looks at the probabilities before the temperature changes them.
// With the same seed and logits the tokens are the same too.
class Sampler {
  public:
    explicit Sampler(const Sampling &sampling);

    std::uint32_t pick(std::span<const float> logits);

  private:
    struct Choice {
        std::uint32_t id;
        float logit;
        float p; // not divided by the sum
    };
    void keep_all(std::span<const float> logits);
    void keep_top_p(std::span<const float> logits, float largest);

    Sampling sampling_;
    std::mt19937 rng_;
    std::vector<float> p_; // of every token, not divided by the sum
    std::vector<Choice> kept_;
};

} // namespace qwen4
