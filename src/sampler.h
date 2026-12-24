// Draws the next token from the logits, with a temperature, top-k and top-p.
#pragma once

#include "gguf.h"

#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace qwen4 {

struct Sampling {
    float temperature = 1;   // more than 0. At 0 the most likely token needs no Sampler
    std::uint32_t top_k = 0; // only this many of the likeliest tokens, 0 for all
    float top_p = 1;         // of those only the likeliest that have this much probability together
    std::uint32_t seed = 0;
};

// What the GGUF recommends, with a new seed each time. The keys are the ones that
// common_init_sampler_from_model in llama.cpp's common/common.cpp reads.
Sampling recommended_sampling(const gguf::File &f);

// The same choice as llama.cpp's samplers top_k, top_p, temp and dist in this order, which is its
// default (llama_sampler_top_k_impl, llama_sampler_top_p_apply, llama_sampler_temp_impl and
// llama_sampler_dist_apply in src/llama-sampler.cpp). So top-p looks at the probabilities of the
// top_k tokens alone, before the temperature changes them. With the same seed and logits the tokens
// are the same too.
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
    void keep_top_k(std::span<const float> logits);
    void cut_top_p(float largest);
    void keep_top_p(std::span<const float> logits, float largest);

    Sampling sampling_;
    std::mt19937 rng_;
    std::vector<float> p_; // of every token, not divided by the sum
    std::vector<Choice> kept_;
    std::vector<float> best_; // the top_k largest logits so far, a heap with the least in front
};

} // namespace qwen4
