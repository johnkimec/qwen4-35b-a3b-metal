#include "config.h"

#include <optional>
#include <stdexcept>
#include <string>

namespace qwen4 {

Config read_config(const gguf::File &f) {
    if (f.get_string("general.architecture") != "qwen4exp" ||
        f.get_uint("qwen4exp.embedding_length") != kEmbd ||
        f.get_uint("qwen4exp.hyper_connection.count") != kStreams ||
        f.get_uint("qwen4exp.hyper_connection.low_rank") != kLowRank ||
        f.get_uint("qwen4exp.ssm.state_size") != kHeadDim ||
        f.get_uint("qwen4exp.ssm.group_count") != kKHeads ||
        f.get_uint("qwen4exp.ssm.time_step_rank") != kVHeads ||
        f.get_uint("qwen4exp.ssm.inner_size") != kInner ||
        f.get_uint("qwen4exp.ssm.conv_kernel") != kConvTaps ||
        f.get_uint("qwen4exp.expert_shared_feed_forward_length") != kShexpFf ||
        f.get_uint("qwen4exp.expert_feed_forward_length") != kExpertFf ||
        f.get_uint("qwen4exp.expert_used_count") != kExpertsUsed ||
        f.get_uint("qwen4exp.attention.head_count") != kQHeads ||
        f.get_uint("qwen4exp.attention.head_count_kv") != kKvHeads ||
        f.get_uint("qwen4exp.attention.key_length") != kAttnDim ||
        f.get_uint("qwen4exp.attention.value_length") != kAttnDim ||
        f.get_uint("qwen4exp.rope.dimension_count") != kRopeDims ||
        f.get_uint("qwen4exp.attention.indexer.head_count") != kIdxHeads ||
        f.get_uint("qwen4exp.attention.indexer.key_length") != kIdxDim ||
        f.get_uint("qwen4exp.attention.indexer.top_k") != kIdxTopK ||
        f.get_uint("qwen4exp.ple.ngram_size") != kPleNgram ||
        f.get_uint("qwen4exp.ple.heads_per_ngram") != kPlePerNgram ||
        f.get_uint("qwen4exp.ple.conv_kernel") != kPleTaps ||
        f.get_uint("qwen4exp.embedding_length_per_layer_input") != kPleHeadDim) {
        throw std::runtime_error("not a qwen4exp model with the expected widths");
    }
    if (f.get_uints("qwen4exp.ple.layers") != std::vector<std::uint64_t>{kPleLayer}) {
        throw std::runtime_error("qwen4exp.ple.layers is not [1]");
    }
    const auto n_layers = f.get_uint("qwen4exp.block_count");
    const auto n_experts = f.get_uint("qwen4exp.expert_count");
    const auto recurrent = f.get_bools("qwen4exp.attention.recurrent_layers");
    const auto ratios = f.get_uints("qwen4exp.attention.compress_ratios");
    if (!n_layers || *n_layers <= kPleLayer || !recurrent || recurrent->size() != *n_layers ||
        !ratios || ratios->size() != *n_layers) {
        throw std::runtime_error("recurrent_layers or compress_ratios is not one entry per layer");
    }
    for (std::size_t i = 0; i < *n_layers; ++i) {
        // Only a QSA layer has a block size here.
        if (ratios->at(i) != (recurrent->at(i) ? 0 : kIdxBlock)) {
            throw std::runtime_error("compress_ratios of layer " + std::to_string(i) +
                                     " is not 0 for DeltaNet or 4 for QSA");
        }
    }
    if (!n_experts || *n_experts < kExpertsUsed || *n_experts > kMaxExperts ||
        *n_experts % 4 != 0) {
        throw std::runtime_error("expert_count is not a multiple of 4 from 8 to 256");
    }
    const std::optional<double> rope_base = f.get_float("qwen4exp.rope.freq_base");
    const std::optional<double> eps = f.get_float("qwen4exp.attention.layer_norm_rms_epsilon");
    if (!rope_base || !eps) {
        throw std::runtime_error("no rope.freq_base or attention.layer_norm_rms_epsilon");
    }
    return Config{
        .recurrent = *recurrent,
        .n_experts = static_cast<std::uint32_t>(*n_experts),
        .eps = static_cast<float>(*eps),
        .freq_base = static_cast<float>(*rope_base),
    };
}

} // namespace qwen4
