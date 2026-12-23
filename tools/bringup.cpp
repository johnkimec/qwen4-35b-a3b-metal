// bringup: runs the engine (src/engine.h) on a reference's prompt. Compares its greedy tokens with
// llama.cpp's, and can dump every tensor it computes for reference/compare_dump.py.
//
//   build/release/bin/bringup models/tiny/tiny-Q4_K_M.gguf refs/tiny-metal out/tiny
//   uv run python reference/compare_dump.py out/tiny refs/tiny-metal
//   build/release/bin/bringup model.gguf refs_dir out_dir --generate
//   build/release/bin/bringup model.gguf refs_dir out_dir --ref-f16-inputs
// make tiny-check runs the last two on the tiny model, make real-check the real model.
//   build/release/bin/bringup model.gguf refs_dir out_dir --generate --profile
//
// Feeds the same input tokens as the reference (the prompt, then the generated tokens, from
// refs/tiny-metal/manifest.json), one per step. With --generate only the prompt is fed, then the
// engine's own greedy tokens, which must equal the reference's. The prompt is then read in batches,
// which dump no tensors but the logits after the prompt. --no-batch reads it one token at a time.
// --length is the most tokens the engine makes room for. With --follow the reference's tokens are
// fed after the prompt too, so every step can be compared, also after one where the engine picks
// another. Such a run succeeds with other tokens too, reference/compare_blocks.py judges them.
//
// The QSA layer rounds six tensors to f16, as the reference does. With --ref-f16-inputs the
// reference's own values are rounded instead of the engine's, so an input error of 1e-6 cannot
// become a different f16 value. The engine's six are still dumped.
//
// Runs the tiny model (4 layers, 16 experts) or the real one (40 layers, 256 experts, 3 shards,
// given by the first). Layer count and types and the expert count come from the GGUF. Dumps all
// layers of the tiny model and none of the real one, or the ones in --dump-layers=0,3.

#include "config.h"
#include "dump.h"
#include "engine.h"
#include "gguf.h"
#include "layers.h"
#include "metal_util.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <variant>
#include <vector>

namespace {

using namespace qwen4;

constexpr std::size_t kDumpAllLayers = 4; // the tiny model's, dumped if not told otherwise

// Fills them with layer n's tensors from one step of the reference.
void load_f16_inputs(const std::filesystem::path &step_dir, int n, const F16Inputs &in) {
    const auto load = [&](const char *name, const char *repeat, MTL::Buffer *b, std::size_t count) {
        const std::string file = qwen4::layer_name(name, n) + repeat + ".npy";
        qwen4::read_npy(step_dir / file, std::span(static_cast<float *>(b->contents()), count));
    };
    load("Qcur", "", in.q, kAttnOut);
    load("Kcur", ".1", in.k, kKv);
    load("Vcur", "", in.v, kKv);
    load("indexer_k_raw", "", in.idx_raw, kIdxDim);
    load("indexer_pool_k_new", "", in.idx_pool, kIdxDim);
    load("indexer_q", "", in.idx_q, kIdxQuery);
}

// The states a token starts from.
struct StatesBefore {
    std::vector<std::vector<float>> conv;     // conv_state_at per layer
    std::vector<std::vector<float>> predelta; // state_predelta per layer
    std::vector<float> ple_hist;
};

// The n floats in b.
std::vector<float> copy_of(MTL::Buffer *b, std::size_t n) { return {data(b), data(b) + n}; }

// Writes the 5 tensors of one build_hc_mix of layer n, in llama.cpp's order. A second call writes
// them as repeats (norm-N.1 or .2, hc_norm-N.1, ...), so call it in compute order.
void dump_hc_mix(qwen4::Dump &dump, int n, const HcMixBuffers &b) {
    dump.write(qwen4::layer_name("norm", n), data(b.norm), {kStreams, kEmbd});
    dump.write(qwen4::layer_name("hc_norm", n), data(b.hc_norm), {kHc});
    dump.write(qwen4::layer_name("hc_inject", n), data(b.lo_inject) + kLowRank, {kStreams});
    dump.write(qwen4::layer_name("hc_gate", n), data(b.gate), {kHc});
    dump.write(qwen4::layer_name("hc_mixed", n), data(b.mixed), {kEmbd});
}

// Writes the tensors after a layer's block, hc_combine to l_last (27 of them).
void dump_layer_end(qwen4::Dump &dump, int n, const LayerWeights &w, const LayerBuffers &b) {
    const auto n_experts = static_cast<std::int64_t>(w.router->ne[1]);
    dump.write(qwen4::layer_name("hc_combine", n), data(b.combined), {kStreams, kEmbd});
    dump_hc_mix(dump, n, b.ffn_mix);
    dump.write(qwen4::layer_name("ffn_moe_logits", n), data(b.router_logits), {n_experts});
    dump.write(qwen4::layer_name("ffn_moe_probs", n), data(b.router_probs), {n_experts});
    dump.write(qwen4::layer_name("ffn_moe_weights", n), data(b.expert_w), {kExpertsUsed, 1});
    dump.write(qwen4::layer_name("ffn_moe_weights_sum", n), data(b.expert_w) + kExpertsUsed, {1});
    dump.write(qwen4::layer_name("ffn_moe_weights_sum_clamped", n),
               data(b.expert_w) + kExpertsUsed + 1, {1});
    dump.write(qwen4::layer_name("ffn_moe_weights_norm", n), data(b.expert_w) + kExpertsUsed + 2,
               {kExpertsUsed});
    dump.write(qwen4::layer_name("ffn_moe_gate", n), data(b.exp_gate), {kExpertsUsed, kExpertFf});
    dump.write(qwen4::layer_name("ffn_moe_up", n), data(b.exp_up), {kExpertsUsed, kExpertFf});
    dump.write(qwen4::layer_name("ffn_moe_swiglu", n), data(b.exp_swiglu),
               {kExpertsUsed, kExpertFf});
    dump.write(qwen4::layer_name("ffn_moe_down", n), data(b.exp_down), {kExpertsUsed, kEmbd});
    dump.write(qwen4::layer_name("ffn_moe_weighted", n), data(b.exp_weighted),
               {kExpertsUsed, kEmbd});
    dump.write(qwen4::layer_name("ffn_moe_out", n), data(b.moe_out), {kEmbd});
    dump.write(qwen4::layer_name("ffn_gate", n), data(b.sh_gate), {kShexpFf});
    dump.write(qwen4::layer_name("ffn_up", n), data(b.sh_up), {kShexpFf});
    dump.write(qwen4::layer_name("ffn_swiglu", n), data(b.sh_swiglu), {kShexpFf});
    dump.write(qwen4::layer_name("ffn_shexp", n), data(b.sh_out), {kEmbd});
    dump.write(qwen4::layer_name("shared_expert_gate", n), data(b.sh_inp), {1});
    dump.write(qwen4::layer_name("shared_expert_gate_sigmoid", n), data(b.sh_inp) + 1, {1});
    dump.write(qwen4::layer_name("ffn_shexp_gated", n), data(b.sh_gated), {kEmbd});
    dump.write(qwen4::layer_name("ffn_out", n), data(b.ffn_out), {kEmbd});
    dump.write(qwen4::layer_name("l_last", n), data(b.out), {kStreams, kEmbd});
}

// Writes a DeltaNet layer's 55 tensors under llama.cpp's names, repeats in its compute order.
// note(johnkimec): Dump counts repeats per name within a step. layer 1's PLE has its own
// conv_state_at, so dump PLE first and the window here becomes conv_state_at-1.1.
void dump_layer(qwen4::Dump &dump, const DeltaNetLayer &layer, const StatesBefore &before) {
    const int n = layer.n;
    const auto i = static_cast<std::size_t>(n);
    dump_hc_mix(dump, n, layer.b.attn_mix);
    dump.write(qwen4::layer_name("linear_attn_qkvz", n), data(layer.db.qkvz), {kQkvz});
    dump.write(qwen4::layer_name("linear_attn_qkv_mixed", n), data(layer.db.qkvz), {kQkv});
    dump.write(qwen4::layer_name("z", n), data(layer.db.qkvz) + kQkv, {kInner});
    dump.write(qwen4::layer_name("beta_alpha", n), data(layer.db.ba), {kBetaAlpha});
    dump.write(qwen4::layer_name("beta", n), data(layer.db.ba), {kVHeads, 1});
    dump.write(qwen4::layer_name("alpha", n), data(layer.db.ba) + kVHeads, {kVHeads});
    dump.write(qwen4::layer_name("beta_sigmoid", n), data(layer.db.beta), {kVHeads, 1});
    dump.write(qwen4::layer_name("a_softplus", n), data(layer.db.a_softplus), {kVHeads});
    dump.write(qwen4::layer_name("gate", n), data(layer.db.gdn_gate), {kVHeads});
    dump.write(qwen4::layer_name("conv_state_at", n), before.conv[i].data(), {kQkv, kConvState});
    dump.write(qwen4::layer_name("conv_output_raw", n), data(layer.db.conv_raw), {kQkv});
    dump.write(qwen4::layer_name("conv_output_silu", n), data(layer.db.conv_out), {kQkv});
    dump.write(qwen4::layer_name("q_conv", n), data(layer.db.conv_out), {kKHeads, kHeadDim});
    dump.write(qwen4::layer_name("k_conv", n), data(layer.db.conv_out) + kQ, {kKHeads, kHeadDim});
    dump.write(qwen4::layer_name("q_conv_predelta", n), data(layer.db.qk_norm),
               {kKHeads, kHeadDim});
    dump.write(qwen4::layer_name("k_conv_predelta", n), data(layer.db.qk_norm) + kQ,
               {kKHeads, kHeadDim});
    dump.write(qwen4::layer_name("v_conv_predelta", n), data(layer.db.conv_out) + kQk,
               {kVHeads, kHeadDim});
    dump.write(qwen4::layer_name("state_predelta", n), before.predelta[i].data(),
               {kVHeads, kHeadDim, kHeadDim});
    dump.write(qwen4::layer_name("attn_output", n), data(layer.db.attn_out), {kVHeads, kHeadDim});
    dump.write(qwen4::layer_name("norm", n), data(layer.db.attn_norm), {kVHeads, kHeadDim});
    dump.write(qwen4::layer_name("final_output", n), data(layer.db.final_out), {kInner});
    dump.write(qwen4::layer_name("linear_attn_out", n), data(layer.b.block_out), {kEmbd});
    dump_layer_end(dump, n, layer.w, layer.b);
    dump.write(qwen4::layer_name("new_state", n), data(layer.db.gdn_state),
               {kVHeads, kHeadDim, kHeadDim});
}

// What the indexer leaves for a token, in llama.cpp's form.
struct BlockChoice {
    std::vector<float> k;     // indexer_k
    std::vector<float> score; // indexer_score
    std::vector<float> mask;  // indexer_sel and kq_mask_qsa
};

// The same tensors as indexer_select writes, for a token after the first kKeepAll. The kernels
// there leave the scores of the full blocks and the list of the ones that are read.
BlockChoice block_choice(const QsaBuffers &b, std::uint32_t n_tokens) {
    constexpr float kOut = -std::numeric_limits<float>::infinity();
    const std::uint32_t n_blocks = n_tokens / kIdxBlock;
    const std::uint32_t n_rows = active_blocks(n_tokens);
    BlockChoice out{.k = std::vector<float>(std::size_t{n_rows} * kIdxDim),
                    .score = std::vector<float>(n_rows, kOut),
                    .mask = std::vector<float>(active_cells(n_tokens), kOut)};
    for (std::uint32_t row = 0; row < n_rows; ++row) {
        const std::size_t cell = row < n_blocks ? (row * kIdxBlock) + kIdxBlock - 1 : n_tokens - 1;
        std::copy_n(static_cast<const _Float16 *>(b.idx_cache->contents()) +
                        (((cell * 2) + 1) * kIdxDim),
                    kIdxDim, out.k.begin() + std::ptrdiff_t{row} * kIdxDim);
    }
    std::copy_n(data(b.score), n_blocks, out.score.begin());
    for (const std::uint32_t block :
         std::span(static_cast<const std::uint32_t *>(b.blocks->contents()), kTopBlocks)) {
        std::fill_n(out.mask.begin() + std::ptrdiff_t{block} * kIdxBlock, kIdxBlock, 0.0F);
    }
    std::fill(out.mask.begin() + std::ptrdiff_t{n_blocks} * kIdxBlock, out.mask.begin() + n_tokens,
              0.0F);
    return out;
}

// Writes a QSA layer's 57 tensors after n_tokens tokens.
// note(johnkimec): the repeats of norm are the attention blend, q, K, the pooled key, the indexer
// query, then the FFN blend. Metal runs the q and K norms before the indexer's, though
// build_layer_attn builds the indexer first.
void dump_layer(qwen4::Dump &dump, const QsaLayer &layer, std::uint32_t n_tokens) {
    const std::uint32_t n_cells = active_cells(n_tokens);
    const std::uint32_t n_rows = active_blocks(n_tokens);
    const BlockChoice top = n_tokens > kKeepAll ? block_choice(layer.qb, n_tokens) : BlockChoice{};
    const auto choice = [&](MTL::Buffer *b, const std::vector<float> &after) {
        return n_tokens > kKeepAll ? after.data() : data(b);
    };
    const auto write = [&](const char *name, MTL::Buffer *b,
                           std::initializer_list<std::int64_t> shape) {
        dump.write(qwen4::layer_name(name, layer.n), data(b), shape);
    };
    const QsaBuffers &b = layer.qb;
    dump_hc_mix(dump, layer.n, layer.b.attn_mix);
    write("indexer_k_raw", b.idx_raw, {kIdxDim});
    write("Qcur_full", b.q_full, {kQFull});
    write("Qcur_reshaped", b.q, {kQHeads, kAttnDim});
    write("Vcur", b.v, {kKv});
    write("Vcur", b.v, {kKvHeads, kAttnDim});
    write("Kcur", b.k, {kKv});
    write("norm", b.q_norm, {kQHeads, kAttnDim});
    write("Qcur_normed", b.q_normed, {kQHeads, kAttnDim});
    write("norm", b.k_norm, {kKvHeads, kAttnDim});
    write("Kcur_normed", b.k_normed, {kKvHeads, kAttnDim});
    write("Qcur", b.q_rope, {kQHeads, kAttnDim});
    write("Kcur", b.k_rope, {kKvHeads, kAttnDim});
    write("norm", b.idx_norm, {kIdxDim});
    write("indexer_pool_k_new", b.idx_new, {kIdxDim});
    write("norm", b.idx_q_norm, {kIdxHeads, kIdxDim});
    const auto write_choice = [&](const char *name, const float *from,
                                  std::initializer_list<std::int64_t> shape) {
        dump.write(qwen4::layer_name(name, layer.n), from, shape);
    };
    write_choice("indexer_k", choice(b.idx_k, top.k), {n_rows, 1, kIdxDim});
    write("indexer_q", b.idx_q, {kIdxHeads, kIdxDim});
    write_choice("indexer_score", choice(b.score, top.score), {n_rows});
    write_choice("indexer_sel", choice(b.mask, top.mask), {n_cells});
    write_choice("kq_mask_qsa", choice(b.mask, top.mask), {n_cells});
    write("attn_pregate", b.pregate, {kAttnOut});
    write("gate_reshaped", b.gate, {kAttnOut});
    write("gate_sigmoid", b.gate_sig, {kAttnOut});
    write("attn_gated", b.gated, {kAttnOut});
    write("attn_output", layer.b.block_out, {kEmbd});
    dump_layer_end(dump, layer.n, layer.w, layer.b);
}

// Writes the first n_tokens rows of a QSA layer's K and V caches, as fp32 and with llama.cpp's
// names.
void dump_caches(qwen4::Dump &dump, const QsaLayer &layer, std::uint32_t n_tokens) {
    std::vector<float> rows(std::size_t{n_tokens} * kKv);
    const auto write = [&](const char *name, MTL::Buffer *cache) {
        std::copy_n(static_cast<const _Float16 *>(cache->contents()), rows.size(), rows.begin());
        dump.write(name + std::to_string(layer.n), rows.data(), {n_tokens, kKv});
    };
    write("cache_k_l", layer.qb.k_cache);
    write("cache_v_l", layer.qb.v_cache);
}

// Writes PLE's tensors of layer 1. Its history is the first conv_state_at of the layer, so call
// this before dump_layer.
void dump_ple(qwen4::Dump &dump, const Ple &e, const StatesBefore &before) {
    dump.write(qwen4::layer_name("ple_gate", kPleLayer), data(e.gate), {kStreams, 1});
    dump.write(qwen4::layer_name("ple_gated_value", kPleLayer), data(e.gated), {kStreams, kEmbd});
    dump.write(qwen4::layer_name("conv_state_at", kPleLayer), before.ple_hist.data(),
               {kHc, kPleHist});
    dump.write(qwen4::layer_name("ple_conv_out", kPleLayer), data(e.conv_out), {kStreams, kEmbd});
}

// The numbers in the JSON array under key, e.g. "prompt_tokens": [760, 6511, ...].
// note(johnkimec): just enough JSON for dump_llama's manifest, which holds flat integer arrays.
std::vector<std::uint32_t> int_array(const std::string &json, std::string_view key) {
    const std::size_t k = json.find("\"" + std::string(key) + "\"");
    const std::size_t open = k == std::string::npos ? k : json.find('[', k);
    const std::size_t close = open == std::string::npos ? open : json.find(']', open);
    if (close == std::string::npos) {
        throw std::runtime_error("manifest has no array " + std::string(key));
    }
    std::vector<std::uint32_t> out;
    std::uint64_t v = 0;
    bool in_number = false;
    for (std::size_t i = open + 1; i <= close; ++i) {
        const char c = json[i];
        if (c >= '0' && c <= '9') {
            v = (v * 10) + static_cast<std::uint64_t>(c - '0');
            in_number = true;
        } else if (in_number) {
            out.push_back(static_cast<std::uint32_t>(v));
            v = 0;
            in_number = false;
        }
    }
    return out;
}

// The token lists of a dump_llama run, from its manifest.
struct RefTokens {
    std::vector<std::uint32_t> prompt;
    std::vector<std::uint32_t> generated; // greedy
};

RefTokens read_tokens(const std::filesystem::path &manifest) {
    std::ifstream f(manifest);
    if (!f) {
        throw std::runtime_error("cannot read " + manifest.string());
    }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string json = ss.str();
    return RefTokens{int_array(json, "prompt_tokens"), int_array(json, "generated_tokens")};
}

// Prints the tokens the engine generated next to the reference's. top holds the logits' top two
// after each step, and the last prompt token's give the first generated one. True if all match.
bool print_generated(std::span<const Top2> top, const RefTokens &ref) {
    std::size_t same = 0;
    std::printf("generated step   engine  reference   logit  second logit (token)      gap\n");
    for (std::size_t i = 0; i < ref.generated.size(); ++i) {
        const std::size_t step = ref.prompt.size() - 1 + i;
        const Top2 &t = top[step];
        const bool ok = t.id == ref.generated[i];
        same += ok ? 1 : 0;
        std::printf("%9zu %4zu %8u %10u %7.3f %7.3f (%6u) %12.5f%s\n", i, step, t.id,
                    ref.generated[i], t.logit, t.second_logit, t.second_id,
                    t.logit - t.second_logit, ok ? "" : "  DIFFERS");
    }
    std::printf("%zu of %zu generated tokens match\n", same, ref.generated.size());
    return same == ref.generated.size();
}

// The command line.
struct Options {
    std::string model;
    std::filesystem::path refs;
    std::filesystem::path out;
    bool generate = false;
    bool follow = false; // with generate
    bool ref_f16_inputs = false;
    bool batch = true; // with generate, read the prompt in batches of up to kBatch tokens
    bool profile = false;
    bool profile_kernels = false;
    std::optional<std::vector<std::uint32_t>> dump_layers; // empty for no dumps
    std::uint32_t length = kDefaultLength; // the most tokens the engine has room for
    bool dump_generated = false;           // dump from the prompt's last token on, not every step
};

// "0,3" as {0, 3} and "none" as {}. nullopt if text is neither.
std::optional<std::vector<std::uint32_t>> parse_layers(std::string_view text) {
    std::vector<std::uint32_t> out;
    if (text == "none") {
        return out;
    }
    const char *at = text.data();
    const char *end = at + text.size();
    while (true) {
        std::uint32_t n = 0;
        const auto [next, err] = std::from_chars(at, end, n);
        if (err != std::errc{}) {
            return std::nullopt;
        }
        out.push_back(n);
        if (next == end) {
            return out;
        }
        if (*next != ',') {
            return std::nullopt;
        }
        at = next + 1;
    }
}

// nullopt if the arguments are wrong.
std::optional<Options> parse_options(std::span<char *const> args) {
    Options o;
    std::vector<std::string> paths;
    for (const std::string_view a : args.subspan(1)) {
        if (a == "--generate") {
            o.generate = true;
        } else if (a == "--follow") {
            o.follow = true;
        } else if (a == "--no-batch") {
            o.batch = false;
        } else if (a == "--profile" || a == "--profile=kernels") {
            o.profile = true;
            o.profile_kernels = a != "--profile";
        } else if (a == "--ref-f16-inputs") {
            o.ref_f16_inputs = true;
        } else if (a == "--dump-generated") {
            o.dump_generated = true;
        } else if (constexpr std::string_view kFlag = "--dump-layers="; a.starts_with(kFlag)) {
            o.dump_layers = parse_layers(a.substr(kFlag.size()));
            if (!o.dump_layers) {
                return std::nullopt;
            }
        } else if (constexpr std::string_view kLength = "--length="; a.starts_with(kLength)) {
            const std::string_view n = a.substr(kLength.size());
            const auto [end, err] = std::from_chars(n.data(), n.data() + n.size(), o.length);
            if (err != std::errc{} || end != n.data() + n.size()) {
                return std::nullopt;
            }
        } else if (a.starts_with("--")) {
            return std::nullopt;
        } else {
            paths.emplace_back(a);
        }
    }
    // note(johnkimec): not both. the reference's values only fit the reference's own tokens.
    if (paths.size() != 3 || (o.generate && o.ref_f16_inputs)) {
        return std::nullopt;
    }
    o.model = paths[0];
    o.refs = paths[1];
    o.out = paths[2];
    return o;
}

int run_bringup(int argc, char **argv) {
    const std::optional<Options> opts =
        parse_options(std::span(argv, static_cast<std::size_t>(argc)));
    if (!opts) {
        std::fprintf(
            stderr,
            "usage: bringup model.gguf refs_dir out_dir"
            " [--generate [--no-batch] [--follow] | --ref-f16-inputs] [--dump-layers=0,3 | none]"
            " [--dump-generated] [--length=tokens] [--profile[=kernels]]\n");
        return 2;
    }
    const bool generate = opts->generate;
    const RefTokens ref = read_tokens(opts->refs / "manifest.json");
    if (ref.prompt.empty() || (generate && ref.generated.empty())) {
        return qwen4::die("the manifest has no prompt or no generated tokens");
    }
    // The input token of every step: the prompt, then each generated token but the last, which no
    // step reads. When generating, tokens starts as the prompt and grows by the engine's own.
    std::vector<std::uint32_t> tokens = ref.prompt;
    const std::size_t n_steps =
        ref.prompt.size() + (ref.generated.empty() ? 0 : ref.generated.size() - 1);
    if (n_steps > opts->length) {
        return qwen4::die(("this run needs --length=" + std::to_string(n_steps)).c_str());
    }
    if (!generate || opts->follow) {
        tokens.insert(tokens.end(), ref.generated.begin(),
                      ref.generated.begin() + static_cast<std::ptrdiff_t>(n_steps - tokens.size()));
    }
    const gguf::Model f = gguf::Model::open(opts->model);
    const Config config = read_config(f.meta());
    const std::size_t n_layers = config.recurrent.size();
    // Which layers to dump. All of the tiny model's 4 if not told, none of the real one's 40.
    std::vector<bool> dump_layer_n(n_layers, !opts->dump_layers && n_layers <= kDumpAllLayers);
    for (const std::uint32_t n : opts->dump_layers.value_or(std::vector<std::uint32_t>{})) {
        if (n >= n_layers) {
            return qwen4::die(("no layer " + std::to_string(n) + " to dump").c_str());
        }
        dump_layer_n[n] = true;
    }
    const bool dumping = std::ranges::find(dump_layer_n, true) != dump_layer_n.end();
    const std::uint64_t vocab = embedding_table(f).ne[1];
    for (const std::uint32_t t : tokens) {
        if (t >= vocab) {
            return qwen4::die(("token " + std::to_string(t) + " is past the vocab").c_str());
        }
    }

    std::printf("%s: %zu layers, %u experts, %llu-token vocab, %zu steps\n", f.meta().path.c_str(),
                n_layers, config.n_experts, static_cast<unsigned long long>(vocab), n_steps);

    // note(johnkimec): the GPU picks the tokens only when nothing is dumped or profiled, since both
    // need the CPU between two steps. --no-batch keeps the CPU's pick too, so real-check runs both.
    const bool batch = generate && opts->batch;
    const bool gpu_picks = batch && !opts->follow && !dumping && !opts->profile;
    Engine engine(f, config,
                  {.max_tokens = opts->length,
                   .batch = batch,
                   .picks = gpu_picks,
                   .ref_f16_inputs = opts->ref_f16_inputs,
                   .profile = opts->profile,
                   .profile_kernels = opts->profile_kernels,
                   .keep_batch = generate ? dump_layer_n : std::vector<bool>{}});
    const std::span<const Layer> layers = engine.layers();

    qwen4::Dump dump(dumping ? opts->out : std::filesystem::path());
    StatesBefore before{.conv = std::vector<std::vector<float>>(n_layers),
                        .predelta = std::vector<std::vector<float>>(n_layers),
                        .ple_hist = {}};
    const auto write_dump = [&](int step) {
        dump.step(step);
        dump.write("model.input_embed", engine.x(), {kEmbd});
        dump.write("ple_embd", data(engine.ple().embd), {kPleEmbd});
        dump.write("hc_init", engine.streams(), {kStreams, kEmbd});
        for (std::size_t i = 0; i < n_layers; ++i) {
            if (!dump_layer_n[i]) {
                continue;
            }
            if (i == kPleLayer) {
                dump_ple(dump, engine.ple(), before);
            }
            if (const auto *deltanet = std::get_if<DeltaNetLayer>(&layers[i])) {
                dump_layer(dump, *deltanet, before);
            } else {
                dump_layer(dump, std::get<QsaLayer>(layers[i]),
                           static_cast<std::uint32_t>(step) + 1);
            }
        }
        dump.write("h_nextn", engine.last_streams(), {kHc});
        dump.write("norm", data(engine.head_mix().norm), {kStreams, kEmbd});
        dump.write("hc_norm", data(engine.head_mix().hc_norm), {kHc});
        dump.write("hc_gate", data(engine.head_mix().gate), {kHc});
        dump.write("result_norm", data(engine.head_mix().mixed), {kEmbd});
        const auto n_vocab = static_cast<std::int64_t>(vocab);
        dump.write("result_output", engine.logits().data(), {n_vocab});
        dump.write("logits", engine.logits().data(), {n_vocab});
    };

    // With the dump of the prompt's last token, for each dumped QSA layer: the K and V caches, and
    // attn_pregate of every prompt token as prompt_attn_pregate. The indexer's scores and blocks of
    // every token after the first kKeepAll are prompt_indexer_score and prompt_indexer_blocks.
    struct PromptRows {
        std::vector<float> pregate;
        std::vector<float> score; // active_blocks(prompt) per token, 0 after its last full block
        std::vector<float> blocks;
    };
    std::vector<PromptRows> prompt_rows(n_layers);
    const std::uint32_t score_row = active_blocks(static_cast<std::uint32_t>(ref.prompt.size()));
    // n tokens from position pos on, with score_row floats of score each.
    struct TokenRows {
        KeptBatch from;
        std::size_t pos = 0;
        std::size_t n = 1;
        std::size_t score_row = 0;
    };
    const auto keep_rows = [&](PromptRows &to, const TokenRows &rows) {
        std::copy_n(data(rows.from.pregate), rows.n * kAttnOut, std::back_inserter(to.pregate));
        if (rows.pos < kKeepAll) {
            return;
        }
        for (std::size_t t = 0; t < rows.n; ++t) {
            const std::size_t n_blocks = (rows.pos + t + 1) / kIdxBlock;
            std::copy_n(data(rows.from.score) + (t * rows.score_row), n_blocks,
                        std::back_inserter(to.score));
            to.score.resize(to.score.size() + score_row - n_blocks);
        }
        std::copy_n(static_cast<const std::uint32_t *>(rows.from.blocks->contents()),
                    rows.n * kTopBlocks, std::back_inserter(to.blocks));
    };
    const auto write_prompt = [&] {
        const auto n_tokens = static_cast<std::uint32_t>(ref.prompt.size());
        for (std::size_t i = 0; i < n_layers; ++i) {
            if (const auto *qsa = std::get_if<QsaLayer>(&layers[i]);
                qsa != nullptr && dump_layer_n[i]) {
                dump_caches(dump, *qsa, n_tokens);
            }
            const PromptRows &rows = prompt_rows[i];
            const auto write = [&](const char *name, const std::vector<float> &from,
                                   std::int64_t row) {
                if (!from.empty()) {
                    dump.write(qwen4::layer_name(name, static_cast<int>(i)), from.data(),
                               {static_cast<std::int64_t>(from.size()) / row, row});
                }
            };
            write("prompt_attn_pregate", rows.pregate, kAttnOut);
            write("prompt_indexer_score", rows.score, score_row);
            write("prompt_indexer_blocks", rows.blocks, kTopBlocks);
        }
    };

    std::vector<Top2> top; // after each step
    const auto start = std::chrono::steady_clock::now();
    std::size_t first = 0; // the first step that runs on its own
    // The batches of the prompt. top has no entry for their tokens, except for the last one of the
    // prompt.
    while (batch && ref.prompt.size() - first >= kBatchMin) {
        const std::size_t left = ref.prompt.size() - first;
        const std::size_t n = std::min<std::size_t>(kBatch, left);
        const bool last = n == left;
        first += n;
        engine.read_batch(std::span(tokens).first(first), n, last);
        for (std::size_t i = 0; i < n_layers; ++i) {
            if (const KeptBatch &kept = engine.kept_batch(i); kept.pregate != nullptr) {
                keep_rows(
                    prompt_rows[i],
                    {.from = kept, .pos = first - n, .n = n, .score_row = engine.score_row()});
            }
        }
        top.resize(first);
        if (last) {
            top.back() = top_two(engine.logits());
            if (dumping) {
                dump.step(static_cast<int>(first - 1));
                dump.write("logits", engine.logits().data(), {static_cast<std::int64_t>(vocab)});
                write_prompt();
            }
        }
    }
    double prompt_ms = 0;
    // Time spent on the generated tokens that are fed back in, dumps left out.
    std::chrono::duration<double, std::milli> decode_ms{0};
    double decode_gpu_ms = 0;
    const auto prompt_done = [&] {
        const std::chrono::duration<double, std::milli> ms =
            std::chrono::steady_clock::now() - start;
        prompt_ms = ms.count();
    };
    if (first == ref.prompt.size()) {
        prompt_done();
    }
    for (std::size_t step = first; step < n_steps; ++step) {
        if (Profile *profile = engine.profile(); profile != nullptr && step == ref.prompt.size()) {
            if (batch) {
                std::printf("the prompt, per command buffer (a batch or a token)\n");
                profile->print();
            }
            profile->clear(); // the prompt's first steps read weights from the SSD
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (step == tokens.size()) {
            tokens.push_back(top.back().id); // only when generating
        }
        const auto seen = std::span<const std::uint32_t>(tokens).first(step + 1);
        if (gpu_picks && step >= ref.prompt.size()) {
            // The rest of the tokens.
            engine.start_picks(seen);
            for (; step < n_steps; ++step) {
                const Engine::Pick pick = engine.next_pick(step + 1 < n_steps);
                decode_gpu_ms += pick.gpu_ms;
                top.push_back(pick.top);
            }
            decode_ms += std::chrono::steady_clock::now() - t0;
            break;
        }
        // The states before this token, for the dump.
        // note(johnkimec): the kernels move them on in place, and llama.cpp dumps them as they were
        // before the token.
        for (std::size_t i = 0; i < n_layers; ++i) {
            if (const auto *deltanet = std::get_if<DeltaNetLayer>(&layers[i]);
                deltanet != nullptr && dump_layer_n[i]) {
                before.conv[i] = copy_of(deltanet->db.conv_state, std::size_t{kQkv} * kConvState);
                before.predelta[i] = copy_of(deltanet->db.gdn_state, kState);
            }
        }
        if (dump_layer_n[kPleLayer]) {
            before.ple_hist = copy_of(engine.ple().hist, std::size_t{kHc} * kPleHist);
        }
        if (opts->ref_f16_inputs) {
            for (const Layer &layer : layers) {
                if (const auto *qsa = std::get_if<QsaLayer>(&layer)) {
                    load_f16_inputs(opts->refs / qwen4::step_name(static_cast<int>(step)), qsa->n,
                                    qsa->qb.f16);
                }
            }
        }
        const double gpu_ms = engine.step(seen, step + 1 < n_steps);
        top.push_back(top_two(engine.logits()));
        if (step + 1 == ref.prompt.size()) {
            prompt_done();
        }
        if (step >= ref.prompt.size()) {
            decode_ms += std::chrono::steady_clock::now() - t0;
            decode_gpu_ms += gpu_ms;
        }
        for (std::size_t i = 0; step < ref.prompt.size() && i < n_layers; ++i) {
            if (engine.kept_batch(i).pregate != nullptr) {
                const QsaBuffers &b = std::get<QsaLayer>(layers[i]).qb;
                keep_rows(prompt_rows[i],
                          {.from = {.pregate = b.pregate, .score = b.score, .blocks = b.blocks},
                           .pos = step});
            }
        }
        if (!opts->dump_generated || step + 1 >= ref.prompt.size()) {
            write_dump(static_cast<int>(step));
            if (generate && step + 1 == ref.prompt.size()) {
                write_prompt();
            }
        }
    }
    if (dumping) {
        std::printf("wrote %zu steps to %s\n", n_steps, opts->out.c_str());
    }
    const bool same = !generate || print_generated(top, ref);
    std::printf("mapping the weights: %.0f ms, before the prompt\n", engine.map_ms());
    std::printf("prompt: %.1f tok/s over %zu tokens, %zu of them in batches of up to %u\n",
                static_cast<double>(ref.prompt.size()) * 1e3 / prompt_ms, ref.prompt.size(), first,
                kBatch);
    if (n_steps > ref.prompt.size()) {
        const auto n = static_cast<double>(n_steps - ref.prompt.size());
        std::printf("decode: %.1f tok/s over %.0f tokens, %.2f ms per token, %.2f ms of it GPU\n",
                    n * 1e3 / decode_ms.count(), n, decode_ms.count() / n, decode_gpu_ms / n);
    }
    if (const Profile *profile = engine.profile()) {
        profile->print();
    }
    return same || opts->follow ? 0 : 1;
}

} // namespace

// note(johnkimec): File::open and the dump writer throw on bad files, and main must not.
int main(int argc, char **argv) {
    try {
        return run_bringup(argc, argv);
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
