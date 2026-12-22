// bringup: the engine as it is being built, run on the tiny model one token at a time, with every
// tensor it computes dumped for reference/compare_dump.py.
//
//   build/release/bin/bringup models/tiny/tiny-Q4_K_M.gguf refs/tiny-metal out/tiny
//   uv run python reference/compare_dump.py out/tiny refs/tiny-metal
//
// Feeds the same input tokens as the reference (the prompt, then the generated tokens, from
// refs/tiny-metal/manifest.json), one per step. Today it runs the embedding, the n-gram embedding
// (build_inp_ple), all of layer 0 and the start of layer 1. Layer 0 is the attention blend
// (build_hc_mix in llama.cpp's src/models/qwen4exp.cpp), the DeltaNet block
// (build_layer_attn_linear), its hc_combine into the streams, the FFN blend (build_hc_mix again),
// the MoE FFN (build_layer_ffn) and its hc_combine. Layer 1 has PLE (build_ple) so far. All in one
// command buffer per step. Each new kernel adds its stage here, with its output dumped under
// llama.cpp's name.

#include "dump.h"
#include "gguf.h"
#include "metal_util.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using qwen4::gguf::File;
using qwen4::gguf::Tensor;

// note(johnkimec): widths are the same in the tiny and the real model (CONVENTIONS.md). they move
// to a shared config with the startup check later.
constexpr std::uint32_t kEmbd = 2048;           // hidden size, qwen4exp.embedding_length
constexpr std::uint32_t kStreams = 4;           // residual streams, qwen4exp.hyper_connection.count
constexpr std::uint32_t kLowRank = 256;         // qwen4exp.hyper_connection.low_rank
constexpr std::uint32_t kHc = kStreams * kEmbd; // all streams as one vector, 8192 floats

constexpr std::uint32_t kHeadDim = 128; // qwen4exp.ssm.state_size, q, k and v heads alike
constexpr std::uint32_t kKHeads = 16;   // qwen4exp.ssm.group_count, q and k heads
constexpr std::uint32_t kVHeads = 32;   // qwen4exp.ssm.time_step_rank, v heads
constexpr std::uint32_t kInner = kVHeads * kHeadDim; // qwen4exp.ssm.inner_size, 4096 floats
constexpr std::uint32_t kQkv = (2 * kKHeads * kHeadDim) + kInner; // q, k and v, 8192 floats
constexpr std::uint32_t kQkvz = kQkv + kInner;                    // then z, 12288 floats
constexpr std::uint32_t kBetaAlpha = 2 * kVHeads;                 // beta, then alpha, 64 floats
constexpr std::uint32_t kConvTaps = 4;                            // qwen4exp.ssm.conv_kernel
constexpr std::uint32_t kConvState = kConvTaps - 1; // inputs kept per channel between tokens
constexpr std::uint32_t kQ = kKHeads * kHeadDim;    // q channels, 2048 floats
constexpr std::uint32_t kQk = 2 * kQ;               // q, then k, 4096 floats
constexpr std::uint32_t kState = kVHeads * kHeadDim * kHeadDim; // 128 x 128 per v head, 2 MB
constexpr std::uint32_t kShexpFf = 512;   // qwen4exp.expert_shared_feed_forward_length
constexpr std::uint32_t kExperts = 16;    // qwen4exp.expert_count
constexpr std::uint32_t kExpertFf = 512;  // qwen4exp.expert_feed_forward_length
constexpr std::uint32_t kExpertsUsed = 8; // qwen4exp.expert_used_count
// note(johnkimec): qwen4exp never sets expert_weights_norm_eps or expert_weights_scale, so
// build_moe_ffn (src/llama-graph.cpp) clamps the chosen weights' sum to the smallest normal f16 and
// does not scale them.
constexpr float kMinWeightSum = 6.103515625e-5F;

constexpr int kPleLayer = 1;              // the only entry of qwen4exp.ple.layers
constexpr std::uint32_t kPleNgram = 3;    // qwen4exp.ple.ngram_size, tokens hashed together
constexpr std::uint32_t kPlePerNgram = 8; // qwen4exp.ple.heads_per_ngram
constexpr std::uint32_t kPleHeads = (kPleNgram - 1) * kPlePerNgram; // 8 for 2-grams, 8 for 3-grams
constexpr std::uint32_t kPleHeadDim = 128;                  // embedding_length_per_layer_input
constexpr std::uint32_t kPleEmbd = kPleHeads * kPleHeadDim; // 2048 floats
constexpr std::uint32_t kPleTaps = 4;                       // qwen4exp.ple.conv_kernel
// The conv is dilated by the n-gram size, so it reads back 3, 6 and 9 tokens.
constexpr std::uint32_t kPleHist = (kPleTaps - 1) * kPleNgram;
constexpr float kPleMinAbs = 1e-6F; // clamp under the gate's square root, build_ple

constexpr std::uint32_t kNormThreads = 256; // per stream, 8 numbers each
constexpr std::uint32_t kEltThreads = 256;
constexpr std::uint32_t kSimdGroups = 4; // per matvec threadgroup
constexpr std::uint32_t kSimdWidth = 32;

// Same layout as EmbedArgs in embed.metal.
struct EmbedArgs {
    std::uint32_t n_embd;
    std::uint32_t n_streams;
};

// Same layout as NormArgs in rms_norm.metal.
struct NormArgs {
    std::uint32_t n;
    float eps;
};

// Same layout as EltArgs in elementwise.metal.
struct EltArgs {
    std::uint32_t n;
    float s;
};

// Same layout as MatvecArgs in q8_0_matvec.metal and bf16_matvec.metal.
struct MatvecArgs {
    std::uint32_t n_in;
    std::uint32_t n_rows;
};

// Same layout as HcArgs in hc.metal.
struct HcArgs {
    std::uint32_t n_embd;
    std::uint32_t n_streams;
};

// Same layout as GateArgs in deltanet.metal.
struct GateArgs {
    std::uint32_t n_heads;
};

// Same layout as ConvArgs in deltanet.metal.
struct ConvArgs {
    std::uint32_t n_channels;
};

// Same layout as RecurrentArgs in deltanet.metal.
struct RecurrentArgs {
    std::uint32_t n_heads;
    std::uint32_t n_k_heads;
    float scale;
};

// Same layout as OutGateArgs in deltanet.metal.
struct OutGateArgs {
    std::uint32_t n;
    std::uint32_t head_dim;
};

// Same layout as RouterArgs in ffn.metal.
struct RouterArgs {
    std::uint32_t n_expert;
    std::uint32_t n_used;
    float min_sum;
};
// note(johnkimec): moe_router reads 32 lanes x 4 logits, so more than 128 experts would be cut to
// the first 128 without an error. its list of chosen experts holds 16.
static_assert(kExperts <= 128 && kExperts % 4 == 0);
static_assert(kExpertsUsed <= 16);

// Same layout as ExpertArgs in q4k_matvec.metal.
struct ExpertArgs {
    std::uint32_t n_in;
    std::uint32_t n_rows;
    std::uint32_t x_stride;
    std::uint32_t expert_bytes;
};

// Same layout as CombineArgs in ffn.metal.
struct CombineArgs {
    std::uint32_t n_embd;
    std::uint32_t n_used;
};

// Same layout as PleLookupArgs in ple.metal.
struct PleLookupArgs {
    std::uint32_t head_dim;
};

// Same layout as PleGateArgs in ple.metal.
struct PleGateArgs {
    std::uint32_t n_embd;
    float scale;
    float min_abs;
};

// Same layout as PleConvArgs in ple.metal.
struct PleConvArgs {
    std::uint32_t n_channels;
};
// note(johnkimec): ple_conv has its 4 taps, dilation 3 and 9-token history written in.
static_assert(kPleTaps == 4 && kPleNgram == 3 && kPleHist == 9);

// The constants of the PLE n-gram hash, from the GGUF's qwen4exp.ple keys. Head h owns vocab[h]
// rows of per_layer_token_embd, starting at row offset[h].
struct PleHash {
    std::uint64_t eos = 0;
    std::array<std::uint64_t, kPleNgram> multiplier{};
    std::array<std::uint64_t, kPleHeads> offset{};
    std::array<std::uint64_t, kPleHeads> vocab{};
};

// Reads the hash constants. Throws if a key is missing, has the wrong length, or gives a head rows
// past n_rows, the row count of per_layer_token_embd.
PleHash read_ple_hash(const File &f, std::uint64_t n_rows) {
    const auto fill = [&f](const std::string &key, std::span<std::uint64_t> out) {
        const auto v = f.get_uints(key);
        if (!v || v->size() != out.size()) {
            throw std::runtime_error(key + " is not " + std::to_string(out.size()) + " integers");
        }
        std::ranges::copy(*v, out.begin());
    };
    PleHash h;
    fill("qwen4exp.ple.layer_multipliers", h.multiplier);
    fill("qwen4exp.ple.head_offsets", h.offset);
    fill("qwen4exp.ple.head_vocab_sizes", h.vocab);
    const auto eos = f.get_uint("qwen4exp.ple.eos_token_id");
    if (!eos) {
        throw std::runtime_error("no qwen4exp.ple.eos_token_id");
    }
    h.eos = *eos;
    for (std::uint32_t i = 0; i < kPleHeads; ++i) {
        if (h.vocab.at(i) == 0 || h.offset.at(i) > n_rows ||
            h.vocab.at(i) > n_rows - h.offset.at(i)) {
            throw std::runtime_error("PLE head " + std::to_string(i) + " runs past the table");
        }
    }
    return h;
}

// The table row of each PLE head for the last token in seen, which holds every token so far
// (llm_graph_input_qwen4exp_ple::set_input). Heads 0 to 7 hash the last 2 tokens, 8 to 15 the
// last 3.
std::array<std::uint32_t, kPleHeads> ple_rows(const PleHash &h,
                                              std::span<const std::uint32_t> seen) {
    // note(johnkimec): an earlier EOS hides itself and everything before it, and a token before the
    // start counts as EOS too. the current token is not checked, so an EOS still sees its own past.
    std::array<std::uint64_t, kPleNgram> ctx{}; // newest first
    ctx.fill(h.eos);
    ctx[0] = seen.back();
    for (std::size_t s = 1; s < kPleNgram && s < seen.size(); ++s) {
        const std::uint32_t t = seen[seen.size() - 1 - s];
        if (t == h.eos) {
            break;
        }
        ctx.at(s) = t;
    }

    std::array<std::uint32_t, kPleHeads> rows{};
    std::uint64_t mixed = ctx[0] * h.multiplier[0];
    for (std::uint32_t n = 1; n < kPleNgram; ++n) {
        mixed ^= ctx.at(n) * h.multiplier.at(n);
        for (std::uint32_t g = 0; g < kPlePerNgram; ++g) {
            const std::uint32_t head = ((n - 1) * kPlePerNgram) + g;
            rows.at(head) =
                static_cast<std::uint32_t>((mixed % h.vocab.at(head)) + h.offset.at(head));
        }
    }
    return rows;
}

// The tensor called name, checked to be type with ne[0] = in, ne[1] = out and ne[2] = mats (the
// experts of a 3D tensor, else 1). Throws if not.
const Tensor &need(const File &f, const std::string &name, qwen4::gguf::Type type, std::uint64_t in,
                   std::uint64_t out, std::uint64_t mats = 1) {
    const Tensor *t = f.find(name);
    if (t == nullptr || t->type != type || t->ne[0] != in || t->ne[1] != out || t->ne[2] != mats) {
        throw std::runtime_error(name + " is not " + std::string(qwen4::gguf::type_name(type)) +
                                 " [" + std::to_string(in) + ", " + std::to_string(out) + ", " +
                                 std::to_string(mats) + "]");
    }
    return *t;
}

// One thread per number, for the element-wise kernels. Buffers and args are set by the caller.
void dispatch_elementwise(MTL::ComputeCommandEncoder *enc, std::uint32_t n) {
    enc->dispatchThreads(MTL::Size(n, 1, 1), MTL::Size(std::min(n, kEltThreads), 1, 1));
}

// y = W x with an R = 1 matvec kernel (q8_0_matvec_r1, bf16_matvec_r1 or f32_matvec), W at offset
// bytes into weights (n_in in, n_rows out).
// note(johnkimec): R = 1, since these matrices are small (2 MB) and need every SIMD group they can
// get (CONVENTIONS.md, matvec shape).
void encode_matvec(MTL::ComputeCommandEncoder *enc, MTL::ComputePipelineState *pso,
                   MTL::Buffer *weights, std::uint64_t offset, MTL::Buffer *x, MTL::Buffer *y,
                   std::uint32_t n_in, std::uint32_t n_rows) {
    const MatvecArgs args{n_in, n_rows};
    enc->setComputePipelineState(pso);
    enc->setBuffer(weights, offset, 0);
    enc->setBuffer(x, 0, 1);
    enc->setBuffer(y, 0, 2);
    enc->setBytes(&args, sizeof(args), 3);
    const std::uint32_t groups = (n_rows + kSimdGroups - 1) / kSimdGroups;
    enc->dispatchThreadgroups(MTL::Size(groups, 1, 1),
                              MTL::Size(NS::UInteger{kSimdGroups} * kSimdWidth, 1, 1));
}

// The weights of one build_hc_mix. down_inject holds 256 low-rank down rows, then one inject row
// per stream. Offsets are into weights. matvec is the pipeline for down_inject's and up's type.
struct HcMixWeights {
    MTL::Buffer *weights;
    std::uint64_t gamma;
    std::uint64_t down_inject;
    std::uint64_t up;
    MTL::ComputePipelineState *matvec;
};

// The outputs of one build_hc_mix, each dumped under llama.cpp's name. lo_inject holds lo (256),
// then the inject weights (one per stream).
struct HcMixBuffers {
    MTL::Buffer *norm;      // norm, [4, 2048]
    MTL::Buffer *hc_norm;   // hc_norm, 8192
    MTL::Buffer *lo_inject; // 256 + 4, hc_inject is the last 4
    MTL::Buffer *lo;        // silu(lo), 256
    MTL::Buffer *gate;      // hc_gate, 8192
    MTL::Buffer *mixed;     // hc_mixed, 2048, the block's input
};

struct HcMixPipelines {
    MTL::ComputePipelineState *rms_norm;
    MTL::ComputePipelineState *mul;
    MTL::ComputePipelineState *scale;
    MTL::ComputePipelineState *silu;
    MTL::ComputePipelineState *hc_pre;
};

// build_hc_mix: the 4 residual streams in, the block's input (mixed) and the inject weights out.
void encode_hc_mix(MTL::ComputeCommandEncoder *enc, const HcMixPipelines &p, const HcMixWeights &w,
                   MTL::Buffer *streams, const HcMixBuffers &b, float eps) {
    const NormArgs norm_args{kEmbd, eps};
    const EltArgs mul_args{kHc, 0.0F};
    const EltArgs scale_args{kLowRank + kStreams, 1.0F / kStreams};
    const EltArgs silu_args{kLowRank, 0.0F};
    const HcArgs hc_args{kEmbd, kStreams};

    // norm: each stream normalised on its own.
    enc->setComputePipelineState(p.rms_norm);
    enc->setBuffer(streams, 0, 0);
    enc->setBuffer(b.norm, 0, 1);
    enc->setBytes(&norm_args, sizeof(norm_args), 2);
    enc->dispatchThreadgroups(MTL::Size(kStreams, 1, 1), MTL::Size(kNormThreads, 1, 1));

    // hc_norm: times each stream's gamma. One 8192-number vector from here.
    enc->setComputePipelineState(p.mul);
    enc->setBuffer(b.norm, 0, 0);
    enc->setBuffer(w.weights, w.gamma, 1);
    enc->setBuffer(b.hc_norm, 0, 2);
    enc->setBytes(&mul_args, sizeof(mul_args), 3);
    dispatch_elementwise(enc, kHc);

    // lo (rows 0 to 255) and hc_inject (rows 256 to 259) from one matvec, all times 1/4.
    encode_matvec(enc, w.matvec, w.weights, w.down_inject, b.hc_norm, b.lo_inject, kHc,
                  kLowRank + kStreams);
    enc->setComputePipelineState(p.scale);
    enc->setBuffer(b.lo_inject, 0, 0);
    enc->setBuffer(b.lo_inject, 0, 1);
    enc->setBytes(&scale_args, sizeof(scale_args), 2);
    dispatch_elementwise(enc, kLowRank + kStreams);

    // hc_gate: silu(lo), then back up to 8192.
    enc->setComputePipelineState(p.silu);
    enc->setBuffer(b.lo_inject, 0, 0);
    enc->setBuffer(b.lo, 0, 1);
    enc->setBytes(&silu_args, sizeof(silu_args), 2);
    dispatch_elementwise(enc, kLowRank);
    encode_matvec(enc, w.matvec, w.weights, w.up, b.lo, b.gate, kLowRank, kHc);

    // hc_mixed: each stream times sigmoid(its gate), then the mean of the streams.
    enc->setComputePipelineState(p.hc_pre);
    enc->setBuffer(b.hc_norm, 0, 0);
    enc->setBuffer(b.gate, 0, 1);
    enc->setBuffer(b.mixed, 0, 2);
    enc->setBytes(&hc_args, sizeof(hc_args), 3);
    dispatch_elementwise(enc, kEmbd);
}

// Writes the 5 tensors of one build_hc_mix of layer 0, in llama.cpp's order. A second call writes
// them as repeats (norm-0.1 or .2, hc_norm-0.1, ...), so call it in compute order.
void dump_hc_mix(qwen4::Dump &dump, const HcMixBuffers &b) {
    const auto data = [](MTL::Buffer *buf) { return static_cast<const float *>(buf->contents()); };
    dump.write(qwen4::layer_name("norm", 0), data(b.norm), {kStreams, kEmbd});
    dump.write(qwen4::layer_name("hc_norm", 0), data(b.hc_norm), {kHc});
    dump.write(qwen4::layer_name("hc_inject", 0), data(b.lo_inject) + kLowRank, {kStreams});
    dump.write(qwen4::layer_name("hc_gate", 0), data(b.gate), {kHc});
    dump.write(qwen4::layer_name("hc_mixed", 0), data(b.mixed), {kEmbd});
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

// The input token of every step, as dump_llama fed them: the prompt, then each generated token
// but the last (which no step reads).
std::vector<std::uint32_t> input_tokens(const std::filesystem::path &manifest) {
    std::ifstream f(manifest);
    if (!f) {
        throw std::runtime_error("cannot read " + manifest.string());
    }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string json = ss.str();
    std::vector<std::uint32_t> tokens = int_array(json, "prompt_tokens");
    const std::vector<std::uint32_t> gen = int_array(json, "generated_tokens");
    if (!gen.empty()) {
        tokens.insert(tokens.end(), gen.begin(), gen.end() - 1);
    }
    return tokens;
}

int run_bringup(int argc, char **argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: bringup model.gguf refs_dir out_dir\n");
        return 2;
    }
    const std::vector<std::uint32_t> tokens =
        input_tokens(std::filesystem::path(argv[2]) / "manifest.json");
    const File f = File::open(argv[1]);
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
        f.get_uint("qwen4exp.expert_count") != kExperts ||
        f.get_uint("qwen4exp.expert_used_count") != kExpertsUsed ||
        f.get_uint("qwen4exp.ple.ngram_size") != kPleNgram ||
        f.get_uint("qwen4exp.ple.heads_per_ngram") != kPlePerNgram ||
        f.get_uint("qwen4exp.ple.conv_kernel") != kPleTaps ||
        f.get_uint("qwen4exp.embedding_length_per_layer_input") != kPleHeadDim) {
        return qwen4::die("not a qwen4exp model with the expected widths");
    }
    if (f.get_uints("qwen4exp.ple.layers") != std::vector<std::uint64_t>{kPleLayer}) {
        return qwen4::die("qwen4exp.ple.layers is not [1]");
    }
    const std::optional<double> eps = f.get_float("qwen4exp.attention.layer_norm_rms_epsilon");
    if (!eps) {
        return qwen4::die("no qwen4exp.attention.layer_norm_rms_epsilon");
    }
    const Tensor *embd = f.find("token_embd.weight");
    if (embd == nullptr || embd->type != qwen4::gguf::Type::Q8_0 || embd->ne[0] != kEmbd) {
        return qwen4::die("token_embd.weight is not Q8_0 [2048, vocab]");
    }
    const std::uint64_t vocab = embd->ne[1];
    for (const std::uint32_t t : tokens) {
        if (t >= vocab) {
            return qwen4::die(("token " + std::to_string(t) + " is past the vocab").c_str());
        }
    }

    // The n-gram table, 67072 rows in the tiny model and 160003584 in the real one.
    const Tensor *ple_table = f.find("per_layer_token_embd.weight");
    if (ple_table == nullptr || ple_table->type != qwen4::gguf::Type::IQ4_NL ||
        ple_table->ne[0] != kPleHeadDim) {
        return qwen4::die("per_layer_token_embd.weight is not IQ4_NL [128, rows]");
    }
    const PleHash ple_hash = read_ple_hash(f, ple_table->ne[1]);

    // Layer 0's two blends. The attention blend's matrices are Q8_0, the FFN blend's are BF16.
    using qwen4::gguf::Type;
    const Tensor &attn_gamma = need(f, "blk.0.hc_attn_norm.weight", Type::F32, kHc, 1);
    const Tensor &attn_down_inject =
        need(f, "blk.0.hc_attn_down_inject.weight", Type::Q8_0, kHc, kLowRank + kStreams);
    const Tensor &attn_up = need(f, "blk.0.hc_attn_up.weight", Type::Q8_0, kLowRank, kHc);
    const Tensor &ffn_gamma = need(f, "blk.0.hc_ffn_norm.weight", Type::F32, kHc, 1);
    const Tensor &ffn_down_inject =
        need(f, "blk.0.hc_ffn_down_inject.weight", Type::BF16, kHc, kLowRank + kStreams);
    const Tensor &ffn_up = need(f, "blk.0.hc_ffn_up.weight", Type::BF16, kLowRank, kHc);

    // Layer 0's shared expert, a SwiGLU FFN of width 512 with its own 1-row gate.
    const Tensor &shexp_gate_w =
        need(f, "blk.0.ffn_gate_shexp.weight", Type::Q8_0, kEmbd, kShexpFf);
    const Tensor &shexp_up_w = need(f, "blk.0.ffn_up_shexp.weight", Type::Q8_0, kEmbd, kShexpFf);
    const Tensor &shexp_down_w =
        need(f, "blk.0.ffn_down_shexp.weight", Type::Q8_0, kShexpFf, kEmbd);
    const Tensor &shexp_inp_w = need(f, "blk.0.ffn_gate_inp_shexp.weight", Type::F32, kEmbd, 1);
    const Tensor &router_w = need(f, "blk.0.ffn_gate_inp.weight", Type::F32, kEmbd, kExperts);
    const Tensor &exp_gate_w =
        need(f, "blk.0.ffn_gate_exps.weight", Type::Q4_K, kEmbd, kExpertFf, kExperts);
    const Tensor &exp_up_w =
        need(f, "blk.0.ffn_up_exps.weight", Type::Q4_K, kEmbd, kExpertFf, kExperts);
    const Tensor &exp_down_w =
        need(f, "blk.0.ffn_down_exps.weight", Type::Q4_K, kExpertFf, kEmbd, kExperts);

    // Layer 0's DeltaNet. attn_qkv_gate holds the q, k and v rows, then the z rows. ssm_beta_alpha
    // holds one beta row per v head, then one alpha row per v head.
    const Tensor &qkvz_w = need(f, "blk.0.attn_qkv_gate.weight", Type::Q8_0, kEmbd, kQkvz);
    const Tensor &ba_w = need(f, "blk.0.ssm_beta_alpha.weight", Type::BF16, kEmbd, kBetaAlpha);
    const Tensor &dt_w = need(f, "blk.0.ssm_dt.bias", Type::F32, kVHeads, 1);
    const Tensor &a_w = need(f, "blk.0.ssm_a", Type::F32, kVHeads, 1);
    const Tensor &conv_w = need(f, "blk.0.ssm_conv1d.weight", Type::F32, kConvTaps, kQkv);
    const Tensor &ssm_norm_w = need(f, "blk.0.ssm_norm.weight", Type::F32, kHeadDim, 1);
    const Tensor &ssm_out_w = need(f, "blk.0.ssm_out.weight", Type::Q8_0, kInner, kEmbd);
    // Layer 1's PLE. The norm weights and the conv hold the 4 streams end to end.
    const Tensor &ple_key_w = need(f, "blk.1.ple_key.weight", Type::Q8_0, kPleEmbd, kHc);
    const Tensor &ple_value_w = need(f, "blk.1.ple_value.weight", Type::Q8_0, kPleEmbd, kEmbd);
    const Tensor &ple_norm_key_w = need(f, "blk.1.ple_norm_key.weight", Type::F32, kHc, 1);
    const Tensor &ple_norm_query_w = need(f, "blk.1.ple_norm_query.weight", Type::F32, kHc, 1);
    const Tensor &ple_norm_conv_w = need(f, "blk.1.ple_norm_conv.weight", Type::F32, kHc, 1);
    const Tensor &ple_conv_w = need(f, "blk.1.ple_conv1d.weight", Type::BF16, kPleTaps, kHc);
    std::printf("%s: %llu-token vocab, %zu steps\n", f.path.c_str(),
                static_cast<unsigned long long>(vocab), tokens.size());

    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    MTL::Device *device = MTL::CreateSystemDefaultDevice();
    if (device == nullptr) {
        return qwen4::die("no Metal device");
    }
    MTL::ComputePipelineState *embed = qwen4::make_pipeline(device, "embed.metal", "embed_q8_0");
    MTL::ComputePipelineState *rms_norm =
        qwen4::make_pipeline(device, "rms_norm.metal", "rms_norm");
    MTL::ComputePipelineState *mul = qwen4::make_pipeline(device, "elementwise.metal", "mul_f32");
    MTL::ComputePipelineState *scale =
        qwen4::make_pipeline(device, "elementwise.metal", "scale_f32");
    MTL::ComputePipelineState *silu = qwen4::make_pipeline(device, "elementwise.metal", "silu_f32");
    MTL::ComputePipelineState *matvec =
        qwen4::make_pipeline(device, "q8_0_matvec.metal", "q8_0_matvec_r1");
    MTL::ComputePipelineState *hc_pre = qwen4::make_pipeline(device, "hc.metal", "hc_pre_gated");
    MTL::ComputePipelineState *bf16_matvec =
        qwen4::make_pipeline(device, "bf16_matvec.metal", "bf16_matvec_r1");
    MTL::ComputePipelineState *gdn_gates =
        qwen4::make_pipeline(device, "deltanet.metal", "gdn_gates");
    MTL::ComputePipelineState *gdn_conv =
        qwen4::make_pipeline(device, "deltanet.metal", "gdn_conv");
    MTL::ComputePipelineState *gdn_recurrent =
        qwen4::make_pipeline(device, "deltanet.metal", "gdn_recurrent");
    MTL::ComputePipelineState *gdn_out_gate =
        qwen4::make_pipeline(device, "deltanet.metal", "gdn_out_gate");
    MTL::ComputePipelineState *hc_post = qwen4::make_pipeline(device, "hc.metal", "hc_post");
    MTL::ComputePipelineState *swiglu =
        qwen4::make_pipeline(device, "elementwise.metal", "swiglu_f32");
    MTL::ComputePipelineState *f32_matvec =
        qwen4::make_pipeline(device, "f32_matvec.metal", "f32_matvec");
    MTL::ComputePipelineState *shexp_gate = qwen4::make_pipeline(device, "ffn.metal", "shexp_gate");
    MTL::ComputePipelineState *moe_router = qwen4::make_pipeline(device, "ffn.metal", "moe_router");
    MTL::ComputePipelineState *expert_matvec =
        qwen4::make_pipeline(device, "q4k_matvec.metal", "q4k_matvec_id");
    MTL::ComputePipelineState *moe_combine =
        qwen4::make_pipeline(device, "ffn.metal", "moe_combine");
    MTL::ComputePipelineState *ple_lookup = qwen4::make_pipeline(device, "ple.metal", "ple_lookup");
    MTL::ComputePipelineState *ple_gate_value =
        qwen4::make_pipeline(device, "ple.metal", "ple_gate");
    MTL::ComputePipelineState *ple_conv = qwen4::make_pipeline(device, "ple.metal", "ple_conv");
    const std::vector<MTL::ComputePipelineState *> pipelines{
        embed,          rms_norm,     mul,           scale,       silu,
        matvec,         hc_pre,       bf16_matvec,   gdn_gates,   gdn_conv,
        gdn_recurrent,  gdn_out_gate, hc_post,       swiglu,      f32_matvec,
        shexp_gate,     moe_router,   expert_matvec, moe_combine, ple_lookup,
        ple_gate_value, ple_conv};
    if (std::ranges::find(pipelines, nullptr) != pipelines.end()) {
        return 1;
    }
    MTL::CommandQueue *queue = device->newCommandQueue();
    MTL::Buffer *weights = qwen4::new_no_copy_buffer(device, f.map.data(), f.map.mapped_size());
    MTL::Buffer *token = device->newBuffer(sizeof(std::uint32_t), MTL::ResourceStorageModeShared);
    const auto floats = [device](std::uint32_t n) {
        return device->newBuffer(std::size_t{n} * sizeof(float), MTL::ResourceStorageModeShared);
    };
    MTL::Buffer *x = floats(kEmbd);
    MTL::Buffer *streams = floats(kHc);
    MTL::Buffer *ple_row_ids = device->newBuffer(std::size_t{kPleHeads} * sizeof(std::uint32_t),
                                                 MTL::ResourceStorageModeShared);
    MTL::Buffer *ple_embd = floats(kPleEmbd);
    MTL::Buffer *ple_key = floats(kHc);
    MTL::Buffer *ple_value = floats(kEmbd);
    MTL::Buffer *ple_key_norm = floats(kHc);
    MTL::Buffer *ple_query = floats(kHc); // the streams, normed
    MTL::Buffer *ple_gate = floats(kStreams);
    MTL::Buffer *ple_gated = floats(kHc);
    MTL::Buffer *ple_conv_in = floats(kHc); // the gated value, normed
    // note(johnkimec): the third state kept between tokens, zero at the start like the other two.
    MTL::Buffer *ple_hist = floats(kHc * kPleHist);
    MTL::Buffer *ple_conv_out = floats(kHc);
    // note(johnkimec): the streams with PLE added, layer 1's input. its own buffer, since l_last-0
    // is dumped from streams after the whole step has run.
    MTL::Buffer *ple_streams = floats(kHc);
    const auto mix_buffers = [&floats]() {
        return HcMixBuffers{floats(kHc),      floats(kHc), floats(kLowRank + kStreams),
                            floats(kLowRank), floats(kHc), floats(kEmbd)};
    };
    const HcMixBuffers attn_mix = mix_buffers();
    const HcMixBuffers ffn_mix = mix_buffers();
    MTL::Buffer *qkvz = floats(kQkvz);
    MTL::Buffer *ba = floats(kBetaAlpha);
    MTL::Buffer *beta = floats(kVHeads);
    MTL::Buffer *a_softplus = floats(kVHeads);
    MTL::Buffer *gdn_gate = floats(kVHeads);
    // note(johnkimec): the first state kept between tokens. shared storage starts zeroed, as
    // llama.cpp's conv state does at the start of a sequence.
    MTL::Buffer *conv_state = floats(kQkv * kConvState);
    MTL::Buffer *conv_raw = floats(kQkv);
    MTL::Buffer *conv_out = floats(kQkv);
    MTL::Buffer *qk_norm = floats(kQk);
    // note(johnkimec): the second state kept between tokens, zero at the start like the conv
    // window.
    MTL::Buffer *gdn_state = floats(kState);
    MTL::Buffer *attn_out = floats(kInner);
    MTL::Buffer *attn_norm = floats(kInner);
    MTL::Buffer *final_out = floats(kInner);
    MTL::Buffer *block_out = floats(kEmbd);
    // note(johnkimec): two buffers for the streams, alternating per block. the attention block
    // reads streams and writes combined (hc_combine-0), the FFN reads combined and writes streams
    // (l_last-0, which is what build_cvec renames the FFN's own hc_combine to).
    MTL::Buffer *combined = floats(kHc);
    MTL::Buffer *sh_gate = floats(kShexpFf);
    MTL::Buffer *sh_up = floats(kShexpFf);
    MTL::Buffer *sh_swiglu = floats(kShexpFf);
    MTL::Buffer *sh_out = floats(kEmbd);
    MTL::Buffer *sh_inp = floats(2); // shared_expert_gate, then its sigmoid
    MTL::Buffer *sh_gated = floats(kEmbd);
    MTL::Buffer *router_logits = floats(kExperts);
    MTL::Buffer *router_probs = floats(kExperts);
    MTL::Buffer *expert_ids = floats(kExpertsUsed); // uint32 expert numbers, best first
    // The chosen probs, their sum, the clamped sum, then the chosen probs over the clamped sum.
    MTL::Buffer *expert_w = floats((2 * kExpertsUsed) + 2);
    // One row per chosen expert, best first.
    MTL::Buffer *exp_gate = floats(kExpertsUsed * kExpertFf);
    MTL::Buffer *exp_up = floats(kExpertsUsed * kExpertFf);
    MTL::Buffer *exp_swiglu = floats(kExpertsUsed * kExpertFf);
    MTL::Buffer *exp_down = floats(kExpertsUsed * kEmbd);
    MTL::Buffer *exp_weighted = floats(kExpertsUsed * kEmbd);
    MTL::Buffer *moe_out = floats(kEmbd);
    MTL::Buffer *ffn_out = floats(kEmbd);
    const std::vector<MTL::Buffer *> buffers{weights,
                                             token,
                                             x,
                                             streams,
                                             ple_row_ids,
                                             ple_embd,
                                             ple_key,
                                             ple_value,
                                             ple_key_norm,
                                             ple_query,
                                             ple_gate,
                                             ple_gated,
                                             ple_conv_in,
                                             ple_hist,
                                             ple_conv_out,
                                             ple_streams,
                                             attn_mix.norm,
                                             attn_mix.hc_norm,
                                             attn_mix.lo_inject,
                                             attn_mix.lo,
                                             attn_mix.gate,
                                             attn_mix.mixed,
                                             ffn_mix.norm,
                                             ffn_mix.hc_norm,
                                             ffn_mix.lo_inject,
                                             ffn_mix.lo,
                                             ffn_mix.gate,
                                             ffn_mix.mixed,
                                             qkvz,
                                             ba,
                                             beta,
                                             a_softplus,
                                             gdn_gate,
                                             conv_state,
                                             conv_raw,
                                             conv_out,
                                             qk_norm,
                                             gdn_state,
                                             attn_out,
                                             attn_norm,
                                             final_out,
                                             block_out,
                                             combined,
                                             sh_gate,
                                             sh_up,
                                             sh_swiglu,
                                             sh_out,
                                             sh_inp,
                                             sh_gated,
                                             router_logits,
                                             router_probs,
                                             expert_ids,
                                             expert_w,
                                             exp_gate,
                                             exp_up,
                                             exp_swiglu,
                                             exp_down,
                                             exp_weighted,
                                             moe_out,
                                             ffn_out};
    if (std::ranges::find(buffers, nullptr) != buffers.end()) {
        return qwen4::die("buffer allocation failed");
    }

    const EmbedArgs embed_args{kEmbd, kStreams};
    const PleLookupArgs ple_lookup_args{kPleHeadDim};
    const NormArgs stream_norm_args{kEmbd, static_cast<float>(*eps)};
    const EltArgs stream_mul_args{kHc, 0.0F};
    const PleGateArgs ple_gate_args{kEmbd, 1.0F / std::sqrt(static_cast<float>(kEmbd)), kPleMinAbs};
    const PleConvArgs ple_conv_args{kHc};
    const HcMixPipelines mix_pipelines{rms_norm, mul, scale, silu, hc_pre};
    const HcMixWeights attn_mix_w{weights, attn_gamma.offset, attn_down_inject.offset,
                                  attn_up.offset, matvec};
    const HcMixWeights ffn_mix_w{weights, ffn_gamma.offset, ffn_down_inject.offset, ffn_up.offset,
                                 bf16_matvec};
    const GateArgs gate_args{kVHeads};
    const ConvArgs conv_args{kQkv};
    // note(johnkimec): llama.cpp's L2 norm is rms_norm with eps / 128 then times 1 / sqrt(128)
    // (build_gdn_l2_norm in src/models/models.h), which is x / sqrt(sum(x^2) + eps).
    const NormArgs l2_args{kHeadDim, static_cast<float>(*eps) / static_cast<float>(kHeadDim)};
    const EltArgs l2_scale_args{kQk, 1.0F / std::sqrt(static_cast<float>(kHeadDim))};
    const RecurrentArgs recurrent_args{kVHeads, kKHeads,
                                       1.0F / std::sqrt(static_cast<float>(kHeadDim))};
    const NormArgs head_norm_args{kHeadDim, static_cast<float>(*eps)};
    const OutGateArgs out_gate_args{kInner, kHeadDim};
    const HcArgs post_args{kEmbd, kStreams};
    const EltArgs swiglu_args{kShexpFf, 0.0F};
    const EltArgs shexp_gate_args{kEmbd, 0.0F};
    const RouterArgs router_args{kExperts, kExpertsUsed, kMinWeightSum};
    const EltArgs exp_swiglu_args{kExpertsUsed * kExpertFf, 0.0F};
    const CombineArgs combine_args{kEmbd, kExpertsUsed};
    // y[s] = W[expert_ids[s]] x[s] for the 8 chosen experts, x_stride floats between slots' x.
    const auto encode_experts = [&](MTL::ComputeCommandEncoder *enc, const Tensor &w,
                                    MTL::Buffer *in, MTL::Buffer *out, std::uint32_t x_stride) {
        const ExpertArgs args{static_cast<std::uint32_t>(w.ne[0]),
                              static_cast<std::uint32_t>(w.ne[1]), x_stride,
                              static_cast<std::uint32_t>(w.nbytes / w.ne[2])};
        enc->setComputePipelineState(expert_matvec);
        enc->setBuffer(weights, w.offset, 0);
        enc->setBuffer(in, 0, 1);
        enc->setBuffer(out, 0, 2);
        enc->setBuffer(expert_ids, 0, 3);
        enc->setBytes(&args, sizeof(args), 4);
        enc->dispatchThreadgroups(
            MTL::Size((args.n_rows + kSimdGroups - 1) / kSimdGroups, kExpertsUsed, 1),
            MTL::Size(NS::UInteger{kSimdGroups} * kSimdWidth, 1, 1));
    };
    // build_ple's grouped_norm: out = each stream of in RMS-normed on its own, times w.
    const auto encode_grouped_norm = [&](MTL::ComputeCommandEncoder *enc, const Tensor &w,
                                         MTL::Buffer *in, MTL::Buffer *out) {
        enc->setComputePipelineState(rms_norm);
        enc->setBuffer(in, 0, 0);
        enc->setBuffer(out, 0, 1);
        enc->setBytes(&stream_norm_args, sizeof(stream_norm_args), 2);
        enc->dispatchThreadgroups(MTL::Size(kStreams, 1, 1), MTL::Size(kNormThreads, 1, 1));
        enc->setComputePipelineState(mul);
        enc->setBuffer(out, 0, 0);
        enc->setBuffer(weights, w.offset, 1);
        enc->setBuffer(out, 0, 2);
        enc->setBytes(&stream_mul_args, sizeof(stream_mul_args), 3);
        dispatch_elementwise(enc, kHc);
    };
    const qwen4::Encode encode = [&](MTL::ComputeCommandEncoder *enc) {
        // Embedding: x, and the streams as 4 copies of it (hc_init).
        enc->setComputePipelineState(embed);
        enc->setBuffer(weights, embd->offset, 0);
        enc->setBuffer(token, 0, 1);
        enc->setBuffer(x, 0, 2);
        enc->setBuffer(streams, 0, 3);
        enc->setBytes(&embed_args, sizeof(embed_args), 4);
        enc->dispatchThreads(MTL::Size(kEmbd, 1, 1), MTL::Size(256, 1, 1));

        // ple_embd: the 16 rows picked by the n-gram hash. Layer 1 reads it.
        enc->setComputePipelineState(ple_lookup);
        enc->setBuffer(weights, ple_table->offset, 0);
        enc->setBuffer(ple_row_ids, 0, 1);
        enc->setBuffer(ple_embd, 0, 2);
        enc->setBytes(&ple_lookup_args, sizeof(ple_lookup_args), 3);
        dispatch_elementwise(enc, kPleEmbd);

        // The attention blend: norm-0, hc_norm-0, hc_inject-0, hc_gate-0, hc_mixed-0.
        encode_hc_mix(enc, mix_pipelines, attn_mix_w, streams, attn_mix, static_cast<float>(*eps));

        // DeltaNet projections. q, k, v and z from one Q8_0 matvec, beta and alpha from one BF16
        // matvec, both reading hc_mixed-0.
        encode_matvec(enc, matvec, weights, qkvz_w.offset, attn_mix.mixed, qkvz, kEmbd, kQkvz);
        encode_matvec(enc, bf16_matvec, weights, ba_w.offset, attn_mix.mixed, ba, kEmbd,
                      kBetaAlpha);

        // beta_sigmoid-0, a_softplus-0 and gate-0, one thread per v head.
        enc->setComputePipelineState(gdn_gates);
        enc->setBuffer(ba, 0, 0);
        enc->setBuffer(weights, dt_w.offset, 1);
        enc->setBuffer(weights, a_w.offset, 2);
        enc->setBuffer(beta, 0, 3);
        enc->setBuffer(a_softplus, 0, 4);
        enc->setBuffer(gdn_gate, 0, 5);
        enc->setBytes(&gate_args, sizeof(gate_args), 6);
        dispatch_elementwise(enc, kVHeads);

        // conv_output_raw-0 and conv_output_silu-0 from the conv window, which moves on by one.
        enc->setComputePipelineState(gdn_conv);
        enc->setBuffer(qkvz, 0, 0);
        enc->setBuffer(weights, conv_w.offset, 1);
        enc->setBuffer(conv_state, 0, 2);
        enc->setBuffer(conv_raw, 0, 3);
        enc->setBuffer(conv_out, 0, 4);
        enc->setBytes(&conv_args, sizeof(conv_args), 5);
        dispatch_elementwise(enc, kQkv);

        // q_conv_predelta-0 and k_conv_predelta-0: each q and k head scaled to unit length. q and
        // k sit next to each other, so one dispatch covers all 32 heads.
        enc->setComputePipelineState(rms_norm);
        enc->setBuffer(conv_out, 0, 0);
        enc->setBuffer(qk_norm, 0, 1);
        enc->setBytes(&l2_args, sizeof(l2_args), 2);
        enc->dispatchThreadgroups(MTL::Size(kQk / kHeadDim, 1, 1), MTL::Size(kHeadDim, 1, 1));
        enc->setComputePipelineState(scale);
        enc->setBuffer(qk_norm, 0, 0);
        enc->setBuffer(qk_norm, 0, 1);
        enc->setBytes(&l2_scale_args, sizeof(l2_scale_args), 2);
        dispatch_elementwise(enc, kQk);

        // attn_output-0 and the state moved on in place (new_state-0). One SIMD group per state
        // row, 32 heads x 128 rows.
        enc->setComputePipelineState(gdn_recurrent);
        enc->setBuffer(qk_norm, 0, 0);
        enc->setBuffer(qk_norm, std::size_t{kQ} * sizeof(float), 1);
        enc->setBuffer(conv_out, std::size_t{kQk} * sizeof(float), 2);
        enc->setBuffer(gdn_gate, 0, 3);
        enc->setBuffer(beta, 0, 4);
        enc->setBuffer(gdn_state, 0, 5);
        enc->setBuffer(attn_out, 0, 6);
        enc->setBytes(&recurrent_args, sizeof(recurrent_args), 7);
        enc->dispatchThreadgroups(MTL::Size(kInner / kSimdGroups, 1, 1),
                                  MTL::Size(NS::UInteger{kSimdGroups} * kSimdWidth, 1, 1));

        // norm-0.1: each head of attn_output RMS-normed on its own.
        enc->setComputePipelineState(rms_norm);
        enc->setBuffer(attn_out, 0, 0);
        enc->setBuffer(attn_norm, 0, 1);
        enc->setBytes(&head_norm_args, sizeof(head_norm_args), 2);
        enc->dispatchThreadgroups(MTL::Size(kVHeads, 1, 1), MTL::Size(kHeadDim, 1, 1));

        // final_output-0: times ssm_norm, times sigmoid(z).
        enc->setComputePipelineState(gdn_out_gate);
        enc->setBuffer(attn_norm, 0, 0);
        enc->setBuffer(weights, ssm_norm_w.offset, 1);
        enc->setBuffer(qkvz, std::size_t{kQkv} * sizeof(float), 2);
        enc->setBuffer(final_out, 0, 3);
        enc->setBytes(&out_gate_args, sizeof(out_gate_args), 4);
        dispatch_elementwise(enc, kInner);

        // linear_attn_out-0: back to the hidden size.
        encode_matvec(enc, matvec, weights, ssm_out_w.offset, final_out, block_out, kInner, kEmbd);

        // hc_combine-0: the block output added into each stream, weighted by hc_inject-0.
        enc->setComputePipelineState(hc_post);
        enc->setBuffer(streams, 0, 0);
        enc->setBuffer(block_out, 0, 1);
        enc->setBuffer(attn_mix.lo_inject, std::size_t{kLowRank} * sizeof(float), 2);
        enc->setBuffer(combined, 0, 3);
        enc->setBytes(&post_args, sizeof(post_args), 4);
        dispatch_elementwise(enc, kHc);

        // The FFN blend on hc_combine-0: norm-0.2, hc_norm-0.1, hc_inject-0.1, hc_gate-0.1,
        // hc_mixed-0.1.
        encode_hc_mix(enc, mix_pipelines, ffn_mix_w, combined, ffn_mix, static_cast<float>(*eps));

        // Shared expert on hc_mixed-0.1: ffn_gate-0 and ffn_up-0 (2048 -> 512), ffn_swiglu-0,
        // ffn_shexp-0 (512 -> 2048).
        encode_matvec(enc, matvec, weights, shexp_gate_w.offset, ffn_mix.mixed, sh_gate, kEmbd,
                      kShexpFf);
        encode_matvec(enc, matvec, weights, shexp_up_w.offset, ffn_mix.mixed, sh_up, kEmbd,
                      kShexpFf);
        enc->setComputePipelineState(swiglu);
        enc->setBuffer(sh_gate, 0, 0);
        enc->setBuffer(sh_up, 0, 1);
        enc->setBuffer(sh_swiglu, 0, 2);
        enc->setBytes(&swiglu_args, sizeof(swiglu_args), 3);
        dispatch_elementwise(enc, kShexpFf);
        encode_matvec(enc, matvec, weights, shexp_down_w.offset, sh_swiglu, sh_out, kShexpFf,
                      kEmbd);

        // shared_expert_gate-0 (one number), its sigmoid, and ffn_shexp_gated-0.
        encode_matvec(enc, f32_matvec, weights, shexp_inp_w.offset, ffn_mix.mixed, sh_inp, kEmbd,
                      1);
        enc->setComputePipelineState(shexp_gate);
        enc->setBuffer(sh_out, 0, 0);
        enc->setBuffer(sh_inp, 0, 1);
        enc->setBuffer(sh_inp, sizeof(float), 2);
        enc->setBuffer(sh_gated, 0, 3);
        enc->setBytes(&shexp_gate_args, sizeof(shexp_gate_args), 4);
        dispatch_elementwise(enc, kEmbd);

        // MoE router on hc_mixed-0.1: ffn_moe_logits-0 (2048 -> 16), ffn_moe_probs-0, the 8 best
        // experts, ffn_moe_weights-0, its sum (clamped) and ffn_moe_weights_norm-0.
        encode_matvec(enc, f32_matvec, weights, router_w.offset, ffn_mix.mixed, router_logits,
                      kEmbd, kExperts);
        enc->setComputePipelineState(moe_router);
        enc->setBuffer(router_logits, 0, 0);
        enc->setBuffer(router_probs, 0, 1);
        enc->setBuffer(expert_ids, 0, 2);
        enc->setBuffer(expert_w, 0, 3);
        enc->setBytes(&router_args, sizeof(router_args), 4);
        enc->dispatchThreads(MTL::Size(kSimdWidth, 1, 1), MTL::Size(kSimdWidth, 1, 1));

        // The 8 chosen experts: ffn_moe_gate-0 and ffn_moe_up-0 (2048 -> 512, all on
        // hc_mixed-0.1), ffn_moe_swiglu-0, ffn_moe_down-0 (512 -> 2048, each on its own swiglu).
        encode_experts(enc, exp_gate_w, ffn_mix.mixed, exp_gate, 0);
        encode_experts(enc, exp_up_w, ffn_mix.mixed, exp_up, 0);
        enc->setComputePipelineState(swiglu);
        enc->setBuffer(exp_gate, 0, 0);
        enc->setBuffer(exp_up, 0, 1);
        enc->setBuffer(exp_swiglu, 0, 2);
        enc->setBytes(&exp_swiglu_args, sizeof(exp_swiglu_args), 3);
        dispatch_elementwise(enc, kExpertsUsed * kExpertFf);
        encode_experts(enc, exp_down_w, exp_swiglu, exp_down, kExpertFf);

        // ffn_moe_weighted-0, ffn_moe_out-0, and ffn_out-0 with the shared expert added.
        enc->setComputePipelineState(moe_combine);
        enc->setBuffer(exp_down, 0, 0);
        enc->setBuffer(expert_w, std::size_t{kExpertsUsed + 2} * sizeof(float), 1);
        enc->setBuffer(sh_gated, 0, 2);
        enc->setBuffer(exp_weighted, 0, 3);
        enc->setBuffer(moe_out, 0, 4);
        enc->setBuffer(ffn_out, 0, 5);
        enc->setBytes(&combine_args, sizeof(combine_args), 6);
        dispatch_elementwise(enc, kEmbd);

        // l_last-0: the FFN output added into each stream, weighted by hc_inject-0.1. Back into
        // streams, the input of layer 1.
        enc->setComputePipelineState(hc_post);
        enc->setBuffer(combined, 0, 0);
        enc->setBuffer(ffn_out, 0, 1);
        enc->setBuffer(ffn_mix.lo_inject, std::size_t{kLowRank} * sizeof(float), 2);
        enc->setBuffer(streams, 0, 3);
        enc->setBytes(&post_args, sizeof(post_args), 4);
        dispatch_elementwise(enc, kHc);

        // Layer 1's PLE. The key (2048 -> 8192) and the value (2048 -> 2048) come from ple_embd,
        // the query is l_last-0 itself. Then ple_gate-1 and ple_gated_value-1.
        encode_matvec(enc, matvec, weights, ple_key_w.offset, ple_embd, ple_key, kPleEmbd, kHc);
        encode_matvec(enc, matvec, weights, ple_value_w.offset, ple_embd, ple_value, kPleEmbd,
                      kEmbd);
        encode_grouped_norm(enc, ple_norm_key_w, ple_key, ple_key_norm);
        encode_grouped_norm(enc, ple_norm_query_w, streams, ple_query);
        enc->setComputePipelineState(ple_gate_value);
        enc->setBuffer(ple_key_norm, 0, 0);
        enc->setBuffer(ple_query, 0, 1);
        enc->setBuffer(ple_value, 0, 2);
        enc->setBuffer(ple_gate, 0, 3);
        enc->setBuffer(ple_gated, 0, 4);
        enc->setBytes(&ple_gate_args, sizeof(ple_gate_args), 5);
        enc->dispatchThreadgroups(MTL::Size(kStreams, 1, 1), MTL::Size(kNormThreads, 1, 1));

        // ple_conv_out-1 from the normed gated value and PLE's own history, which moves on by
        // one. Then l_last-0 + (ple_gated_value-1 + ple_conv_out-1), the input of layer 1's blend.
        encode_grouped_norm(enc, ple_norm_conv_w, ple_gated, ple_conv_in);
        enc->setComputePipelineState(ple_conv);
        enc->setBuffer(ple_conv_in, 0, 0);
        enc->setBuffer(weights, ple_conv_w.offset, 1);
        enc->setBuffer(ple_hist, 0, 2);
        enc->setBuffer(streams, 0, 3);
        enc->setBuffer(ple_gated, 0, 4);
        enc->setBuffer(ple_conv_out, 0, 5);
        enc->setBuffer(ple_streams, 0, 6);
        enc->setBytes(&ple_conv_args, sizeof(ple_conv_args), 7);
        dispatch_elementwise(enc, kHc);
    };

    const auto data = [](MTL::Buffer *b) { return static_cast<const float *>(b->contents()); };
    qwen4::Dump dump(argv[3]);
    std::vector<float> conv_state_at(std::size_t{kQkv} * kConvState);
    std::vector<float> state_predelta(kState);
    std::vector<float> ple_state_at(std::size_t{kHc} * kPleHist);
    std::vector<float> hc_init(kHc);
    for (std::size_t step = 0; step < tokens.size(); ++step) {
        std::memcpy(token->contents(), &tokens[step], sizeof(std::uint32_t));
        // note(johnkimec): hashed on the CPU as llama.cpp does. it needs only the token ids, which
        // the CPU has before the step starts.
        const auto rows = ple_rows(ple_hash, std::span(tokens).first(step + 1));
        std::memcpy(ple_row_ids->contents(), rows.data(), sizeof(rows));
        // note(johnkimec): conv_state_at-0 is the window before this token, and the conv kernel
        // moves it on in place, so the dump copy is taken before the run. same for the other two
        // states.
        std::memcpy(conv_state_at.data(), conv_state->contents(),
                    conv_state_at.size() * sizeof(float));
        std::memcpy(state_predelta.data(), gdn_state->contents(),
                    state_predelta.size() * sizeof(float));
        std::memcpy(ple_state_at.data(), ple_hist->contents(), ple_state_at.size() * sizeof(float));
        if (qwen4::run(queue, encode) < 0) {
            return 1;
        }
        dump.step(static_cast<int>(step));
        dump.write("model.input_embed", data(x), {kEmbd});
        dump.write("ple_embd", data(ple_embd), {kPleEmbd});
        // note(johnkimec): hc_init is x copied into the 4 streams. l_last-0 has overwritten
        // streams by now, so the copies are made again here.
        for (std::uint32_t h = 0; h < kStreams; ++h) {
            std::memcpy(&hc_init[std::size_t{h} * kEmbd], x->contents(), kEmbd * sizeof(float));
        }
        dump.write("hc_init", hc_init.data(), {kStreams, kEmbd});
        dump_hc_mix(dump, attn_mix);
        dump.write(qwen4::layer_name("linear_attn_qkvz", 0), data(qkvz), {kQkvz});
        dump.write(qwen4::layer_name("linear_attn_qkv_mixed", 0), data(qkvz), {kQkv});
        dump.write(qwen4::layer_name("z", 0), data(qkvz) + kQkv, {kInner});
        dump.write(qwen4::layer_name("beta_alpha", 0), data(ba), {kBetaAlpha});
        dump.write(qwen4::layer_name("beta", 0), data(ba), {kVHeads, 1});
        dump.write(qwen4::layer_name("alpha", 0), data(ba) + kVHeads, {kVHeads});
        dump.write(qwen4::layer_name("beta_sigmoid", 0), data(beta), {kVHeads, 1});
        dump.write(qwen4::layer_name("a_softplus", 0), data(a_softplus), {kVHeads});
        dump.write(qwen4::layer_name("gate", 0), data(gdn_gate), {kVHeads});
        dump.write(qwen4::layer_name("conv_state_at", 0), conv_state_at.data(), {kQkv, kConvState});
        dump.write(qwen4::layer_name("conv_output_raw", 0), data(conv_raw), {kQkv});
        dump.write(qwen4::layer_name("conv_output_silu", 0), data(conv_out), {kQkv});
        dump.write(qwen4::layer_name("q_conv", 0), data(conv_out), {kKHeads, kHeadDim});
        dump.write(qwen4::layer_name("k_conv", 0), data(conv_out) + kQ, {kKHeads, kHeadDim});
        dump.write(qwen4::layer_name("q_conv_predelta", 0), data(qk_norm), {kKHeads, kHeadDim});
        dump.write(qwen4::layer_name("k_conv_predelta", 0), data(qk_norm) + kQ,
                   {kKHeads, kHeadDim});
        dump.write(qwen4::layer_name("v_conv_predelta", 0), data(conv_out) + kQk,
                   {kVHeads, kHeadDim});
        dump.write(qwen4::layer_name("state_predelta", 0), state_predelta.data(),
                   {kVHeads, kHeadDim, kHeadDim});
        dump.write(qwen4::layer_name("attn_output", 0), data(attn_out), {kVHeads, kHeadDim});
        dump.write(qwen4::layer_name("norm", 0), data(attn_norm), {kVHeads, kHeadDim});
        dump.write(qwen4::layer_name("final_output", 0), data(final_out), {kInner});
        dump.write(qwen4::layer_name("linear_attn_out", 0), data(block_out), {kEmbd});
        dump.write(qwen4::layer_name("hc_combine", 0), data(combined), {kStreams, kEmbd});
        dump_hc_mix(dump, ffn_mix);
        dump.write(qwen4::layer_name("ffn_moe_logits", 0), data(router_logits), {kExperts});
        dump.write(qwen4::layer_name("ffn_moe_probs", 0), data(router_probs), {kExperts});
        dump.write(qwen4::layer_name("ffn_moe_weights", 0), data(expert_w), {kExpertsUsed, 1});
        dump.write(qwen4::layer_name("ffn_moe_weights_sum", 0), data(expert_w) + kExpertsUsed, {1});
        dump.write(qwen4::layer_name("ffn_moe_weights_sum_clamped", 0),
                   data(expert_w) + kExpertsUsed + 1, {1});
        dump.write(qwen4::layer_name("ffn_moe_weights_norm", 0), data(expert_w) + kExpertsUsed + 2,
                   {kExpertsUsed});
        dump.write(qwen4::layer_name("ffn_moe_gate", 0), data(exp_gate), {kExpertsUsed, kExpertFf});
        dump.write(qwen4::layer_name("ffn_moe_up", 0), data(exp_up), {kExpertsUsed, kExpertFf});
        dump.write(qwen4::layer_name("ffn_moe_swiglu", 0), data(exp_swiglu),
                   {kExpertsUsed, kExpertFf});
        dump.write(qwen4::layer_name("ffn_moe_down", 0), data(exp_down), {kExpertsUsed, kEmbd});
        dump.write(qwen4::layer_name("ffn_moe_weighted", 0), data(exp_weighted),
                   {kExpertsUsed, kEmbd});
        dump.write(qwen4::layer_name("ffn_moe_out", 0), data(moe_out), {kEmbd});
        dump.write(qwen4::layer_name("ffn_gate", 0), data(sh_gate), {kShexpFf});
        dump.write(qwen4::layer_name("ffn_up", 0), data(sh_up), {kShexpFf});
        dump.write(qwen4::layer_name("ffn_swiglu", 0), data(sh_swiglu), {kShexpFf});
        dump.write(qwen4::layer_name("ffn_shexp", 0), data(sh_out), {kEmbd});
        dump.write(qwen4::layer_name("shared_expert_gate", 0), data(sh_inp), {1});
        dump.write(qwen4::layer_name("shared_expert_gate_sigmoid", 0), data(sh_inp) + 1, {1});
        dump.write(qwen4::layer_name("ffn_shexp_gated", 0), data(sh_gated), {kEmbd});
        dump.write(qwen4::layer_name("ffn_out", 0), data(ffn_out), {kEmbd});
        dump.write(qwen4::layer_name("l_last", 0), data(streams), {kStreams, kEmbd});
        dump.write(qwen4::layer_name("new_state", 0), data(gdn_state),
                   {kVHeads, kHeadDim, kHeadDim});
        dump.write(qwen4::layer_name("ple_gate", kPleLayer), data(ple_gate), {kStreams, 1});
        dump.write(qwen4::layer_name("ple_gated_value", kPleLayer), data(ple_gated),
                   {kStreams, kEmbd});
        // note(johnkimec): PLE's history is the first conv_state_at of layer 1. the DeltaNet window
        // comes after it, as conv_state_at-1.1.
        dump.write(qwen4::layer_name("conv_state_at", kPleLayer), ple_state_at.data(),
                   {kHc, kPleHist});
        dump.write(qwen4::layer_name("ple_conv_out", kPleLayer), data(ple_conv_out),
                   {kStreams, kEmbd});
    }
    std::printf("wrote %zu steps to %s\n", tokens.size(), argv[3]);

    for (MTL::Buffer *b : buffers) {
        b->release();
    }
    queue->release();
    for (MTL::ComputePipelineState *p : pipelines) {
        p->release();
    }
    device->release();
    pool->release();
    return 0;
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
