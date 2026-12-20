// bringup: the engine as it is being built, run on the tiny model one token at a time, with every
// tensor it computes dumped for reference/compare_dump.py. CAR-9.
//
//   build/release/bin/bringup models/tiny/tiny-Q4_K_M.gguf refs/tiny out/tiny
//   uv run python reference/compare_dump.py out/tiny refs/tiny
//
// Feeds the same input tokens as the reference (the prompt, then the generated tokens from
// refs/tiny/manifest.json), one per step. Today it runs the embedding and layer 0's mixer blend
// (build_hc_mix in llama.cpp's src/models/qwen4exp.cpp), all in one command buffer per step.
// Each new kernel adds its stage here, with its output dumped under llama.cpp's name.

#include "dump.h"
#include "gguf.h"
#include "metal_util.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using qwen4::gguf::File;
using qwen4::gguf::Tensor;

// note(johnkimec): widths are the same in the tiny and the real model (CONVENTIONS.md). they move
// to a shared config with the startup check later in CAR-9.
constexpr std::uint32_t kEmbd = 2048;           // hidden size, qwen4exp.embedding_length
constexpr std::uint32_t kStreams = 4;           // residual streams, qwen4exp.hyper_connection.count
constexpr std::uint32_t kLowRank = 256;         // qwen4exp.hyper_connection.low_rank
constexpr std::uint32_t kHc = kStreams * kEmbd; // all streams as one vector, 8192 floats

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

// Same layout as MatvecArgs in q8_0_matvec.metal.
struct MatvecArgs {
    std::uint32_t n_in;
    std::uint32_t n_rows;
};

// Same layout as HcArgs in hc.metal.
struct HcArgs {
    std::uint32_t n_embd;
    std::uint32_t n_streams;
};

// The tensor called name, checked to be type with ne[0] = in and ne[1] = out. Throws if not.
const Tensor &need(const File &f, const std::string &name, qwen4::gguf::Type type, std::uint64_t in,
                   std::uint64_t out) {
    const Tensor *t = f.find(name);
    if (t == nullptr || t->type != type || t->ne[0] != in || t->ne[1] != out || t->ne[2] != 1) {
        throw std::runtime_error(name + " is not " + std::string(qwen4::gguf::type_name(type)) +
                                 " [" + std::to_string(in) + ", " + std::to_string(out) + "]");
    }
    return *t;
}

// One thread per number, for the element-wise kernels. Buffers and args are set by the caller.
void dispatch_elementwise(MTL::ComputeCommandEncoder *enc, std::uint32_t n) {
    enc->dispatchThreads(MTL::Size(n, 1, 1), MTL::Size(std::min(n, kEltThreads), 1, 1));
}

// y = W x with q8_0_matvec_r1, W at offset bytes into weights (n_in in, n_rows out).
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
        f.get_uint("qwen4exp.hyper_connection.low_rank") != kLowRank) {
        return qwen4::die("not a qwen4exp model with the expected widths");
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

    // Layer 0's mixer blend. hc_attn_down_inject holds 256 low-rank down rows, then one inject row
    // per stream.
    using qwen4::gguf::Type;
    const Tensor &hc_gamma = need(f, "blk.0.hc_attn_norm.weight", Type::F32, kHc, 1);
    const Tensor &down_inject =
        need(f, "blk.0.hc_attn_down_inject.weight", Type::Q8_0, kHc, kLowRank + kStreams);
    const Tensor &up = need(f, "blk.0.hc_attn_up.weight", Type::Q8_0, kLowRank, kHc);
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
    const std::vector<MTL::ComputePipelineState *> pipelines{embed, rms_norm, mul,   scale,
                                                             silu,  matvec,   hc_pre};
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
    MTL::Buffer *norm = floats(kHc);
    MTL::Buffer *hc_norm = floats(kHc);
    MTL::Buffer *lo_inject = floats(kLowRank + kStreams);
    MTL::Buffer *lo = floats(kLowRank);
    MTL::Buffer *gate = floats(kHc);
    MTL::Buffer *mixed = floats(kEmbd);
    const std::vector<MTL::Buffer *> buffers{weights, token,     x,  streams, norm,
                                             hc_norm, lo_inject, lo, gate,    mixed};
    if (std::ranges::find(buffers, nullptr) != buffers.end()) {
        return qwen4::die("buffer allocation failed");
    }

    const EmbedArgs embed_args{kEmbd, kStreams};
    const NormArgs norm_args{kEmbd, static_cast<float>(*eps)};
    const EltArgs mul_args{kHc, 0.0F};
    const EltArgs scale_args{kLowRank + kStreams, 1.0F / kStreams};
    const EltArgs silu_args{kLowRank, 0.0F};
    const HcArgs hc_args{kEmbd, kStreams};
    const qwen4::Encode encode = [&](MTL::ComputeCommandEncoder *enc) {
        // Embedding: x, and the streams as 4 copies of it (hc_init).
        enc->setComputePipelineState(embed);
        enc->setBuffer(weights, embd->offset, 0);
        enc->setBuffer(token, 0, 1);
        enc->setBuffer(x, 0, 2);
        enc->setBuffer(streams, 0, 3);
        enc->setBytes(&embed_args, sizeof(embed_args), 4);
        enc->dispatchThreads(MTL::Size(kEmbd, 1, 1), MTL::Size(256, 1, 1));

        // norm-0: each stream normalised on its own.
        enc->setComputePipelineState(rms_norm);
        enc->setBuffer(streams, 0, 0);
        enc->setBuffer(norm, 0, 1);
        enc->setBytes(&norm_args, sizeof(norm_args), 2);
        enc->dispatchThreadgroups(MTL::Size(kStreams, 1, 1), MTL::Size(kNormThreads, 1, 1));

        // hc_norm-0: times each stream's gamma. One 8192-number vector from here.
        enc->setComputePipelineState(mul);
        enc->setBuffer(norm, 0, 0);
        enc->setBuffer(weights, hc_gamma.offset, 1);
        enc->setBuffer(hc_norm, 0, 2);
        enc->setBytes(&mul_args, sizeof(mul_args), 3);
        dispatch_elementwise(enc, kHc);

        // lo (rows 0 to 255) and hc_inject-0 (rows 256 to 259) from one matvec, all times 1/4.
        encode_matvec(enc, matvec, weights, down_inject.offset, hc_norm, lo_inject, kHc,
                      kLowRank + kStreams);
        enc->setComputePipelineState(scale);
        enc->setBuffer(lo_inject, 0, 0);
        enc->setBuffer(lo_inject, 0, 1);
        enc->setBytes(&scale_args, sizeof(scale_args), 2);
        dispatch_elementwise(enc, kLowRank + kStreams);

        // hc_gate-0: silu(lo), then back up to 8192.
        enc->setComputePipelineState(silu);
        enc->setBuffer(lo_inject, 0, 0);
        enc->setBuffer(lo, 0, 1);
        enc->setBytes(&silu_args, sizeof(silu_args), 2);
        dispatch_elementwise(enc, kLowRank);
        encode_matvec(enc, matvec, weights, up.offset, lo, gate, kLowRank, kHc);

        // hc_mixed-0: each stream times sigmoid(its gate), then the mean of the streams.
        enc->setComputePipelineState(hc_pre);
        enc->setBuffer(hc_norm, 0, 0);
        enc->setBuffer(gate, 0, 1);
        enc->setBuffer(mixed, 0, 2);
        enc->setBytes(&hc_args, sizeof(hc_args), 3);
        dispatch_elementwise(enc, kEmbd);
    };

    const auto data = [](MTL::Buffer *b) { return static_cast<const float *>(b->contents()); };
    qwen4::Dump dump(argv[3]);
    for (std::size_t step = 0; step < tokens.size(); ++step) {
        std::memcpy(token->contents(), &tokens[step], sizeof(std::uint32_t));
        if (qwen4::run(queue, encode) < 0) {
            return 1;
        }
        dump.step(static_cast<int>(step));
        dump.write("model.input_embed", data(x), {kEmbd});
        dump.write("hc_init", data(streams), {kStreams, kEmbd});
        dump.write(qwen4::layer_name("norm", 0), data(norm), {kStreams, kEmbd});
        dump.write(qwen4::layer_name("hc_norm", 0), data(hc_norm), {kHc});
        dump.write(qwen4::layer_name("hc_inject", 0), data(lo_inject) + kLowRank, {kStreams});
        dump.write(qwen4::layer_name("hc_gate", 0), data(gate), {kHc});
        dump.write(qwen4::layer_name("hc_mixed", 0), data(mixed), {kEmbd});
    }
    std::printf("wrote 7 tensors per step for %zu steps to %s\n", tokens.size(), argv[3]);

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
