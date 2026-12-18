// bringup: the engine as it is being built, run on the tiny model one token at a time, with every
// tensor it computes dumped for reference/compare_dump.py. CAR-9.
//
//   build/release/bin/bringup models/tiny/tiny-Q4_K_M.gguf refs/tiny out/tiny
//   uv run python reference/compare_dump.py out/tiny refs/tiny
//
// Feeds the same input tokens as the reference (the prompt, then the generated tokens from
// refs/tiny/manifest.json), one per step. Today it runs the embedding. Each new kernel adds its
// stage here, with its output dumped under llama.cpp's name.

#include "dump.h"
#include "gguf.h"
#include "metal_util.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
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
constexpr std::uint32_t kEmbd = 2048; // hidden size, qwen4exp.embedding_length
constexpr std::uint32_t kStreams = 4; // residual streams, qwen4exp.hyper_connection.count

// Same layout as EmbedArgs in embed.metal.
struct EmbedArgs {
    std::uint32_t n_embd;
    std::uint32_t n_streams;
};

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
        f.get_uint("qwen4exp.hyper_connection.count") != kStreams) {
        return qwen4::die("not a qwen4exp model with the expected widths");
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
    std::printf("%s: %llu-token vocab, %zu steps\n", f.path.c_str(),
                static_cast<unsigned long long>(vocab), tokens.size());

    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    MTL::Device *device = MTL::CreateSystemDefaultDevice();
    if (device == nullptr) {
        return qwen4::die("no Metal device");
    }
    MTL::ComputePipelineState *embed = qwen4::make_pipeline(device, "embed.metal", "embed_q8_0");
    if (embed == nullptr) {
        return 1;
    }
    MTL::CommandQueue *queue = device->newCommandQueue();
    MTL::Buffer *weights = qwen4::new_no_copy_buffer(device, f.map.data(), f.map.mapped_size());
    MTL::Buffer *token = device->newBuffer(sizeof(std::uint32_t), MTL::ResourceStorageModeShared);
    MTL::Buffer *x = device->newBuffer(kEmbd * sizeof(float), MTL::ResourceStorageModeShared);
    MTL::Buffer *streams = device->newBuffer(std::size_t{kStreams} * kEmbd * sizeof(float),
                                             MTL::ResourceStorageModeShared);
    if (weights == nullptr || token == nullptr || x == nullptr || streams == nullptr) {
        return qwen4::die("buffer allocation failed");
    }

    const EmbedArgs args{kEmbd, kStreams};
    const qwen4::Encode encode = [&](MTL::ComputeCommandEncoder *enc) {
        enc->setComputePipelineState(embed);
        enc->setBuffer(weights, embd->offset, 0);
        enc->setBuffer(token, 0, 1);
        enc->setBuffer(x, 0, 2);
        enc->setBuffer(streams, 0, 3);
        enc->setBytes(&args, sizeof(args), 4);
        enc->dispatchThreads(MTL::Size(kEmbd, 1, 1), MTL::Size(256, 1, 1));
    };

    qwen4::Dump dump(argv[3]);
    for (std::size_t step = 0; step < tokens.size(); ++step) {
        std::memcpy(token->contents(), &tokens[step], sizeof(std::uint32_t));
        if (qwen4::run(queue, encode) < 0) {
            return 1;
        }
        dump.step(static_cast<int>(step));
        dump.write("model.input_embed", static_cast<const float *>(x->contents()), {kEmbd});
        dump.write("hc_init", static_cast<const float *>(streams->contents()), {kStreams, kEmbd});
    }
    std::printf("wrote model.input_embed and hc_init for %zu steps to %s\n", tokens.size(),
                argv[3]);

    streams->release();
    x->release();
    token->release();
    weights->release();
    queue->release();
    embed->release();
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
