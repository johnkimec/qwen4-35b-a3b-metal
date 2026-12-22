// moe_router: runs the MoE router kernel alone on logits from files. tests/moe_router.py makes the
// logits and checks the results against NumPy.
//
//   build/release/bin/moe_router n_expert n_used min_sum logits.f32 out_dir
//
// logits.f32 holds any number of rows of n_expert fp32 values. Writes probs.f32, weights.f32 and
// ids.u32 to out_dir, one row per row of logits.

#include "metal_util.h"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Same layout as RouterArgs in ffn.metal.
struct RouterArgs {
    std::uint32_t n_expert;
    std::uint32_t n_used;
    float min_sum;
};

std::vector<float> read_floats(const std::filesystem::path &path) {
    std::vector<float> v(std::filesystem::file_size(path) / sizeof(float));
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char *>(v.data()),
           static_cast<std::streamsize>(v.size() * sizeof(float)));
    if (!f) {
        throw std::runtime_error("cannot read " + path.string());
    }
    return v;
}

void write_buffer(const std::filesystem::path &path, MTL::Buffer *b) {
    std::ofstream f(path, std::ios::binary);
    f.write(static_cast<const char *>(b->contents()), static_cast<std::streamsize>(b->length()));
    if (!f) {
        throw std::runtime_error("cannot write " + path.string());
    }
}

int run_router(const std::vector<std::string> &args) {
    if (args.size() != 6) {
        std::fprintf(stderr, "usage: moe_router n_expert n_used min_sum logits.f32 out_dir\n");
        return 2;
    }
    const RouterArgs a{static_cast<std::uint32_t>(std::stoul(args[1])),
                       static_cast<std::uint32_t>(std::stoul(args[2])), std::stof(args[3])};
    const std::vector<float> logits = read_floats(args[4]);
    const std::filesystem::path out = args[5];
    if (a.n_expert == 0 || logits.empty() || logits.size() % a.n_expert != 0) {
        return qwen4::die("the logits are not whole rows");
    }
    const std::size_t rows = logits.size() / a.n_expert;
    const std::size_t n_weights = (2 * std::size_t{a.n_used}) + 2;

    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    MTL::Device *device = MTL::CreateSystemDefaultDevice();
    if (device == nullptr) {
        return qwen4::die("no Metal device");
    }
    MTL::ComputePipelineState *pso = qwen4::make_pipeline(device, "ffn.metal", "moe_router");
    if (pso == nullptr) {
        return 1;
    }
    MTL::CommandQueue *queue = device->newCommandQueue();
    const auto mode = MTL::ResourceStorageModeShared;
    MTL::Buffer *x = device->newBuffer(logits.data(), logits.size() * sizeof(float), mode);
    MTL::Buffer *probs = device->newBuffer(logits.size() * sizeof(float), mode);
    MTL::Buffer *ids = device->newBuffer(rows * a.n_used * sizeof(std::uint32_t), mode);
    MTL::Buffer *weights = device->newBuffer(rows * n_weights * sizeof(float), mode);
    const double ms = qwen4::run(queue, [&](MTL::ComputeCommandEncoder *enc) {
        enc->setComputePipelineState(pso);
        for (std::size_t r = 0; r < rows; ++r) {
            enc->setBuffer(x, r * a.n_expert * sizeof(float), 0);
            enc->setBuffer(probs, r * a.n_expert * sizeof(float), 1);
            enc->setBuffer(ids, r * a.n_used * sizeof(std::uint32_t), 2);
            enc->setBuffer(weights, r * n_weights * sizeof(float), 3);
            enc->setBytes(&a, sizeof(a), 4);
            enc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(32, 1, 1));
        }
    });
    if (ms < 0) {
        return 1;
    }
    write_buffer(out / "probs.f32", probs);
    write_buffer(out / "ids.u32", ids);
    write_buffer(out / "weights.f32", weights);
    for (MTL::Buffer *b : {x, probs, ids, weights}) {
        b->release();
    }
    queue->release();
    pso->release();
    device->release();
    pool->release();
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    try {
        return run_router(std::vector<std::string>(argv, argv + argc));
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
