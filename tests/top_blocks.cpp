// top_blocks: runs the kernel that picks a token's 512 blocks alone, on scores from a file.
// tests/top_blocks.py makes the scores and checks the blocks against NumPy.
//
//   build/release/bin/top_blocks pos row scores.f32 blocks.u32
//
// scores.f32 holds row fp32 scores for each token of a batch that starts at position pos. Writes
// 512 block numbers per token.

#include "config.h"
#include "kernel_args.h"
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

using namespace qwen4;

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

int run_top_blocks(const std::vector<std::string> &args) {
    if (args.size() != 5) {
        std::fprintf(stderr, "usage: top_blocks pos row scores.f32 blocks.u32\n");
        return 2;
    }
    TopArgs a{};
    a.pos = static_cast<std::uint32_t>(std::stoul(args[1]));
    a.row = static_cast<std::uint32_t>(std::stoul(args[2]));
    const std::vector<float> scores = read_floats(args[3]);
    if (a.row == 0 || scores.empty() || scores.size() % a.row != 0) {
        return die("the scores are not whole rows");
    }
    const std::size_t n = scores.size() / a.row;
    if (a.pos < kKeepAll || (a.pos + n) / kIdxBlock > a.row) {
        return die("pos has to be 2048 or more, and a row needs all full blocks of its token");
    }

    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    MTL::Device *device = MTL::CreateSystemDefaultDevice();
    if (device == nullptr) {
        return die("no Metal device");
    }
    MTL::ComputePipelineState *pso = make_pipeline(device, "qsa.metal", "top_blocks");
    if (pso == nullptr) {
        return 1;
    }
    MTL::CommandQueue *queue = device->newCommandQueue();
    const auto mode = MTL::ResourceStorageModeShared;
    MTL::Buffer *x = device->newBuffer(scores.data(), scores.size() * sizeof(float), mode);
    MTL::Buffer *blocks = device->newBuffer(n * kTopBlocks * sizeof(std::uint32_t), mode);
    const double ms = run(queue, [&](MTL::ComputeCommandEncoder *enc) {
        enc->setComputePipelineState(pso);
        enc->setBuffer(x, 0, 0);
        enc->setBuffer(blocks, 0, 1);
        enc->setBytes(&a, sizeof(a), 2);
        enc->dispatchThreadgroups(MTL::Size(n, 1, 1), MTL::Size(kTopThreads, 1, 1));
    });
    if (ms < 0) {
        return 1;
    }
    std::ofstream f(args[4], std::ios::binary);
    f.write(static_cast<const char *>(blocks->contents()),
            static_cast<std::streamsize>(blocks->length()));
    if (!f) {
        return die(("cannot write " + args[4]).c_str());
    }
    for (MTL::Buffer *b : {x, blocks}) {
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
        return run_top_blocks(std::vector<std::string>(argv, argv + argc));
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
