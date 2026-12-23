// The engine side of make sampler-check. Draws tokens from the logits in cases.bin and writes them
// as reference/dump_llama/dump_samples.cpp does, which says what is in the file.
//
//   build/release/bin/sampler cases.bin out.txt

#include "sampler.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

template <typename T> T read(std::ifstream &in) {
    T v{};
    in.read(reinterpret_cast<char *>(&v), sizeof(v));
    if (!in) {
        throw std::runtime_error("cut off cases file");
    }
    return v;
}

void run(std::span<char *const> args) {
    std::ifstream in(args[1], std::ios::binary);
    std::ofstream out(args[2]);
    std::chrono::duration<double, std::milli> time{};
    std::size_t n = 0;
    while (in.peek() != std::ifstream::traits_type::eof()) {
        std::vector<float> logits(read<std::uint32_t>(in));
        in.read(reinterpret_cast<char *>(logits.data()),
                static_cast<std::streamsize>(logits.size() * sizeof(float)));
        const auto n_settings = read<std::uint32_t>(in);
        for (std::uint32_t s = 0; s < n_settings; ++s) {
            const auto temperature = read<float>(in);
            const auto top_k = read<std::uint32_t>(in);
            const auto top_p = read<float>(in);
            const auto seed = read<std::uint32_t>(in);
            const auto draws = read<std::uint32_t>(in);
            qwen4::Sampler sampler(
                {.temperature = temperature, .top_k = top_k, .top_p = top_p, .seed = seed});
            const auto start = std::chrono::steady_clock::now();
            for (std::uint32_t i = 0; i < draws; ++i) {
                out << (i > 0 ? " " : "") << sampler.pick(logits);
            }
            time += std::chrono::steady_clock::now() - start;
            n += draws;
            out << '\n';
        }
    }
    out.flush();
    if (!out) {
        throw std::runtime_error("could not write the results");
    }
    std::printf("%.3f ms per token\n", time.count() / static_cast<double>(n));
}

} // namespace

int main(int argc, char **argv) {
    const std::span<char *const> args(argv, static_cast<std::size_t>(argc));
    if (args.size() != 3) {
        std::fprintf(stderr, "usage: sampler cases.bin out.txt\n");
        return 2;
    }
    try {
        run(args);
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
    return 0;
}
