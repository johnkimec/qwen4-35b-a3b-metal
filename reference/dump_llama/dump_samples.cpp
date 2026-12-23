// llama.cpp's side of make sampler-check: draws tokens from given logits with llama.cpp's samplers
// top_k, top_p, temp and dist, in the order of its default chain (common/common.h). Needs no model.
//
//   build/dump_llama/dump_samples cases.bin out.txt
//
// cases.bin (tests/sampler.py) holds per case the u32 number of logits, the logits, the u32 number
// of settings, and per setting the f32 temperature, the u32 top-k, the f32 top-p, the u32 seed and the
// u32 number of draws. out.txt gets the drawn ids, one line per setting.

#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

template <typename T> static T read(std::ifstream & in) {
    T v{};
    in.read((char *) &v, sizeof(v));
    return v;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: dump_samples cases.bin out.txt\n");
        return 2;
    }
    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream out(argv[2]);
    while (in.peek() != EOF) {
        std::vector<float> logits(read<uint32_t>(in));
        in.read((char *) logits.data(), (std::streamsize) (logits.size() * sizeof(float)));
        const uint32_t n_settings = read<uint32_t>(in);
        for (uint32_t s = 0; s < n_settings; ++s) {
            const float temp = read<float>(in);
            const uint32_t top_k = read<uint32_t>(in);
            const float top_p = read<float>(in);
            const uint32_t seed = read<uint32_t>(in);
            const uint32_t draws = read<uint32_t>(in);
            llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(chain, llama_sampler_init_top_k((int32_t) top_k));
            llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p, 0));
            llama_sampler_chain_add(chain, llama_sampler_init_temp(temp));
            llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
            for (uint32_t i = 0; i < draws; ++i) {
                std::vector<llama_token_data> data;
                for (size_t id = 0; id < logits.size(); ++id) {
                    data.push_back({(llama_token) id, logits[id], 0.0f});
                }
                llama_token_data_array all = {data.data(), data.size(), -1, false};
                llama_sampler_apply(chain, &all);
                out << (i ? " " : "") << all.data[all.selected].id;
            }
            out << '\n';
            llama_sampler_free(chain);
        }
    }
    out.flush();
    return out.good() ? 0 : 1;
}
