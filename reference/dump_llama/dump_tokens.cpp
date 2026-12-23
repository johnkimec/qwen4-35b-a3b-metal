// llama.cpp's side of make token-check: the ids and the decoded bytes of every case, by llama.cpp's
// own tokenizer. Reads only the vocab of the model.
//
//   build/dump_llama/dump_tokens model.gguf cases.bin out.txt
//
// cases.bin holds a u32 length and that many bytes per case (tests/tokenizer.py). out.txt gets
//   token <id> [end] <hex>   every token of the vocab, end if it ends an answer
//   plain <ids>              each case with special tokens as text, then as tokens (parse)
//   decoded <hex>            those ids as bytes again

#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static std::string hex(const std::string & bytes) {
    static const char * digits = "0123456789abcdef";
    std::string out;
    for (const unsigned char c : bytes) {
        out += digits[c >> 4];
        out += digits[c & 15];
    }
    return out;
}

static std::string decode(const llama_vocab * vocab, const std::vector<llama_token> & ids) {
    std::string out(64, '\0');
    int32_t n = llama_detokenize(vocab, ids.data(), (int32_t) ids.size(), &out[0], (int32_t) out.size(), false, true);
    if (n < 0) {
        out.resize(-n);
        n = llama_detokenize(vocab, ids.data(), (int32_t) ids.size(), &out[0], (int32_t) out.size(), false, true);
    }
    out.resize(n);
    return out;
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: dump_tokens model.gguf cases.bin out.txt\n");
        return 2;
    }
    llama_backend_init();
    llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], params);
    if (model == nullptr) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::ofstream out(argv[3]);
    for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
        out << "token " << id << (llama_vocab_is_eog(vocab, id) ? " end " : " ") << hex(decode(vocab, {id})) << '\n';
    }
    std::ifstream cases(argv[2], std::ios::binary);
    uint32_t len = 0;
    while (cases.read((char *) &len, sizeof(len))) {
        std::string text(len, '\0');
        cases.read(&text[0], len);
        for (const bool parse : {false, true}) {
            std::vector<llama_token> ids(text.size() * 3 + 16);
            // note(johnkimec): add_special as llama.cpp's own programs set it. this vocab adds nothing.
            const int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), ids.data(), (int32_t) ids.size(), true, parse);
            if (n < 0) {
                fprintf(stderr, "llama_tokenize failed\n");
                return 1;
            }
            ids.resize(n);
            out << (parse ? "parse" : "plain");
            for (const llama_token id : ids) {
                out << ' ' << id;
            }
            out << "\ndecoded " << hex(decode(vocab, ids)) << '\n';
        }
    }
    out.flush();
    const bool ok = out.good();
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 1;
}
