// llama.cpp's side of make chat-format-check: formats every conversation with the GGUF's chat
// template and turns it into ids, by llama.cpp's own code. Reads only the vocab of the model.
//
//   build/dump_llama/dump_chat model.gguf cases.bin out.txt
//
// cases.bin (tests/chat_format.py) holds per conversation the u32 thinking (0 or 1), the u32 number
// of messages, and per message the role, content and thinking, each as a u32 length and its bytes.
// out.txt gets per conversation
//   text <hex>     the formatted conversation
//   ids <ids>      special tokens inside messages as text, llama-server --no-chat-input-special
//   default <ids>  special tokens inside messages as tokens, llama-server's default

#include "chat.h"
#include "common.h"
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static uint32_t read_u32(std::ifstream & in) {
    uint32_t n = 0;
    in.read((char *) &n, sizeof(n));
    return n;
}

static std::string read_string(std::ifstream & in) {
    std::string s(read_u32(in), '\0');
    in.read(&s[0], (std::streamsize) s.size());
    return s;
}

static std::string hex(const std::string & bytes) {
    static const char * digits = "0123456789abcdef";
    std::string out;
    for (const unsigned char c : bytes) {
        out += digits[c >> 4];
        out += digits[c & 15];
    }
    return out;
}

// As tokenize_chat_prompt in tools/server/server-common.cpp. This vocab adds no BOS or EOS.
static std::string ids_of(const llama_vocab * vocab, const common_chat_prompt & prompt) {
    std::string out;
    for (const auto & part : prompt.parts) {
        for (const llama_token id : common_tokenize(vocab, part.text, false, !part.is_input())) {
            out += ' ' + std::to_string(id);
        }
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: dump_chat model.gguf cases.bin out.txt\n");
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
    if (llama_vocab_get_add_bos(vocab) || llama_vocab_get_add_eos(vocab)) {
        fprintf(stderr, "this vocab adds BOS or EOS\n");
        return 1;
    }
    const auto templates = common_chat_templates_init(model, "");

    std::ifstream cases(argv[2], std::ios::binary);
    std::ofstream out(argv[3]);
    while (cases.peek() != EOF) {
        common_chat_templates_inputs inputs;
        inputs.enable_thinking = read_u32(cases) != 0;
        inputs.add_generation_prompt = true;
        const uint32_t n = read_u32(cases);
        for (uint32_t i = 0; i < n; ++i) {
            common_chat_msg msg;
            msg.role = read_string(cases);
            msg.content = read_string(cases);
            msg.reasoning_content = read_string(cases);
            inputs.messages.push_back(msg);
        }
        const common_chat_prompt prompt = common_chat_templates_apply(templates.get(), inputs).prompt;
        out << "text " << hex(prompt.str()) << "\nids" << ids_of(vocab, prompt) << "\ndefault"
            << ids_of(vocab, common_chat_prompt(prompt.str())) << '\n';
    }
    out.flush();
    const bool ok = out.good();
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 1;
}
