// llama.cpp's side of make chat-format-check and make chat-check: formats every conversation with
// the GGUF's chat template and turns it into ids, by llama.cpp's own code. With n it also answers
// each one, always with the most likely token, until an end token or the conversation has n tokens.
// Without n it reads only the vocab of the model.
//
//   build/dump_llama/dump_chat model.gguf cases.bin out.txt [n]
//
// cases.bin (tests/chat_format.py) holds per conversation a u32 (1 for thinking, plus 2 if earlier
// answers lose theirs), the u32 number of messages, and per message the role, content and thinking, each as a u32 length and its bytes.
// out.txt gets per conversation
//   text <hex>     the formatted conversation
//   ids <ids>      special tokens inside messages as text, llama-server --no-chat-input-special
//   default <ids>  special tokens inside messages as tokens, llama-server's default
//   answer <id>:<logit>:<id>:<logit> ...  with n, each token of the answer to ids and the second
//                  most likely one. The end token is the last one, if it came

#include "chat.h"
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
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
static std::vector<llama_token> tokenize(const llama_vocab * vocab, const common_chat_prompt & prompt) {
    std::vector<llama_token> ids;
    for (const auto & part : prompt.parts) {
        const auto of_part = common_tokenize(vocab, part.text, false, !part.is_input());
        ids.insert(ids.end(), of_part.begin(), of_part.end());
    }
    return ids;
}

static std::string line(const std::vector<llama_token> & ids) {
    std::string out;
    for (const llama_token id : ids) {
        out += ' ' + std::to_string(id);
    }
    return out;
}

// Runs one token, to the logits after it.
static void run(llama_context * ctx, llama_batch_ext * batch, llama_token id, size_t at) {
    llama_batch_ext_clear(batch);
    const int32_t idx = llama_batch_ext_add_token(batch, 0, id);
    const llama_pos pos = (llama_pos) at;
    llama_batch_ext_set_pos(batch, idx, &pos);
    llama_batch_ext_set_output_logits(batch, idx, true);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
        throw std::runtime_error("llama_process failed");
    }
}

// The answer to ids, greedy, as the answer line. n is the limit of both together.
// note(johnkimec): one token at a time, as in dump_llama. for a batch llama.cpp unpacks the weights
// to half. with the prompt in batches of 512 its logits were up to 1.4 off its own one at a time,
// and 3 of the 6 answers of tests/chat_turns.py changed. the engine keeps fp32 in its batches.
static std::string answer(llama_model * model, const std::vector<llama_token> & ids, size_t n) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const llama_token n_vocab = llama_vocab_n_tokens(vocab);
    llama_context_params params = llama_context_default_params();
    params.n_ctx = (uint32_t) n + 1;
    params.n_batch = params.n_ubatch = 1;
    llama_context * ctx = llama_init_from_model(model, params);
    if (ctx == nullptr) {
        throw std::runtime_error("no context");
    }
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    std::string out;
    size_t pos = 0;
    for (const llama_token id : ids) {
        run(ctx, batch, id, pos++);
    }
    while (pos < n) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        const llama_token top = (llama_token) (std::max_element(logits, logits + n_vocab) - logits);
        llama_token second = top == 0 ? 1 : 0;
        for (llama_token id = 0; id < n_vocab; ++id) {
            if (id != top && logits[id] > logits[second]) {
                second = id;
            }
        }
        char text[96];
        snprintf(text, sizeof(text), " %d:%.6f:%d:%.6f", top, logits[top], second, logits[second]);
        out += text;
        if (llama_vocab_is_eog(vocab, top) || ++pos == n) {
            break;
        }
        run(ctx, batch, top, pos - 1);
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    return out;
}

int main(int argc, char ** argv) {
    if (argc != 4 && argc != 5) {
        fprintf(stderr, "usage: dump_chat model.gguf cases.bin out.txt [n]\n");
        return 2;
    }
    const size_t n_answer = argc == 5 ? std::stoul(argv[4]) : 0;
    llama_backend_init();
    llama_model_params params = llama_model_default_params();
    params.vocab_only = n_answer == 0;
    params.n_gpu_layers = 99;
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
        const uint32_t flags = read_u32(cases);
        inputs.enable_thinking = (flags & 1) != 0;
        if ((flags & 2) != 0) {
            inputs.chat_template_kwargs["preserve_thinking"] = "false";
        }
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
        const std::vector<llama_token> ids = tokenize(vocab, prompt);
        out << "text " << hex(prompt.str()) << "\nids" << line(ids) << "\ndefault"
            << line(tokenize(vocab, common_chat_prompt(prompt.str()))) << '\n';
        if (n_answer > 0) {
            out << "answer" << answer(model, ids, n_answer) << '\n';
        }
    }
    out.flush();
    const bool ok = out.good();
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 1;
}
