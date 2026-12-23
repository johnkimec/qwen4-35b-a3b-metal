// Run a GGUF through llama.cpp one token at a time and save every named
// intermediate tensor + the logits as .npy. Reference for engine bring-up.
//
//   dump_llama -m models/tiny/tiny-Q4_K_M.gguf -o refs/tiny -p "The capital of France is" -n 16
//   dump_llama -m models/tiny/tiny-bf16.gguf   -o refs/tiny-bf16 --tokens refs/tiny/tokens.txt -n 0
//
// out/
//   manifest.json            model, prompt tokens, generated tokens, n_vocab
//   tokens.txt               prompt token ids, one per line (feed to --tokens / dump_hf.py)
//   step000/<name>.npy       every graph tensor computed while feeding token 0
//   step000/logits.npy       [n_vocab] fp32
//   ...

#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct dump_state {
    fs::path step_dir;
    std::map<std::string, int> seen;  // name -> count this step
    std::regex filter;
    bool use_filter = false;
    std::regex always;
    bool use_always = false;
    bool early = false;  // with --last, a step that is not saved
    std::vector<uint8_t> buf;
    int n_saved = 0;
};

// note(johnkimec): .npy v1.0 = magic, header len, python-dict header padded to 64 bytes, raw data.
// shape is ggml's ne reversed (ne0 is the fastest dim = numpy's last), leading 1s dropped.
static void write_npy(const fs::path & path, const std::vector<float> & data, std::vector<int64_t> shape) {
    while (shape.size() > 1 && shape.front() == 1) {
        shape.erase(shape.begin());
    }
    std::string dims;
    for (size_t i = 0; i < shape.size(); ++i) {
        dims += std::to_string(shape[i]);
        dims += (shape.size() == 1 || i + 1 < shape.size()) ? "," : "";
        if (i + 1 < shape.size()) dims += " ";
    }
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + dims + "), }";
    const size_t total = 10 + header.size() + 1;
    header += std::string((64 - total % 64) % 64, ' ') + "\n";

    std::ofstream f(path, std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    const uint16_t hlen = (uint16_t) header.size();
    f.write((const char *) &hlen, 2);
    f.write(header.data(), header.size());
    f.write((const char *) data.data(), data.size() * sizeof(float));
}

static bool to_f32(const uint8_t * base, const ggml_tensor * t, std::vector<float> & out) {
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) {
        return false;  // ints, quantized: skip
    }
    out.resize(ggml_nelements(t));
    size_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
    for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
    for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
    for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
        const uint8_t * p = base + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1] + i0 * t->nb[0];
        float v;
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(&v, p, 4);
        } else if (t->type == GGML_TYPE_F16) {
            v = ggml_fp16_to_fp32(*(const ggml_fp16_t *) p);
        } else {
            v = ggml_bf16_to_fp32(*(const ggml_bf16_t *) p);
        }
        out[k++] = v;
    }
    return true;
}

// note(johnkimec): keep only tensors the model code named (attn_norm-0, ffn_moe_out-3, ...).
// skip layout ops ("<src> (view)", "(reshaped)", ...) and auto-named node_N/leaf_N: noise.
static bool is_checkpoint(const ggml_tensor * t) {
    const char * n = t->name;
    return n[0] != '\0' && n[0] != ' ' && std::strstr(n, " (") == nullptr &&
           std::strncmp(n, "node_", 5) != 0 && std::strncmp(n, "leaf_", 5) != 0;
}

static bool is_wanted(const dump_state & st, const char * name) {
    if (st.early) {
        return st.use_always && std::regex_search(name, st.always);
    }
    return !st.use_filter || std::regex_search(name, st.filter);
}

static bool eval_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (dump_state *) user_data;
    const bool wanted = is_checkpoint(t) && is_wanted(*st, t->name);
    if (ask) {
        return wanted;
    }
    if (!wanted) {
        return true;
    }

    // note(johnkimec): on Metal the tensor lives in a GPU buffer -> copy to host first.
    const uint8_t * data;
    if (ggml_backend_buffer_is_host(t->buffer)) {
        data = (const uint8_t *) t->data;
    } else {
        st->buf.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, st->buf.data(), 0, ggml_nbytes(t));
        data = st->buf.data();
    }

    std::vector<float> vals;
    if (!to_f32(data, t, vals)) {
        return true;
    }

    // note(johnkimec): a name can show up more than once per graph -> name, name.1, name.2
    std::string name = t->name;
    std::replace(name.begin(), name.end(), '/', '_');
    const int n = st->seen[name]++;
    if (n > 0) {
        name += "." + std::to_string(n);
    }
    write_npy(st->step_dir / (name + ".npy"), vals, {t->ne[3], t->ne[2], t->ne[1], t->ne[0]});
    st->n_saved++;
    return true;
}

static void usage(const char * argv0) {
    fprintf(stderr,
            "usage: %s -m model.gguf -o out_dir (-p prompt | --tokens file) [-n n_predict=16]\n"
            "          [-ngl n_gpu_layers=99] [--filter regex] [--last n [--always regex]]\n"
            "  --last    of the prompt only save the last n steps\n"
            "  --always  but save these tensors at every step\n",
            argv0);
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string model_path, out_dir, prompt, tokens_path, filter, always;
    int n_predict = 16;
    int ngl = 99;
    int last = 0;  // 0 for all
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(argv[0]); exit(1); }
            return argv[++i];
        };
        if      (a == "-m")        model_path  = next();
        else if (a == "-o")        out_dir     = next();
        else if (a == "-p")        prompt      = next();
        else if (a == "--tokens")  tokens_path = next();
        else if (a == "-n")        n_predict   = std::stoi(next());
        else if (a == "-ngl")      ngl         = std::stoi(next());
        else if (a == "--filter")  filter      = next();
        else if (a == "--last")    last        = std::stoi(next());
        else if (a == "--always")  always      = next();
        else { usage(argv[0]); return 1; }
    }
    if (model_path.empty() || out_dir.empty() || prompt.empty() == tokens_path.empty()) {
        usage(argv[0]);
        return 1;
    }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> prompt_tokens;
    if (!tokens_path.empty()) {
        std::ifstream f(tokens_path);
        for (llama_token t; f >> t;) prompt_tokens.push_back(t);
    } else {
        const int n = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), nullptr, 0, true, true);
        prompt_tokens.resize(n);
        llama_tokenize(vocab, prompt.c_str(), prompt.size(), prompt_tokens.data(), n, true, true);
    }
    if (prompt_tokens.empty()) {
        fprintf(stderr, "no prompt tokens\n");
        return 1;
    }

    dump_state st;
    if (!filter.empty()) {
        st.filter = std::regex(filter);
        st.use_filter = true;
    }
    if (!always.empty()) {
        st.always = std::regex(always);
        st.use_always = true;
    }

    // note(johnkimec): batch 1 on purpose. the engine is decode-first, and DeltaNet/attention take
    // a different path for multi-token batches, so the reference must be token-by-token too.
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = prompt_tokens.size() + n_predict + 1;
    cp.n_batch = 1;
    cp.n_ubatch = 1;
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        return 1;
    }

    fs::create_directories(out_dir);
    {
        std::ofstream f(fs::path(out_dir) / "tokens.txt");
        for (auto t : prompt_tokens) f << t << "\n";
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    std::vector<llama_token> generated;
    const int n_steps = (int) prompt_tokens.size() + std::max(0, n_predict - 1);
    llama_token tok = prompt_tokens[0];

    for (int step = 0; step < n_steps; ++step) {
        char dname[32];
        snprintf(dname, sizeof(dname), "step%03d", step);
        st.step_dir = fs::path(out_dir) / dname;
        st.early = last > 0 && step + last < (int) prompt_tokens.size();
        if (!st.early || st.use_always) {
            fs::create_directories(st.step_dir);
        }
        st.seen.clear();
        st.n_saved = 0;

        llama_batch_ext_clear(batch);
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tok);
        const llama_pos pos = step;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, 0, true);

        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
            fprintf(stderr, "decode failed at step %d\n", step);
            return 1;
        }

        const float * logits = llama_get_logits_ith(ctx, -1);
        std::vector<float> lv(logits, logits + n_vocab);
        if (!st.early) {
            write_npy(st.step_dir / "logits.npy", lv, {n_vocab});
        }
        const llama_token argmax = (llama_token) (std::max_element(lv.begin(), lv.end()) - lv.begin());

        fprintf(stderr, "step %3d  in %6d  argmax %6d  tensors %d\n", step, tok, argmax, st.n_saved);

        if (step + 1 < (int) prompt_tokens.size()) {
            tok = prompt_tokens[step + 1];
        } else if ((int) generated.size() < n_predict) {
            generated.push_back(argmax);  // greedy
            tok = argmax;
        }
    }

    {
        std::ofstream f(fs::path(out_dir) / "manifest.json");
        auto list = [](const std::vector<llama_token> & v) {
            std::string s = "[";
            for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
            return s + "]";
        };
        f << "{\n"
          << "  \"model\": \"" << model_path << "\",\n"
          << "  \"n_gpu_layers\": " << ngl << ",\n"
          << "  \"n_vocab\": " << n_vocab << ",\n"
          << "  \"prompt_tokens\": " << list(prompt_tokens) << ",\n"
          << "  \"generated_tokens\": " << list(generated) << "\n"
          << "}\n";
    }

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
