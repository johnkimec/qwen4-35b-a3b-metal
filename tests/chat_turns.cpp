// The engine side of make chat-check. Has the scripted conversations, with the most likely token
// each time, and answers every turn once more with a fresh engine.
//
//   build/release/bin/chat_turns model.gguf scripts.bin out.txt cases.bin
//
// scripts.bin (tests/chat_turns.py) holds per conversation a u32 (1 for thinking, plus 2 if
// earlier answers lose theirs), the system message, the u32 number of turns and what the user says
// in each. cases.bin gets the conversation before every answer, for
// reference/dump_llama/dump_chat.cpp. out.txt gets per turn
//   ids <ids>       the formatted conversation
//   answer <ids>    the answer, with the end token replaced by the word end
//   read <ms>       the time for reading the conversation
//   fresh <0 or 1>  1 if a new engine gives the same answer and ends with the same bytes in all its
//                   states and caches

#include "chat.h"
#include "chat_format.h"
#include "config.h"
#include "engine.h"
#include "generate.h"
#include "gguf.h"
#include "layers.h"
#include "tokenizer.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <iterator>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace {

using namespace qwen4;

struct Script {
    Thinking thinking;
    std::string system;
    std::vector<std::string> turns;
};

std::uint32_t read_number(std::ifstream &f) {
    std::uint32_t n = 0;
    f.read(reinterpret_cast<char *>(&n), sizeof(n));
    if (!f) {
        throw std::runtime_error("cut off scripts file");
    }
    return n;
}

std::string read_text(std::ifstream &f) {
    std::string s(read_number(f), '\0');
    f.read(s.data(), static_cast<std::streamsize>(s.size()));
    return s;
}

std::vector<Script> read_scripts(const char *path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<Script> out;
    while (f.peek() != std::ifstream::traits_type::eof()) {
        Script s;
        const std::uint32_t flags = read_number(f);
        s.thinking = {.on = (flags & 1U) != 0, .earlier = (flags & 2U) == 0};
        s.system = read_text(f);
        s.turns.resize(read_number(f));
        for (std::string &turn : s.turns) {
            turn = read_text(f);
        }
        out.push_back(std::move(s));
    }
    return out;
}

void write_number(std::ofstream &f, std::size_t n) {
    const auto n32 = static_cast<std::uint32_t>(n);
    f.write(reinterpret_cast<const char *>(&n32), sizeof(n32));
}

void write_text(std::ofstream &f, std::string_view s) {
    write_number(f, s.size());
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

std::string_view name(Message::Role role) {
    switch (role) {
    case Message::Role::System:
        return "system";
    case Message::Role::User:
        return "user";
    case Message::Role::Assistant:
        return "assistant";
    }
    throw std::logic_error("unknown role");
}

// The conversation up to a message of the user.
void write_case(std::ofstream &f, std::span<const Message> messages, Thinking thinking) {
    write_number(f, (thinking.on ? 1U : 0U) + (thinking.earlier ? 0U : 2U));
    write_number(f, messages.size());
    for (const Message &m : messages) {
        write_text(f, name(m.role));
        write_text(f, m.content);
        write_text(f, m.thinking);
    }
}

// FNV-1a over every byte that is kept from token to token, 8 bytes at a time.
// note(johnkimec): a list of its own, not the one Engine::reset uses, so that a buffer missing
// there shows up here.
std::uint64_t digest(const Engine &engine) {
    std::vector<MTL::Buffer *> kept{engine.ple().hist};
    for (const Layer &layer : engine.layers()) {
        if (const auto *deltanet = std::get_if<DeltaNetLayer>(&layer)) {
            kept.push_back(deltanet->db.conv_state);
            kept.push_back(deltanet->db.gdn_state);
        } else {
            const QsaBuffers &b = std::get<QsaLayer>(layer).qb;
            kept.insert(kept.end(), {b.k_cache, b.v_cache, b.idx_cache});
        }
    }
    std::uint64_t h = 0xcbf29ce484222325;
    for (MTL::Buffer *b : kept) {
        const auto *words = static_cast<const std::uint64_t *>(b->contents());
        for (std::size_t i = 0; i < b->length() / sizeof(std::uint64_t); ++i) {
            h = (h ^ words[i]) * 0x100000001b3;
        }
    }
    return h;
}

struct Turn {
    std::vector<std::uint32_t> ids; // the formatted conversation
    Generated answer;
    std::uint64_t states = 0; // digest after the answer
};

void run(std::span<char *const> args) {
    const gguf::Model f = gguf::Model::open(args[1]);
    const Config config = read_config(f.meta());
    const Tokenizer tokenizer(f.meta());
    const ChatFormat format(f.meta(), tokenizer);
    std::ofstream out(args[3]);
    std::ofstream cases(args[4], std::ios::binary);

    // One engine for all conversations, which it reads again from the start for each turn.
    std::vector<Turn> turns;
    std::optional<Engine> engine(std::in_place, f, config, EngineOptions{});
    for (const Script &script : read_scripts(args[2])) {
        Chat chat(*engine, tokenizer, format, script.system, script.thinking);
        for (const std::string &text : script.turns) {
            Turn turn{.ids = chat.prompt(text), .answer = {}, .states = 0};
            std::vector<Message> messages = chat.messages();
            messages.push_back({Message::Role::User, text, {}});
            write_case(cases, messages, script.thinking);
            turn.answer =
                chat.say(text, [](std::string_view, bool) {}, [] { return false; }).generated;
            turn.states = digest(*engine);
            std::fprintf(stderr, "%s\n", chat.messages().back().content.c_str());
            turns.push_back(std::move(turn));
        }
    }
    for (const Turn &turn : turns) {
        engine.reset(); // one at a time, the real model takes 33 GB
        engine.emplace(f, config, EngineOptions{});
        const Generated fresh = generate(*engine, tokenizer, turn.ids, {});
        const bool same = fresh.tokens == turn.answer.tokens && fresh.stop == turn.answer.stop &&
                          digest(*engine) == turn.states;
        out << "ids";
        for (const std::uint32_t id : turn.ids) {
            out << ' ' << id;
        }
        out << "\nanswer";
        for (const std::uint32_t id : turn.answer.tokens) {
            out << ' ' << id;
        }
        out << (turn.answer.stop == Stop::End ? " end" : "") << "\nread " << turn.answer.prompt_ms
            << "\nfresh " << same << '\n';
    }
    out.flush();
    cases.flush();
    if (!out || !cases) {
        throw std::runtime_error("could not write the results");
    }
}

} // namespace

int main(int argc, char **argv) {
    const std::span<char *const> args(argv, static_cast<std::size_t>(argc));
    if (args.size() != 5) {
        std::fprintf(stderr, "usage: chat_turns model.gguf scripts.bin out.txt cases.bin\n");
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
