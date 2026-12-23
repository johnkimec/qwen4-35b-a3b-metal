// The engine side of make chat-format-check. Formats every conversation and writes its text and ids
// in the format of reference/dump_llama/dump_chat.cpp.
//
//   build/release/bin/chat_format model.gguf cases.bin out.txt

#include "chat_format.h"
#include "gguf.h"
#include "tokenizer.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using qwen4::Message;

std::string hex(std::string_view bytes) {
    constexpr std::string_view kDigits = "0123456789abcdef";
    std::string out;
    for (const char c : bytes) {
        const std::uint32_t b = static_cast<unsigned char>(c);
        out += kDigits[b / 16];
        out += kDigits[b % 16];
    }
    return out;
}

// Takes the numbers and strings of cases.bin off its front (tests/chat_format.py).
class Reader {
  public:
    explicit Reader(std::string bytes) : bytes_(std::move(bytes)) {}

    [[nodiscard]] bool done() const { return at_ == bytes_.size(); }

    std::uint32_t number() {
        std::uint32_t n = 0;
        std::memcpy(&n, take(sizeof(n)).data(), sizeof(n));
        return n;
    }

    std::string text() {
        const std::uint32_t n = number();
        return std::string(take(n));
    }

  private:
    std::string_view take(std::size_t n) {
        if (bytes_.size() - at_ < n) {
            throw std::runtime_error("cut off cases file");
        }
        at_ += n;
        return std::string_view(bytes_).substr(at_ - n, n);
    }

    std::string bytes_;
    std::size_t at_ = 0;
};

Message::Role role_of(std::string_view name) {
    if (name == "system") {
        return Message::Role::System;
    }
    if (name == "user") {
        return Message::Role::User;
    }
    if (name == "assistant") {
        return Message::Role::Assistant;
    }
    throw std::runtime_error("unknown role " + std::string(name));
}

void run(std::span<char *const> args) {
    const qwen4::gguf::Model model = qwen4::gguf::Model::open(args[1]);
    const qwen4::Tokenizer tokenizer(model.meta());
    const qwen4::ChatFormat format(model.meta(), tokenizer);

    std::ifstream f(args[2], std::ios::binary);
    Reader cases({std::istreambuf_iterator<char>(f), {}});
    std::ofstream out(args[3]);
    while (!cases.done()) {
        const std::uint32_t flags = cases.number();
        const qwen4::Thinking thinking{.on = (flags & 1U) != 0, .earlier = (flags & 2U) == 0};
        std::vector<Message> messages(cases.number());
        for (Message &m : messages) {
            m.role = role_of(cases.text());
            m.content = cases.text();
            m.thinking = cases.text();
        }
        std::string text;
        for (const qwen4::ChatPart &part : qwen4::ChatFormat::format(messages, thinking)) {
            text += part.text;
        }
        out << "text " << hex(text) << "\nids";
        for (const std::uint32_t id : format.encode(messages, thinking)) {
            out << ' ' << id;
        }
        out << '\n';
    }
    out.flush();
    if (!out) {
        throw std::runtime_error("could not write " + std::string(args[3]));
    }
}

} // namespace

int main(int argc, char **argv) {
    const std::span<char *const> args(argv, static_cast<std::size_t>(argc));
    if (args.size() != 4) {
        std::fprintf(stderr, "usage: chat_format model.gguf cases.bin out.txt\n");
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
