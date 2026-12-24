#include "chat.h"

#include "unicode.h"

#include <utility>

namespace qwen4 {

Chat::Chat(Engine &engine, const Tokenizer &tokenizer, const ChatFormat &format, std::string system,
           Thinking thinking, Sampler *sampler)
    : engine_(engine), tokenizer_(tokenizer), format_(format), thinking_(thinking),
      sampler_(sampler) {
    if (!system.empty()) {
        messages_.push_back({Message::Role::System, std::move(system), {}});
    }
}

void Chat::clear() {
    const bool system = !messages_.empty() && messages_[0].role == Message::Role::System;
    messages_.resize(system ? 1 : 0);
}

std::vector<std::uint32_t> Chat::prompt(std::string_view text) const {
    std::vector<Message> messages = messages_;
    messages.push_back({Message::Role::User, std::string(text), {}});
    return format_.encode(messages, thinking_);
}

Reply Chat::say(std::string text, const OnText &on_text, const std::function<bool()> &cancelled) {
    const std::vector<std::uint32_t> ids = prompt(text);
    Reply reply{.generated = {}, .prompt_tokens = ids.size(), .message = {}};
    reply.message.role = Message::Role::Assistant;

    // What is kept is what was shown, so that the next turn's text is valid UTF-8 too.
    bool thinking = thinking_.on;
    Utf8Stream stream;
    const auto add = [&](const std::string &piece) {
        if (!piece.empty()) {
            (thinking ? reply.message.thinking : reply.message.content) += piece;
            on_text(piece, thinking);
        }
    };
    reply.generated = generate(engine_, tokenizer_, ids,
                               {.sampler = sampler_,
                                .on_token =
                                    [&](std::uint32_t id) {
                                        if (thinking && id == format_.end_of_thinking()) {
                                            add(stream.finish());
                                            thinking = false;
                                            return;
                                        }
                                        add(stream.push(tokenizer_.piece(id)));
                                    },
                                .cancelled = cancelled,
                                .save_states = true});
    add(stream.finish());
    if (reply.generated.stop != Stop::Cancelled || !reply.generated.tokens.empty()) {
        messages_.push_back({Message::Role::User, std::move(text), {}});
        messages_.push_back(reply.message);
    }
    return reply;
}

} // namespace qwen4
