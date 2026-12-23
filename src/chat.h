// A conversation with the model.
#pragma once

#include "chat_format.h"
#include "engine.h"
#include "generate.h"
#include "sampler.h"
#include "tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace qwen4 {

struct Reply {
    Generated generated;
    std::size_t prompt_tokens = 0; // the formatted conversation it answers
    Message message;               // the answer as it stays in the conversation
};

class Chat {
  public:
    // A piece of the answer, whole characters only.
    using OnText = std::function<void(std::string_view text, bool thinking)>;

    // Without a system message if system is empty. Without a sampler the answers are the most
    // likely tokens.
    Chat(Engine &engine, const Tokenizer &tokenizer, const ChatFormat &format, std::string system,
         Thinking thinking, Sampler *sampler = nullptr);

    // The tokens of the formatted conversation if text is said next. The model can answer if they
    // are fewer than the engine's max_tokens.
    [[nodiscard]] std::vector<std::uint32_t> prompt(std::string_view text) const;

    // Says text and generates the answer. Both stay in the conversation, unless it was cancelled
    // before the first token. Throws std::invalid_argument if prompt(text) is too long.
    // note(johnkimec): the states start from zero and the whole conversation is read again. going
    // on from the old states is not possible, since the GPU has already run a step past the end
    // token, which DeltaNet's states cannot undo, and a batch has to start at a multiple of kBatch.
    Reply say(std::string text, const OnText &on_text, const std::function<bool()> &cancelled);

    void clear(); // keeps the system message
    // The longest a conversation can get.
    [[nodiscard]] std::uint32_t max_tokens() const { return engine_.max_tokens(); }
    void set_thinking(bool on) { thinking_.on = on; }
    [[nodiscard]] bool thinking() const { return thinking_.on; }
    [[nodiscard]] const std::vector<Message> &messages() const { return messages_; }

  private:
    Engine &engine_;
    const Tokenizer &tokenizer_;
    const ChatFormat &format_;
    Thinking thinking_;
    Sampler *sampler_;
    std::vector<Message> messages_;
};

} // namespace qwen4
