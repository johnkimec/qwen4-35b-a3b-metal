// The model's chat format: a conversation to the tokens the model reads.
#pragma once

#include "gguf.h"
#include "tokenizer.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace qwen4 {

struct Message {
    enum class Role : std::uint8_t { System, User, Assistant };
    Role role = Role::User;
    std::string content;
    std::string thinking; // of an assistant's message, what it wrote before </think>
};

struct Thinking {
    bool on = true; // the model thinks before it answers
    // Answers before the user's last message keep their thinking (preserve_thinking).
    bool earlier = true;
};

// One stretch of the formatted conversation.
struct ChatPart {
    std::string text;
    bool input = false; // text of a message, not of the format
};

// Formats text messages as the GGUF's chat template does (tokenizer.chat_template), written out in
// C++ since the engine has no Jinja. Tools and images are left out.
//
// A conversation is
//   <|im_start|>system\nReasoning effort is set to high.<|im_end|>\n
//   <|im_start|>user\n...<|im_end|>\n              the same for a system message
//   <|im_start|>assistant\n<think>...</think>...<|im_end|>\n
// and ends with <|im_start|>assistant\n<think> for the model to go on. Without thinking the effort
// is off, and the last line is <|im_start|>assistant\n<think></think>.
//
// The thinking of all earlier answers stays in the conversation, which is the template's default.
// With preserve_thinking false every answer before the user's last message has <think></think>
// instead.
class ChatFormat {
  public:
    // Throws std::runtime_error if the GGUF has another template than the one written out here.
    ChatFormat(const gguf::File &f, const Tokenizer &tokenizer);

    [[nodiscard]] static std::vector<ChatPart> format(std::span<const Message> messages,
                                                      Thinking thinking);

    // The formatted conversation as tokens.
    // note(johnkimec): each part on its own, and special tokens only in the format's own parts. so
    // a message with <|im_end|> in it stays one message. the template's header says the model's own
    // encoder does the same. in llama.cpp it is tokenize_chat_prompt
    // (tools/server/server-common.cpp) with --no-chat-input-special. its default parses special
    // tokens in messages too.
    [[nodiscard]] std::vector<std::uint32_t> encode(std::span<const Message> messages,
                                                    Thinking thinking) const;

    // The token that ends the thinking.
    [[nodiscard]] std::uint32_t end_of_thinking() const { return end_of_thinking_; }

  private:
    const Tokenizer &tokenizer_;
    std::uint32_t end_of_thinking_;
};

} // namespace qwen4
