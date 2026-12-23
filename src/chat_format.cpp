#include "chat_format.h"

#include "unicode.h"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>

namespace qwen4 {

namespace {

// FNV-1a of the template that format() follows, 11670 bytes.
constexpr std::uint64_t kTemplateHash = 0xd24d67eb409a8198;

std::uint64_t fnv1a(std::string_view s) {
    std::uint64_t h = 0xcbf29ce484222325;
    for (const char c : s) {
        h = (h ^ static_cast<unsigned char>(c)) * 0x100000001b3;
    }
    return h;
}

// What Jinja's trim takes off (is_unicode_whitespace in llama.cpp's common/jinja/string.cpp).
bool is_trimmed(std::uint32_t c) {
    return char_class(c) == CharClass::Space || (c >= 0x1C && c <= 0x1F);
}

std::string_view trim(std::string_view s) {
    while (!s.empty()) {
        const Utf8Char u = utf8_char(s);
        if (u.bytes == 0 || !is_trimmed(u.c)) {
            break;
        }
        s.remove_prefix(u.bytes);
    }
    std::size_t end = 0; // after the last character that stays
    for (std::size_t at = 0; at < s.size();) {
        const Utf8Char u = utf8_char(s.substr(at));
        at += u.bytes == 0 ? 1 : u.bytes;
        if (u.bytes == 0 || !is_trimmed(u.c)) {
            end = at;
        }
    }
    return s.substr(0, end);
}

// Puts parts together, neighbours of the same kind as one.
class Parts {
  public:
    void format(std::string_view text) { add(text, false); }
    void input(std::string_view text) { add(text, true); }
    std::vector<ChatPart> take() { return std::move(parts_); }

  private:
    void add(std::string_view text, bool input) {
        if (text.empty()) {
            return;
        }
        if (parts_.empty() || parts_.back().input != input) {
            parts_.push_back({{}, input});
        }
        parts_.back().text += text;
    }

    std::vector<ChatPart> parts_;
};

} // namespace

ChatFormat::ChatFormat(const gguf::File &f, const Tokenizer &tokenizer)
    : tokenizer_(tokenizer), end_of_thinking_(tokenizer.special("</think>")) {
    const std::optional<std::string> text = f.get_string("tokenizer.chat_template");
    if (!text || fnv1a(*text) != kTemplateHash) {
        throw std::runtime_error("the GGUF's chat template is not the one this program knows");
    }
}

std::vector<ChatPart> ChatFormat::format(std::span<const Message> messages, Thinking thinking) {
    // The answers before this message lose their thinking. The template's ns.last_user.
    std::size_t last_user = 0;
    for (std::size_t i = 0; i < messages.size() && !thinking.earlier; ++i) {
        if (messages[i].role == Message::Role::User) {
            last_user = i;
        }
    }
    Parts out;
    out.format("<|im_start|>system\nReasoning effort is set to ");
    out.format(thinking.on ? "high" : "off");
    out.format(".<|im_end|>\n");
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const Message &m = messages[i];
        if (m.role != Message::Role::Assistant) {
            out.format("<|im_start|>");
            out.input(m.role == Message::Role::System ? "system" : "user");
            out.format("\n");
            out.input(m.content);
            out.format("<|im_end|>\n");
            continue;
        }
        out.format("<|im_start|>assistant\n<think>");
        if (i >= last_user) {
            out.input(trim(m.thinking));
        }
        out.format("</think>");
        out.input(trim(m.content));
        out.format("<|im_end|>\n");
    }
    out.format("<|im_start|>assistant\n<think>");
    if (!thinking.on) {
        out.format("</think>");
    }
    return out.take();
}

std::vector<std::uint32_t> ChatFormat::encode(std::span<const Message> messages,
                                              Thinking thinking) const {
    std::vector<std::uint32_t> ids;
    for (const ChatPart &part : format(messages, thinking)) {
        const auto of_part =
            tokenizer_.encode(part.text, part.input ? Specials::Plain : Specials::Parse);
        ids.insert(ids.end(), of_part.begin(), of_part.end());
    }
    return ids;
}

} // namespace qwen4
