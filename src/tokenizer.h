// The tokenizer: text to token ids and back, with the vocab and the merges from the GGUF.
#pragma once

#include "gguf.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace qwen4 {

// What to do with the text of a special token, such as <|im_end|>, inside a text.
enum class Specials : std::uint8_t {
    Plain, // split it like any other text
    Parse, // it becomes that one token
};

// Byte-level BPE as llama.cpp runs it for this model (tokenizer.ggml.model gpt2, pre qwen4). The
// functions name what they follow in its src/llama-vocab.cpp and src/unicode.cpp.
class Tokenizer {
  public:
    // Throws std::runtime_error if the GGUF holds another kind of tokenizer.
    explicit Tokenizer(const gguf::File &f);
    // ids_ points into pieces_.
    Tokenizer(const Tokenizer &) = delete;
    Tokenizer &operator=(const Tokenizer &) = delete;

    // note(johnkimec): a byte that is not valid UTF-8 becomes U+FFFD, as in llama.cpp. so text
    // with such bytes does not come back from its tokens.
    [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text, Specials specials) const;

    // A token's bytes. A special token gives its own text, and an unused one nothing. A character
    // can be spread over several tokens, so the bytes of one alone may not be valid UTF-8.
    [[nodiscard]] std::string_view piece(std::uint32_t id) const { return pieces_.at(id); }
    [[nodiscard]] std::string decode(std::span<const std::uint32_t> ids) const;

    // The tokens after which an answer is over.
    // note(johnkimec): <|im_end|> (248046) is the tokenizer's EOS. the n-gram hash of PLE has an
    // EOS of its own (248044, PleHash in kernel_args.h).
    [[nodiscard]] bool ends_answer(std::uint32_t id) const;

    // The id of a special token. Throws std::runtime_error if there is none with this text.
    [[nodiscard]] std::uint32_t special(std::string_view text) const;

    [[nodiscard]] std::size_t size() const { return pieces_.size(); }

  private:
    struct Merge {
        std::uint32_t rank; // the lowest goes first
        std::uint32_t id;   // of the two joined
    };

    // The two ids a merge joins, as one key.
    static std::uint64_t pair_key(std::uint32_t left, std::uint32_t right) {
        return (std::uint64_t{left} << 32U) | right;
    }

    void encode_text(std::string_view text, std::vector<std::uint32_t> &out) const;
    void encode_word(std::string_view word, std::vector<std::uint32_t> &out) const;

    std::vector<std::string> pieces_;                         // by id
    std::unordered_map<std::string_view, std::uint32_t> ids_; // by piece, into pieces_
    std::unordered_map<std::uint64_t, Merge> merges_;
    std::vector<std::uint32_t> specials_; // longest text first
    std::vector<std::uint32_t> ends_;
};

} // namespace qwen4
