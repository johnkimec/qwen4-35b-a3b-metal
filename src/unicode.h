// UTF-8 and the character classes the tokenizer splits text by.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace qwen4 {

// \p{L}, \p{M}, \p{N} and \s of the tokenizer's regex. Other is any other character, assigned or
// not.
enum class CharClass : std::uint8_t { Letter, Mark, Number, Space, Other };

// The characters from first up to the next range's first.
struct CharRange {
    std::uint32_t first;
    CharClass cls;
};

// All ranges by first, the last one up to U+10FFFF (src/unicode_table.cpp).
std::span<const CharRange> char_table();

CharClass char_class(std::uint32_t c);

constexpr std::uint32_t kReplacement = 0xFFFD;
constexpr std::string_view kReplacementUtf8 = "\xEF\xBF\xBD"; // U+FFFD

// The character at the start of s, which must not be empty. bytes is how many it takes, 0 if s does
// not start with a whole valid one.
struct Utf8Char {
    std::uint32_t c = 0;
    std::size_t bytes = 0;
};
Utf8Char utf8_char(std::string_view s);

} // namespace qwen4
