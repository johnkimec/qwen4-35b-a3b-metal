#include "unicode.h"

#include <algorithm>
#include <array>

namespace qwen4 {

namespace {

// The length of a character by its first byte, 0 for a byte that cannot start one.
std::size_t utf8_length(std::uint32_t first) {
    if (first < 0x80) {
        return 1;
    }
    if (first < 0xC0 || first >= 0xF8) {
        return 0;
    }
    return first < 0xE0 ? 2 : first < 0xF0 ? 3 : 4;
}

std::uint32_t byte(char c) { return static_cast<unsigned char>(c); }

bool is_continuation(char c) { return (byte(c) & 0xC0U) == 0x80; }

} // namespace

CharClass char_class(std::uint32_t c) {
    const std::span<const CharRange> table = char_table();
    const auto after = std::ranges::upper_bound(table, c, {}, &CharRange::first);
    return std::prev(after)->cls;
}

// The same characters as unicode_cpt_from_utf8 in llama.cpp's src/unicode.cpp.
// note(johnkimec): overlong forms and anything past U+10FFFF are refused, but the surrogates U+D800
// to U+DFFF are let through as there.
Utf8Char utf8_char(std::string_view s) {
    const std::uint32_t first = byte(s[0]);
    const std::size_t n = utf8_length(first);
    if (n == 0 || s.size() < n) {
        return {};
    }
    if (n == 1) {
        return {first, 1};
    }
    std::uint32_t c = first & (0x7FU >> n);
    for (std::size_t i = 1; i < n; ++i) {
        if (!is_continuation(s[i])) {
            return {};
        }
        c = (c << 6U) | (byte(s[i]) & 0x3FU);
    }
    constexpr std::array<std::uint32_t, 5> kSmallest{0, 0, 0x80, 0x800, 0x10000};
    if (c < kSmallest.at(n) || c > 0x10FFFF) {
        return {};
    }
    return {c, n};
}

} // namespace qwen4
