#include "tokenizer.h"

#include "unicode.h"

#include <algorithm>
#include <array>
#include <optional>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace qwen4 {

namespace {

constexpr std::uint32_t kNone = UINT32_MAX;

// tokenizer.ggml.token_type, llama_token_type in llama.cpp's include/llama.h.
enum TokenType : std::uint8_t { kNormal = 1, kControl = 3, kUnused = 5 };

// The byte each character of the vocab's text stands for, kNoByte for the others. GPT-2 writes a
// byte that is not a printable Latin-1 character as one from U+0100 on, so a token never holds a
// space or a control character (unicode_byte_to_utf8_map).
constexpr std::size_t kByteChars = 256 + 68;
constexpr std::uint16_t kNoByte = 256;
constexpr std::array<std::uint16_t, kByteChars> byte_of_char() {
    std::array<std::uint16_t, kByteChars> out{};
    out.fill(kNoByte);
    std::uint16_t moved = 256;
    for (std::uint16_t b = 0; b < 256; ++b) {
        const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        out.at(printable ? b : moved++) = b;
    }
    return out;
}
constexpr std::array<std::uint16_t, kByteChars> kByteOfChar = byte_of_char();

// The bytes a normal token stands for (llama_decode_text).
std::string bytes_of(std::string_view text) {
    std::string out;
    while (!text.empty()) {
        const Utf8Char u = utf8_char(text);
        if (u.bytes == 0 || u.c >= kByteChars || kByteOfChar.at(u.c) == kNoByte) {
            throw std::runtime_error("tokenizer: a token holds a character that is not a byte");
        }
        out.push_back(static_cast<char>(kByteOfChar.at(u.c)));
        text.remove_prefix(u.bytes);
    }
    return out;
}

// One character of a text.
struct Char {
    std::uint32_t c;
    std::size_t end; // where its bytes end
};

// Where the words of a text end, as indices into chars (unicode_regex_split_custom_qwen35, line 766
// of llama.cpp's src/unicode.cpp). The regex is
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} |
//    ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
class Splitter {
  public:
    explicit Splitter(std::span<const Char> chars) : chars_(chars) {}

    // The end of the word that starts at pos.
    [[nodiscard]] std::size_t next(std::size_t pos) const {
        // 's 't 'm 'd 're 've 'll, in either case
        if (is(pos, '\'')) {
            const char a = lower(pos + 1);
            const char b = lower(pos + 2);
            if (a == 's' || a == 't' || a == 'm' || a == 'd') {
                return pos + 2;
            }
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) {
                return pos + 3;
            }
        }
        // Letters and marks, after at most one character that is no number or line end.
        if (!is_line_end(pos) && !is(pos, CharClass::Number) &&
            (is_letter(pos) || is_letter(pos + 1))) {
            return skip(pos + 1, [this](std::size_t i) { return is_letter(i); });
        }
        // One digit at a time.
        if (is(pos, CharClass::Number)) {
            return pos + 1;
        }
        // Other characters, after at most one space, and the line ends right after them.
        const std::size_t first = is(pos, ' ') ? pos + 1 : pos;
        if (is(first, CharClass::Other)) {
            const auto end = skip(first, [this](std::size_t i) { return is(i, CharClass::Other); });
            return skip(end, [this](std::size_t i) { return is_line_end(i); });
        }
        // Whitespace, up to its last line end if it has one. Else all of it, but for the last
        // character if a word follows, since that takes it.
        const auto end = skip(pos, [this](std::size_t i) { return is(i, CharClass::Space); });
        for (std::size_t i = end; i > pos; --i) {
            if (is_line_end(i - 1)) {
                return i;
            }
        }
        return end - pos > 1 && end < chars_.size() ? end - 1 : end;
    }

  private:
    [[nodiscard]] bool is(std::size_t i, char c) const {
        return i < chars_.size() && chars_[i].c == static_cast<unsigned char>(c);
    }
    [[nodiscard]] bool is(std::size_t i, CharClass cls) const {
        return i < chars_.size() && char_class(chars_[i].c) == cls;
    }
    [[nodiscard]] bool is_letter(std::size_t i) const {
        return is(i, CharClass::Letter) || is(i, CharClass::Mark);
    }
    [[nodiscard]] bool is_line_end(std::size_t i) const { return is(i, '\r') || is(i, '\n'); }
    // The lowercase ASCII letter at i, 0 if there is none.
    // note(johnkimec): enough here. in unicode_tolower's table only A to Z give one of these
    // letters.
    [[nodiscard]] char lower(std::size_t i) const {
        const std::uint32_t c = i < chars_.size() ? chars_[i].c | 0x20U : 0;
        return c >= 'a' && c <= 'z' ? static_cast<char>(c) : '\0';
    }
    template <class Pred> [[nodiscard]] std::size_t skip(std::size_t i, const Pred &pred) const {
        while (i < chars_.size() && pred(i)) {
            ++i;
        }
        return i;
    }

    std::span<const Char> chars_;
};

} // namespace

Tokenizer::Tokenizer(const gguf::File &f) {
    const auto flag = [&f](const std::string &key) {
        const auto it = f.kv.find(key);
        const bool *v = it == f.kv.end() ? nullptr : std::get_if<bool>(&it->second);
        return v != nullptr && *v;
    };
    if (f.get_string("tokenizer.ggml.model") != "gpt2" ||
        f.get_string("tokenizer.ggml.pre") != "qwen4" || flag("tokenizer.ggml.add_bos_token") ||
        flag("tokenizer.ggml.add_eos_token") || flag("tokenizer.ggml.clean_spaces")) {
        throw std::runtime_error("the GGUF's tokenizer is not qwen4's");
    }
    const auto tokens = f.get_strings("tokenizer.ggml.tokens");
    const auto types = f.get_uints("tokenizer.ggml.token_type");
    const auto merges = f.get_strings("tokenizer.ggml.merges");
    const auto eos = f.get_uint("tokenizer.ggml.eos_token_id");
    if (!tokens || !types || types->size() != tokens->size() || !merges || !eos) {
        throw std::runtime_error("the GGUF has no complete tokenizer");
    }

    pieces_.reserve(tokens->size());
    for (std::uint32_t id = 0; id < tokens->size(); ++id) {
        const std::string &text = (*tokens)[id];
        switch ((*types)[id]) {
        case kNormal:
            pieces_.push_back(bytes_of(text));
            break;
        case kControl:
            pieces_.push_back(text);
            specials_.push_back(id);
            break;
        case kUnused:
            pieces_.emplace_back();
            break;
        default:
            throw std::runtime_error("token " + std::to_string(id) + " has an unknown type");
        }
    }
    ids_.reserve(pieces_.size());
    for (std::uint32_t id = 0; id < pieces_.size(); ++id) {
        if ((*types)[id] == kNormal && !ids_.emplace(pieces_[id], id).second) {
            throw std::runtime_error("token " + std::to_string(id) + " is in the vocab twice");
        }
    }
    for (int b = 0; b < 256; ++b) {
        if (const char c = static_cast<char>(b); !ids_.contains(std::string_view(&c, 1))) {
            throw std::runtime_error("no token for byte " + std::to_string(b));
        }
    }

    // note(johnkimec): llama.cpp looks merges up by text (load_bpe_ranks). ids do the same here,
    // since both parts and the result of every merge are in the vocab, which this checks.
    merges_.reserve(merges->size());
    for (std::uint32_t rank = 0; rank < merges->size(); ++rank) {
        const std::string &text = (*merges)[rank];
        const std::size_t space = text.find(' ', 1);
        if (space == std::string::npos) {
            throw std::runtime_error("merge " + std::to_string(rank) + " is not two tokens");
        }
        const std::string left = bytes_of(std::string_view(text).substr(0, space));
        const std::string right = bytes_of(std::string_view(text).substr(space + 1));
        const auto l = ids_.find(left);
        const auto r = ids_.find(right);
        const auto both = ids_.find(left + right);
        if (l == ids_.end() || r == ids_.end() || both == ids_.end()) {
            throw std::runtime_error("merge " + std::to_string(rank) + " is not in the vocab");
        }
        merges_.emplace(pair_key(l->second, r->second), Merge{rank, both->second});
    }

    // Longest first, as cache_special_tokens.
    std::ranges::stable_sort(specials_, std::ranges::greater{},
                             [this](std::uint32_t id) { return pieces_[id].size(); });
    // The names llama.cpp collects in special_eog_ids that this vocab has.
    for (const char *name :
         {"<|endoftext|>", "<|im_end|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"}) {
        ends_.push_back(special(name));
    }
    if (!ends_answer(static_cast<std::uint32_t>(*eos))) {
        throw std::runtime_error("the tokenizer's EOS is not one of the known end tokens");
    }
}

bool Tokenizer::ends_answer(std::uint32_t id) const {
    return std::ranges::find(ends_, id) != ends_.end();
}

std::uint32_t Tokenizer::special(std::string_view text) const {
    const auto it =
        std::ranges::find(specials_, text, [this](std::uint32_t id) { return piece(id); });
    if (it == specials_.end()) {
        throw std::runtime_error("the vocab has no " + std::string(text));
    }
    return *it;
}

std::string Tokenizer::decode(std::span<const std::uint32_t> ids) const {
    std::string out;
    for (const std::uint32_t id : ids) {
        out += piece(id);
    }
    return out;
}

// llama_vocab::impl::tokenize, with tokenizer_st_partition for the special tokens.
std::vector<std::uint32_t> Tokenizer::encode(std::string_view text, Specials specials) const {
    // The text cut at the special tokens, one of them after another. id is kNone for plain text.
    struct Part {
        std::string_view text;
        std::uint32_t id = kNone;
    };
    std::vector<Part> parts{{text}};
    for (const std::uint32_t id : specials_) {
        if (specials == Specials::Plain || text.find(piece(id)) == std::string_view::npos) {
            continue;
        }
        std::vector<Part> cut;
        for (const Part &part : parts) {
            std::string_view rest = part.text;
            for (std::size_t at = 0; part.id == kNone && !rest.empty();
                 rest.remove_prefix(at + piece(id).size())) {
                at = rest.find(piece(id));
                if (at == std::string_view::npos) {
                    break;
                }
                cut.push_back({rest.substr(0, at)});
                cut.push_back({piece(id), id});
            }
            if (!rest.empty()) {
                cut.push_back({rest, part.id});
            }
        }
        parts = std::move(cut);
    }

    std::vector<std::uint32_t> out;
    for (const Part &part : parts) {
        if (part.id != kNone) {
            out.push_back(part.id);
        } else {
            encode_text(part.text, out);
        }
    }
    return out;
}

// Text without special tokens (unicode_regex_split, then the merges of each word).
void Tokenizer::encode_text(std::string_view text, std::vector<std::uint32_t> &out) const {
    std::string valid; // the text with every bad byte replaced (unicode_cpts_from_utf8)
    std::vector<Char> chars;
    valid.reserve(text.size());
    chars.reserve(text.size());
    while (!text.empty()) {
        const Utf8Char u = utf8_char(text);
        valid += u.bytes == 0 ? kReplacementUtf8 : text.substr(0, u.bytes);
        chars.push_back({u.bytes == 0 ? kReplacement : u.c, valid.size()});
        text.remove_prefix(std::max<std::size_t>(u.bytes, 1));
    }
    const Splitter words(chars);
    std::size_t begin = 0; // in bytes
    for (std::size_t at = 0; at < chars.size();) {
        at = words.next(at);
        const std::size_t end = chars[at - 1].end;
        encode_word(std::string_view(valid).substr(begin, end - begin), out);
        begin = end;
    }
}

// The merges of one word (llm_tokenizer_bpe_session::tokenize), lowest rank first and of equal ones
// the leftmost.
void Tokenizer::encode_word(std::string_view word, std::vector<std::uint32_t> &out) const {
    // note(johnkimec): a word that is a token is never split, whatever the merges would give.
    // llama.cpp sets ignore_merges for qwen4.
    if (const auto it = ids_.find(word); it != ids_.end()) {
        out.push_back(it->second);
        return;
    }
    struct Symbol {
        std::size_t prev;
        std::size_t next; // word.size() after the last one
        std::uint32_t id; // kNone once it is merged into the one before
    };
    struct Join {
        std::uint32_t rank;
        std::size_t left;
        std::size_t right;
        std::uint32_t left_id;
        std::uint32_t right_id;
        std::uint32_t id;
        bool operator>(const Join &o) const {
            return std::tie(rank, left) > std::tie(o.rank, o.left);
        }
    };
    std::vector<Symbol> symbols;
    symbols.reserve(word.size());
    for (std::size_t i = 0; i < word.size(); ++i) {
        symbols.push_back({i - 1, i + 1, ids_.at(word.substr(i, 1))});
    }
    std::priority_queue<Join, std::vector<Join>, std::greater<>> joins;
    // The join of symbol left with the one after it, if there is a merge for the two.
    const auto add = [&](std::size_t left) {
        const std::size_t right = symbols[left].next;
        if (right == word.size()) {
            return;
        }
        const std::uint32_t l = symbols[left].id;
        const std::uint32_t r = symbols[right].id;
        if (const auto it = merges_.find(pair_key(l, r)); it != merges_.end()) {
            joins.push({it->second.rank, left, right, l, r, it->second.id});
        }
    };
    for (std::size_t i = 0; i < word.size(); ++i) {
        add(i);
    }
    while (!joins.empty()) {
        const Join j = joins.top();
        joins.pop();
        Symbol &left = symbols[j.left];
        Symbol &right = symbols[j.right];
        if (left.id != j.left_id || right.id != j.right_id) {
            continue; // one of the two was merged since
        }
        left.id = j.id;
        left.next = right.next;
        right.id = kNone;
        if (left.next != word.size()) {
            symbols[left.next].prev = j.left;
        }
        if (j.left != 0) {
            add(left.prev);
        }
        add(j.left);
    }
    for (const Symbol &s : symbols) {
        if (s.id != kNone) {
            out.push_back(s.id);
        }
    }
}

} // namespace qwen4
