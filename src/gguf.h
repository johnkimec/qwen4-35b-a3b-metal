// GGUF reader: mmap the file, parse the header, metadata and tensor table.
// No copies: tensor data stays in the mapping, and a tensor is an offset into it.
//
// Layout (v3, little endian):
//   "GGUF", u32 version, u64 n_tensors, u64 n_kv
//   n_kv x {string key, u32 value_type, value}
//   n_tensors x {string name, u32 n_dims, u64 ne[n_dims], u32 ggml_type, u64 offset}
//   padding to general.alignment (default 32), then tensor data. Offsets count from there.
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace qwen4::gguf {

// ggml type ids as stored in the file (ggml.h). Only types with a known block size are listed.
// note(johnkimec): u32 like the file, so any id read from it can be held and reported.
enum class Type : std::uint32_t { // NOLINT(performance-enum-size)
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ4_NL = 20,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    BF16 = 30,
};

struct TypeInfo {
    std::string_view name;
    std::uint32_t block_elems; // elements per block, 1 for plain types
    std::uint32_t block_bytes; // bytes per block
};

// nullopt for a type id not listed above.
std::optional<TypeInfo> type_info(Type t);
// "?" for a type id not listed above.
std::string_view type_name(Type t);

struct Tensor {
    std::string name;
    Type type = Type::F32;
    std::uint32_t n_dims = 0;
    std::array<std::uint64_t, 4> ne{1, 1, 1, 1}; // ne[0] is the contiguous (fastest) dim
    std::uint64_t offset = 0;                    // from the start of the file
    std::uint64_t nbytes = 0;
    std::uint32_t shard = 0; // which file of a Model holds it
};

struct Array {
    std::uint32_t elem_type = 0; // GGUF value type of the elements
    std::uint64_t count = 0;
    std::uint64_t offset = 0; // of the first element, from the start of the file
};

// note(johnkimec): arrays keep their type, length and place in the file, not their elements.
// copying the 248K-token vocab would cost time on every load. File::get_uints and the like read one
// when asked.
using Value = std::variant<std::uint64_t, std::int64_t, double, bool, std::string, Array>;

std::string to_string(const Value &v);

// A read-only mmap of a whole file. Move-only, unmaps on destruction.
// The mapping is rounded up to whole pages, so it can back a no-copy Metal buffer. Bytes past
// size() up to mapped_size() read as zero.
class Mapping {
  public:
    Mapping() = default;
    explicit Mapping(const std::string &path);
    ~Mapping();
    Mapping(Mapping &&other) noexcept;
    Mapping &operator=(Mapping &&other) noexcept;
    Mapping(const Mapping &) = delete;
    Mapping &operator=(const Mapping &) = delete;

    [[nodiscard]] const std::uint8_t *data() const noexcept { return data_; }
    [[nodiscard]] std::uint64_t size() const noexcept { return size_; } // file size
    [[nodiscard]] std::uint64_t mapped_size() const noexcept { return mapped_; }

  private:
    const std::uint8_t *data_ = nullptr;
    std::uint64_t size_ = 0;
    std::uint64_t mapped_ = 0; // size_ rounded up to the page size
};

struct File {
    std::string path;
    Mapping map;
    std::uint32_t version = 0;
    std::uint32_t alignment = 32;
    std::uint64_t data_offset = 0; // where tensor data starts
    std::map<std::string, Value> kv;
    std::vector<Tensor> tensors; // file order

    // mmap + parse + check that every tensor is aligned, inside the file and not overlapping.
    // Throws std::runtime_error on a bad or unsupported file.
    static File open(const std::string &path);

    [[nodiscard]] const Tensor *find(std::string_view name) const;
    [[nodiscard]] std::optional<std::string> get_string(const std::string &key) const;
    [[nodiscard]] std::optional<std::uint64_t> get_uint(const std::string &key) const;
    [[nodiscard]] std::optional<double> get_float(const std::string &key) const;
    // The elements of an integer array. nullopt if key is missing, is not an integer array or holds
    // a negative number.
    [[nodiscard]] std::optional<std::vector<std::uint64_t>> get_uints(const std::string &key) const;
    // The elements of a bool array. nullopt if key is missing or is not a bool array.
    [[nodiscard]] std::optional<std::vector<bool>> get_bools(const std::string &key) const;
    // The elements of a string array. nullopt if key is missing or is not a string array.
    [[nodiscard]] std::optional<std::vector<std::string>> get_strings(const std::string &key) const;
};

// A model in one file or split over several, as llama.cpp's gguf-split writes them. The metadata is
// in the first shard, and each tensor is whole in one shard.
struct Model {
    std::vector<File> shards; // at least one

    // path is the only file, or the first shard (<name>-00001-of-<count>.gguf), and the others are
    // opened next to it. Throws std::runtime_error if one is missing or belongs to another split.
    static Model open(const std::string &path);

    [[nodiscard]] const File &meta() const { return shards.front(); }
    [[nodiscard]] const Tensor *find(std::string_view name) const;
};

} // namespace qwen4::gguf
