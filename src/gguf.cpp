#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace qwen4::gguf {

std::optional<TypeInfo> type_info(Type t) {
    switch (t) {
    case Type::F32:
        return TypeInfo{"F32", 1, 4};
    case Type::F16:
        return TypeInfo{"F16", 1, 2};
    case Type::BF16:
        return TypeInfo{"BF16", 1, 2};
    case Type::F64:
        return TypeInfo{"F64", 1, 8};
    case Type::I8:
        return TypeInfo{"I8", 1, 1};
    case Type::I16:
        return TypeInfo{"I16", 1, 2};
    case Type::I32:
        return TypeInfo{"I32", 1, 4};
    case Type::I64:
        return TypeInfo{"I64", 1, 8};
    case Type::Q4_0:
        return TypeInfo{"Q4_0", 32, 18};
    case Type::Q4_1:
        return TypeInfo{"Q4_1", 32, 20};
    case Type::Q5_0:
        return TypeInfo{"Q5_0", 32, 22};
    case Type::Q5_1:
        return TypeInfo{"Q5_1", 32, 24};
    case Type::Q8_0:
        return TypeInfo{"Q8_0", 32, 34};
    case Type::Q8_1:
        return TypeInfo{"Q8_1", 32, 36};
    case Type::Q2_K:
        return TypeInfo{"Q2_K", 256, 84};
    case Type::Q3_K:
        return TypeInfo{"Q3_K", 256, 110};
    case Type::Q4_K:
        return TypeInfo{"Q4_K", 256, 144};
    case Type::Q5_K:
        return TypeInfo{"Q5_K", 256, 176};
    case Type::Q6_K:
        return TypeInfo{"Q6_K", 256, 210};
    case Type::Q8_K:
        return TypeInfo{"Q8_K", 256, 292};
    case Type::IQ4_NL:
        return TypeInfo{"IQ4_NL", 32, 18};
    case Type::IQ4_XS:
        return TypeInfo{"IQ4_XS", 256, 136};
    }
    return std::nullopt;
}

std::string_view type_name(Type t) {
    const auto info = type_info(t);
    return info ? info->name : std::string_view("?");
}

std::string to_string(const Value &v) {
    struct Visitor {
        std::string operator()(std::uint64_t x) const { return std::to_string(x); }
        std::string operator()(std::int64_t x) const { return std::to_string(x); }
        std::string operator()(double x) const { return std::to_string(x); }
        std::string operator()(bool x) const { return x ? "true" : "false"; }
        std::string operator()(const std::string &s) const {
            return s.size() <= 60 ? s : s.substr(0, 57) + "...";
        }
        std::string operator()(const Array &a) const {
            return "[" + std::to_string(a.count) + " x type " + std::to_string(a.elem_type) + "]";
        }
    };
    return std::visit(Visitor{}, v);
}

// Mapping -------------------------------------------------------------------------------------

Mapping::Mapping(const std::string &path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("cannot open " + path);
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        throw std::runtime_error("cannot stat " + path);
    }
    const auto size = static_cast<std::uint64_t>(st.st_size);
    // note(johnkimec): newBufferWithBytesNoCopy wants a length in whole pages (16 KB on Apple
    // silicon), and shard sizes are not. mapping past the end of the file is fine as long as it
    // stays inside the last page. the OS zero-fills the rest of that page. a whole page past
    // the end would fault (SIGBUS) on access.
    const auto page = static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE));
    const std::uint64_t mapped = (size + page - 1) / page * page;
    // note(johnkimec): MAP_SHARED + PROT_READ. pages come straight from the page cache, nothing
    // is copied, and the GPU can later read the same pages through a no-copy Metal buffer.
    void *p = mmap(nullptr, mapped, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
        throw std::runtime_error("mmap failed for " + path);
    }
    data_ = static_cast<const std::uint8_t *>(p);
    size_ = size;
    mapped_ = mapped;
}

Mapping::~Mapping() {
    if (data_ != nullptr) {
        munmap(const_cast<std::uint8_t *>(data_), mapped_);
    }
}

Mapping::Mapping(Mapping &&other) noexcept
    : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)),
      mapped_(std::exchange(other.mapped_, 0)) {}

Mapping &Mapping::operator=(Mapping &&other) noexcept {
    if (this != &other) {
        if (data_ != nullptr) {
            munmap(const_cast<std::uint8_t *>(data_), mapped_);
        }
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
        mapped_ = std::exchange(other.mapped_, 0);
    }
    return *this;
}

// Parsing -------------------------------------------------------------------------------------

namespace {

// GGUF metadata value types, u32 in the file.
enum class VT : std::uint32_t { // NOLINT(performance-enum-size)
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    BOOL = 7,
    STR = 8,
    ARR = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
};

// Bounds-checked reads from the mapping. Throws on a truncated file.
class Reader {
  public:
    explicit Reader(const Mapping &m) : begin_(m.data()), p_(m.data()), end_(m.data() + m.size()) {}

    template <class T> T get() {
        need(sizeof(T));
        T v{};
        std::memcpy(&v, p_, sizeof(T));
        p_ += sizeof(T);
        return v;
    }

    std::string str() {
        const auto n = get<std::uint64_t>();
        need(n);
        std::string s(reinterpret_cast<const char *>(p_), n);
        p_ += n;
        return s;
    }

    void skip(std::uint64_t n) {
        need(n);
        p_ += n;
    }

    [[nodiscard]] std::uint64_t pos() const { return static_cast<std::uint64_t>(p_ - begin_); }

  private:
    void need(std::uint64_t n) const {
        if (n > static_cast<std::uint64_t>(end_ - p_)) {
            throw std::runtime_error("gguf: truncated file");
        }
    }

    const std::uint8_t *begin_;
    const std::uint8_t *p_;
    const std::uint8_t *end_;
};

std::runtime_error bad_type(VT t) {
    return std::runtime_error("gguf: unknown value type " +
                              std::to_string(static_cast<std::uint32_t>(t)));
}

// Size of a fixed-size value type, 0 for strings and arrays.
std::uint64_t scalar_size(VT t) {
    switch (t) {
    case VT::U8:
    case VT::I8:
    case VT::BOOL:
        return 1;
    case VT::U16:
    case VT::I16:
        return 2;
    case VT::U32:
    case VT::I32:
    case VT::F32:
        return 4;
    case VT::U64:
    case VT::I64:
    case VT::F64:
        return 8;
    case VT::STR:
    case VT::ARR:
        return 0;
    }
    throw bad_type(t);
}

Value read_value(Reader &r, VT t) {
    switch (t) {
    case VT::U8:
        return std::uint64_t{r.get<std::uint8_t>()};
    case VT::U16:
        return std::uint64_t{r.get<std::uint16_t>()};
    case VT::U32:
        return std::uint64_t{r.get<std::uint32_t>()};
    case VT::U64:
        return r.get<std::uint64_t>();
    case VT::I8:
        return std::int64_t{r.get<std::int8_t>()};
    case VT::I16:
        return std::int64_t{r.get<std::int16_t>()};
    case VT::I32:
        return std::int64_t{r.get<std::int32_t>()};
    case VT::I64:
        return r.get<std::int64_t>();
    case VT::F32:
        return double{r.get<float>()};
    case VT::F64:
        return r.get<double>();
    case VT::BOOL:
        return r.get<std::uint8_t>() != 0;
    case VT::STR:
        return r.str();
    case VT::ARR: {
        const auto elem = static_cast<VT>(r.get<std::uint32_t>());
        const auto count = r.get<std::uint64_t>();
        const std::uint64_t offset = r.pos();
        if (const std::uint64_t size = scalar_size(elem); size != 0) {
            r.skip(size * count);
        } else {
            for (std::uint64_t i = 0; i < count; ++i) {
                (void)read_value(r, elem);
            }
        }
        return Array{static_cast<std::uint32_t>(elem), count, offset};
    }
    }
    throw bad_type(t);
}

void check_table(const File &f) {
    std::vector<std::size_t> order(f.tensors.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&f](std::size_t a, std::size_t b) {
        return f.tensors[a].offset < f.tensors[b].offset;
    });
    std::uint64_t prev_end = f.data_offset;
    for (const std::size_t i : order) {
        const Tensor &t = f.tensors[i];
        if ((t.offset - f.data_offset) % f.alignment != 0) {
            throw std::runtime_error(f.path + ": " + t.name + " is not aligned");
        }
        if (t.offset < prev_end) {
            throw std::runtime_error(f.path + ": " + t.name + " overlaps the tensor before it");
        }
        prev_end = t.offset + t.nbytes;
        if (prev_end > f.map.size()) {
            throw std::runtime_error(f.path + ": " + t.name + " runs past the end of the file");
        }
    }
}

} // namespace

File File::open(const std::string &path) {
    File f;
    f.path = path;
    f.map = Mapping(path);
    Reader r(f.map);

    constexpr std::uint32_t kMagic = 0x46554747; // "GGUF"
    if (r.get<std::uint32_t>() != kMagic) {
        throw std::runtime_error(path + ": not a GGUF file");
    }
    f.version = r.get<std::uint32_t>();
    if (f.version != 3) {
        throw std::runtime_error(path + ": GGUF version " + std::to_string(f.version) +
                                 ", expected 3");
    }
    const auto n_tensors = r.get<std::uint64_t>();
    const auto n_kv = r.get<std::uint64_t>();
    // note(johnkimec): counts come from the file. cap them so a corrupt header fails here
    // instead of in a huge allocation.
    constexpr std::uint64_t kSane = 1U << 20U;
    if (n_tensors > kSane || n_kv > kSane) {
        throw std::runtime_error(path + ": implausible header counts");
    }

    for (std::uint64_t i = 0; i < n_kv; ++i) {
        std::string key = r.str();
        const auto type = static_cast<VT>(r.get<std::uint32_t>());
        f.kv.emplace(std::move(key), read_value(r, type));
    }
    if (const auto a = f.get_uint("general.alignment")) {
        if (*a == 0 || *a > 4096 || (*a & (*a - 1)) != 0) {
            throw std::runtime_error(path + ": bad general.alignment");
        }
        f.alignment = static_cast<std::uint32_t>(*a);
    }

    f.tensors.resize(n_tensors);
    for (auto &t : f.tensors) {
        t.name = r.str();
        t.n_dims = r.get<std::uint32_t>();
        if (t.n_dims == 0 || t.n_dims > 4) {
            throw std::runtime_error(path + ": " + t.name + " has " + std::to_string(t.n_dims) +
                                     " dims");
        }
        for (std::uint32_t d = 0; d < t.n_dims; ++d) {
            t.ne.at(d) = r.get<std::uint64_t>();
        }
        t.type = static_cast<Type>(r.get<std::uint32_t>());
        t.offset = r.get<std::uint64_t>();
    }

    const std::uint64_t a = f.alignment;
    f.data_offset = (r.pos() + a - 1) / a * a;
    for (auto &t : f.tensors) {
        const auto info = type_info(t.type);
        if (!info) {
            throw std::runtime_error(path + ": " + t.name + " has unknown ggml type " +
                                     std::to_string(static_cast<std::uint32_t>(t.type)));
        }
        if (t.ne[0] % info->block_elems != 0) {
            throw std::runtime_error(path + ": " + t.name + " row is not whole blocks");
        }
        t.nbytes = t.ne[0] / info->block_elems * info->block_bytes * t.ne[1] * t.ne[2] * t.ne[3];
        t.offset += f.data_offset;
    }
    check_table(f);
    return f;
}

const Tensor *File::find(std::string_view name) const {
    for (const auto &t : tensors) {
        if (t.name == name) {
            return &t;
        }
    }
    return nullptr;
}

std::optional<std::string> File::get_string(const std::string &key) const {
    const auto it = kv.find(key);
    if (it == kv.end()) {
        return std::nullopt;
    }
    if (const auto *s = std::get_if<std::string>(&it->second)) {
        return *s;
    }
    return std::nullopt;
}

std::optional<std::uint64_t> File::get_uint(const std::string &key) const {
    const auto it = kv.find(key);
    if (it == kv.end()) {
        return std::nullopt;
    }
    if (const auto *u = std::get_if<std::uint64_t>(&it->second)) {
        return *u;
    }
    if (const auto *i = std::get_if<std::int64_t>(&it->second); i != nullptr && *i >= 0) {
        return static_cast<std::uint64_t>(*i);
    }
    return std::nullopt;
}

std::optional<double> File::get_float(const std::string &key) const {
    const auto it = kv.find(key);
    if (it == kv.end()) {
        return std::nullopt;
    }
    if (const auto *d = std::get_if<double>(&it->second)) {
        return *d;
    }
    return std::nullopt;
}

std::optional<std::vector<std::uint64_t>> File::get_uints(const std::string &key) const {
    const auto it = kv.find(key);
    if (it == kv.end()) {
        return std::nullopt;
    }
    const auto *a = std::get_if<Array>(&it->second);
    if (a == nullptr) {
        return std::nullopt;
    }
    Reader r(map);
    r.skip(a->offset);
    std::vector<std::uint64_t> out;
    for (std::uint64_t i = 0; i < a->count; ++i) {
        const Value v = read_value(r, static_cast<VT>(a->elem_type));
        if (const auto *u = std::get_if<std::uint64_t>(&v)) {
            out.push_back(*u);
        } else if (const auto *s = std::get_if<std::int64_t>(&v); s != nullptr && *s >= 0) {
            out.push_back(static_cast<std::uint64_t>(*s));
        } else {
            return std::nullopt;
        }
    }
    return out;
}

std::optional<std::vector<bool>> File::get_bools(const std::string &key) const {
    const auto it = kv.find(key);
    const auto *a = it == kv.end() ? nullptr : std::get_if<Array>(&it->second);
    if (a == nullptr || static_cast<VT>(a->elem_type) != VT::BOOL) {
        return std::nullopt;
    }
    Reader r(map);
    r.skip(a->offset);
    std::vector<bool> out;
    out.reserve(a->count);
    for (std::uint64_t i = 0; i < a->count; ++i) {
        out.push_back(r.get<std::uint8_t>() != 0);
    }
    return out;
}

std::optional<std::vector<std::string>> File::get_strings(const std::string &key) const {
    const auto it = kv.find(key);
    const auto *a = it == kv.end() ? nullptr : std::get_if<Array>(&it->second);
    if (a == nullptr || static_cast<VT>(a->elem_type) != VT::STR) {
        return std::nullopt;
    }
    Reader r(map);
    r.skip(a->offset);
    std::vector<std::string> out;
    out.reserve(a->count);
    for (std::uint64_t i = 0; i < a->count; ++i) {
        out.push_back(r.str());
    }
    return out;
}

Model Model::open(const std::string &path) {
    Model m;
    m.shards.push_back(File::open(path));
    const std::uint64_t count = m.meta().get_uint("split.count").value_or(1);
    if (count <= 1) {
        return m;
    }
    // "-00001-of-00003.gguf", as llama_split_path writes it.
    const auto suffix = [count](std::uint64_t i) {
        char text[48];
        std::snprintf(text, sizeof(text), "-%05llu-of-%05llu.gguf",
                      static_cast<unsigned long long>(i + 1),
                      static_cast<unsigned long long>(count));
        return std::string(text);
    };
    if (!path.ends_with(suffix(0))) {
        throw std::runtime_error(path + ": is split, so give the first shard, *" + suffix(0));
    }
    const std::string base = path.substr(0, path.size() - suffix(0).size());
    for (std::uint64_t i = 1; i < count; ++i) {
        m.shards.push_back(File::open(base + suffix(i)));
    }
    std::uint64_t n_tensors = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
        File &f = m.shards[i];
        if (f.get_uint("split.no") != i || f.get_uint("split.count") != count) {
            throw std::runtime_error(f.path + ": is not shard " + std::to_string(i + 1) + " of " +
                                     std::to_string(count));
        }
        for (Tensor &t : f.tensors) {
            t.shard = i;
        }
        n_tensors += f.tensors.size();
    }
    if (m.meta().get_uint("split.tensors.count") != n_tensors) {
        throw std::runtime_error(path + ": the shards hold " + std::to_string(n_tensors) +
                                 " tensors, not split.tensors.count");
    }
    return m;
}

const Tensor *Model::find(std::string_view name) const {
    for (const File &f : shards) {
        if (const Tensor *t = f.find(name)) {
            return t;
        }
    }
    return nullptr;
}

} // namespace qwen4::gguf
