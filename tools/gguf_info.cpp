// gguf_info: print a GGUF file's header, metadata and tensor table. CAR-7.
//
//   build/release/bin/gguf_info models/tiny/tiny-Q4_K_M.gguf
//   build/release/bin/gguf_info --tensors <file.gguf>
//
// --tensors prints one line per tensor in gguf-dump's format, so it diffs against
// background/gguf-part*.txt.

#include "gguf.h"

#include <cstdio>
#include <exception>
#include <map>
#include <string>
#include <string_view>

namespace {

using qwen4::gguf::File;

double gb(std::uint64_t bytes) { return static_cast<double>(bytes) / 1e9; }

void print_summary(const File &f) {
    std::printf("%s\n", f.path.c_str());
    std::printf("  GGUF v%u, %.2f GB, %zu metadata keys, %zu tensors, alignment %u, data at %llu\n",
                f.version, gb(f.map.size()), f.kv.size(), f.tensors.size(), f.alignment,
                static_cast<unsigned long long>(f.data_offset));

    std::printf("\nmetadata\n");
    for (const auto &[key, value] : f.kv) {
        std::printf("  %-52s %s\n", key.c_str(), qwen4::gguf::to_string(value).c_str());
    }

    std::map<std::string_view, std::pair<std::size_t, std::uint64_t>> by_type;
    std::uint64_t total = 0;
    for (const auto &t : f.tensors) {
        auto &[count, bytes] = by_type[qwen4::gguf::type_name(t.type)];
        ++count;
        bytes += t.nbytes;
        total += t.nbytes;
    }
    std::printf("\ntensor bytes by type\n");
    for (const auto &[name, cb] : by_type) {
        std::printf("  %-7.*s %4zu tensors %9.3f GB\n", static_cast<int>(name.size()), name.data(),
                    cb.first, gb(cb.second));
    }
    std::printf("  %-7s %4zu tensors %9.3f GB\n", "total", f.tensors.size(), gb(total));
}

// Same columns as gguf-dump: index, elements, ne0..ne3, type, name.
void print_tensors(const File &f) {
    std::size_t i = 0;
    for (const auto &t : f.tensors) {
        const std::uint64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
        const std::string_view type = qwen4::gguf::type_name(t.type);
        std::printf("%7zu: %10llu | %5llu, %5llu, %5llu, %5llu | %-7.*s | %s\n", ++i,
                    static_cast<unsigned long long>(n), static_cast<unsigned long long>(t.ne[0]),
                    static_cast<unsigned long long>(t.ne[1]),
                    static_cast<unsigned long long>(t.ne[2]),
                    static_cast<unsigned long long>(t.ne[3]), static_cast<int>(type.size()),
                    type.data(), t.name.c_str());
    }
}

int run_gguf_info(int argc, char **argv) {
    const std::string_view first = argc > 1 ? argv[1] : "";
    const bool tensors = first == "--tensors";
    const int path_arg = tensors ? 2 : 1;
    if (argc != path_arg + 1) {
        std::fprintf(stderr, "usage: gguf_info [--tensors] file.gguf\n");
        return 2;
    }
    const File f = File::open(argv[path_arg]);
    if (tensors) {
        print_tensors(f);
    } else {
        print_summary(f);
    }
    return 0;
}

} // namespace

// note(johnkimec): File::open throws on a bad file, and main must not.
int main(int argc, char **argv) {
    try {
        return run_gguf_info(argc, argv);
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
