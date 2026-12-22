#include "dump.h"

#include <array>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace qwen4 {

std::string layer_name(std::string_view base, int layer) {
    return std::string(base) + "-" + std::to_string(layer);
}

std::string step_name(int n) {
    char name[16];
    std::snprintf(name, sizeof(name), "step%03d", n);
    return name;
}

void write_npy(const std::filesystem::path &path, const float *data,
               std::span<const std::int64_t> shape) {
    std::vector<std::int64_t> dims(shape.begin(), shape.end());
    while (dims.size() > 1 && dims.front() == 1) {
        dims.erase(dims.begin());
    }
    std::uint64_t count = 1;
    std::string tuple;
    for (std::size_t i = 0; i < dims.size(); ++i) {
        count *= static_cast<std::uint64_t>(dims[i]);
        tuple += std::to_string(dims[i]);
        // note(johnkimec): python writes a 1-tuple as (n,), so a trailing comma there only.
        tuple += i + 1 < dims.size() ? ", " : (dims.size() == 1 ? "," : "");
    }

    // note(johnkimec): .npy v1.0 is magic, version, a 2-byte header length, then a python dict
    // padded with spaces and ending in a newline so the data starts on a 64-byte boundary. same
    // bytes as dump_llama's writer.
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + tuple + "), }";
    constexpr std::size_t kPrefix = 10; // magic (6) + version (2) + header length (2)
    const std::size_t total = (kPrefix + header.size() + 1 + 63) / 64 * 64;
    header.append(total - kPrefix - header.size() - 1, ' ');
    header.push_back('\n');
    const auto header_len = static_cast<std::uint16_t>(header.size());

    std::ofstream f(path, std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    const char len_bytes[2] = {static_cast<char>(header_len & 0xFFU),
                               static_cast<char>(header_len >> 8U)};
    f.write(len_bytes, 2);
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    f.write(reinterpret_cast<const char *>(data),
            static_cast<std::streamsize>(count * sizeof(float)));
    if (!f) {
        throw std::runtime_error("cannot write " + path.string());
    }
}

void read_npy(const std::filesystem::path &path, std::span<float> out) {
    std::ifstream f(path, std::ios::binary);
    std::array<char, 10> prefix{}; // magic (6) + version (2) + header length (2)
    f.read(prefix.data(), prefix.size());
    if (!f || std::string_view(prefix.data(), 8) != std::string_view("\x93NUMPY\x01\x00", 8)) {
        throw std::runtime_error("cannot read " + path.string() + " as .npy v1.0");
    }
    const std::size_t header_len = static_cast<unsigned char>(prefix[8]) +
                                   (std::size_t{static_cast<unsigned char>(prefix[9])} << 8U);
    std::string header(header_len, ' ');
    f.read(header.data(), static_cast<std::streamsize>(header_len));
    if (!f || header.find("'<f4'") == std::string::npos ||
        header.find("'fortran_order': False") == std::string::npos) {
        throw std::runtime_error(path.string() + " is not fp32 in C order");
    }
    if (std::filesystem::file_size(path) != prefix.size() + header_len + out.size_bytes()) {
        throw std::runtime_error(path.string() + " does not hold " + std::to_string(out.size()) +
                                 " floats");
    }
    f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(out.size_bytes()));
    if (!f) {
        throw std::runtime_error("cannot read " + path.string());
    }
}

Dump::Dump(std::filesystem::path dir) : dir_(std::move(dir)) {}

void Dump::step(int n) {
    if (!on()) {
        return;
    }
    step_dir_ = dir_ / step_name(n);
    std::filesystem::create_directories(step_dir_);
    seen_.clear();
}

void Dump::write(std::string_view name, const float *data,
                 std::initializer_list<std::int64_t> shape) {
    if (!on()) {
        return;
    }
    if (step_dir_.empty()) {
        throw std::runtime_error("Dump::write before Dump::step");
    }
    auto it = seen_.find(name);
    if (it == seen_.end()) {
        it = seen_.emplace(std::string(name), 0).first;
    }
    std::string file(name);
    if (it->second > 0) {
        file += "." + std::to_string(it->second);
    }
    ++it->second;
    write_npy(step_dir_ / (file + ".npy"), data, shape);
}

} // namespace qwen4
