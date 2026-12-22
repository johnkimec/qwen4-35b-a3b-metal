// Engine tensor dumps in dump_llama's layout, so reference/compare_dump.py can line them up with
// refs/tiny by file name.
//
//   <dir>/step000/<name>.npy   one fp32 file per tensor, numpy shape (slowest dim first)
//
// Names are llama.cpp's graph names, "<base>-<layer>" for per-layer tensors ("norm-0",
// "ffn_moe_logits-3"). A name written again in the same step gets ".1", ".2", ... appended, as
// dump_llama does, so the engine must write repeats in llama.cpp's order.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <map>
#include <span>
#include <string>
#include <string_view>

namespace qwen4 {

// "<base>-<layer>", llama.cpp's name for a per-layer tensor.
std::string layer_name(std::string_view base, int layer);

// "stepNNN", the folder of step n.
std::string step_name(int n);

// Writes a v1.0 .npy file of fp32 values with the given numpy shape. Leading 1s are dropped, as
// dump_llama does. Throws std::runtime_error if the file cannot be written.
void write_npy(const std::filesystem::path &path, const float *data,
               std::span<const std::int64_t> shape);

// Reads a file of write_npy's layout (v1.0, little-endian fp32, C order) into out, which must have
// as many floats as the file. Throws std::runtime_error if not.
void read_npy(const std::filesystem::path &path, std::span<float> out);

class Dump {
  public:
    // Off (every call does nothing) when dir is empty.
    explicit Dump(std::filesystem::path dir);

    [[nodiscard]] bool on() const noexcept { return !dir_.empty(); }

    // Starts step n. Later writes go to <dir>/stepNNN/, and repeat counts restart.
    void step(int n);

    // Writes <name>.npy (or <name>.1.npy, ... for a repeat) with the given numpy shape. data holds
    // the product of shape floats.
    void write(std::string_view name, const float *data, std::initializer_list<std::int64_t> shape);

  private:
    std::filesystem::path dir_;
    std::filesystem::path step_dir_;
    std::map<std::string, int, std::less<>> seen_; // name -> times written this step
};

} // namespace qwen4
