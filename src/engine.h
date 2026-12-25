// The engine: one model on the GPU with its states and caches, and the steps that run on them.
//
// The steps are the embedding, the n-gram embedding (build_inp_ple in llama.cpp's
// src/models/qwen4exp.cpp), the layers, the final mix and the LM head. A layer is the attention
// blend (build_hc_mix), its block, hc_combine into the streams, the FFN blend (build_hc_mix again),
// the MoE FFN (build_layer_ffn) and its hc_combine. The block is DeltaNet (build_layer_attn_linear)
// in 3 of 4 layers and QSA (build_layer_attn) in the 4th. Layer 1 starts with PLE (build_ple),
// which adds to its input streams. One command buffer per step, two for one that next_pick queues.
#pragma once

#include "batch.h"
#include "config.h"
#include "encode.h"
#include "encoder.h"
#include "gguf.h"
#include "kernel_args.h"
#include "layers.h"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace qwen4 {

// The two largest logits, the same choice as block_top_two in next.metal.
Top2 top_two(std::span<const float> logits);

struct EngineOptions {
    std::uint32_t max_tokens = kDefaultLength; // the longest text, up to kMaxLength
    bool batch = true;                         // buffers for read_batch
    bool picks = true;           // every step also picks the next token on the GPU, for next_pick
    bool ref_f16_inputs = false; // QSA layers round buffers of their own, which the caller fills
    bool profile = false;
    bool profile_kernels = false;
    // Layers that keep what KeptBatch lists, for a dump. Empty for none.
    std::vector<bool> keep_batch;
};

// What the GPU needs to pick the next token itself, and what it picked.
struct Picker {
    MTL::Buffer *blocks; // Top2 of each block of kPickBlock logits
    MTL::Buffer *hash;   // the PleHash
    MTL::Buffer *seen;   // uint32, all tokens so far
    MTL::Buffer *top;    // Top2 per step
};

// A token's position is the number of tokens before it, and seen always holds every token so far,
// the one to run last. All calls that run the GPU throw std::runtime_error if it fails.
class Engine {
  public:
    // Compiles the kernels, maps the weights and allocates everything. f must outlive the engine.
    // Throws std::runtime_error if the model does not fit or the GPU refuses, and
    // std::invalid_argument if max_tokens is 0 or above kMaxLength.
    Engine(const gguf::Model &f, const Config &config, const EngineOptions &opts);
    ~Engine();
    Engine(const Engine &) = delete;
    Engine &operator=(const Engine &) = delete;

    // Ready to read text from its first token. All that is kept from token to token is zero again,
    // and the copy of save_states is gone.
    void reset();

    // A copy of the states of DeltaNet and PLE, 63 MB in the real model. seen are the tokens read
    // so far, a multiple of kBatch, all of them in batches. Replaces the copy before it.
    void save_states(std::span<const std::uint32_t> seen);

    // Ready to read text, going on from the copy if text starts with its tokens and has more.
    // Returns how many tokens need not be read again, otherwise 0 after a reset.
    // note(johnkimec): the caches go by position, so their rows up to the copy are still right.
    // DeltaNet's states cannot be undone, which is why there is a copy.
    std::size_t start(std::span<const std::uint32_t> text);

    // Reads the last n tokens of seen in one batch of up to kBatch. The first must be at a multiple
    // of kBatch. With output, logits() is then what follows the last one. Without, the last layer
    // only moves its caches on.
    void read_batch(std::span<const std::uint32_t> seen, std::size_t n, bool output);

    // Runs the last token of seen on its own, to logits(). Returns its GPU time in ms. more says
    // that the next position follows, so it can be encoded meanwhile.
    double step(std::span<const std::uint32_t> seen, bool more);

    // Starts the last token of seen, and the GPU picks each next token from here on. Needs picks.
    void start_picks(std::span<const std::uint32_t> seen);
    struct Pick {
        Top2 top; // of the logits after the step that was running
        double gpu_ms;
    };
    // Waits for the running step. With more, the step after it is queued first, and it reads the
    // token this one picks.
    Pick next_pick(bool more);
    // Waits for a step that is still queued and drops its token.
    void stop_picks();

    [[nodiscard]] std::span<const float> logits() const { return {data(logits_), vocab_}; }
    [[nodiscard]] std::uint32_t max_tokens() const { return max_tokens_; }
    [[nodiscard]] double map_ms() const { return map_ms_; } // time spent mapping the weights

    // For the dumps and the profile.
    [[nodiscard]] std::span<const Layer> layers() const { return layers_; }
    [[nodiscard]] const Ple &ple() const { return ple_; }
    [[nodiscard]] const HcMixBuffers &head_mix() const { return head_mix_; }
    [[nodiscard]] const float *x() const { return data(x_); }
    [[nodiscard]] const float *streams() const { return data(streams_); } // hc_init
    [[nodiscard]] const float *last_streams() const { return data(last_streams_); }
    // Of the last batch, one row per token. All nullptr if layer i does not keep them.
    [[nodiscard]] const KeptBatch &kept_batch(std::size_t i) const { return kept_[i]; }
    [[nodiscard]] std::uint32_t score_row() const { return batch_ ? batch_->score_row : 0; }
    [[nodiscard]] Profile *profile() { return profile_ ? &*profile_ : nullptr; }

  private:
    Pipelines load_pipelines();
    Weights map_weights(const gguf::Model &f, const gguf::Tensor &table);
    MTL::Buffer *new_floats(std::uint32_t n);
    std::vector<Layer> make_layers(const gguf::Model &f, bool ref_f16_inputs);

    // Every step's dispatches, recorded once and rewritten for each position.
    struct Plan {
        Encoder enc;
        std::vector<std::size_t> layer_first; // each layer's first dispatch
        std::size_t pick_first = 0;
    };
    void record(Plan &plan, std::uint32_t pos);
    void encode_qsa_layer(Encoder &enc, std::size_t i, std::uint32_t pos);
    void encode_head(Encoder &enc, MTL::Buffer *in);
    void encode_pick(Encoder &enc, std::uint32_t pos);
    // What the step at pos runs, with the plan rewritten for pos.
    const Encoder &plan_step(std::size_t pos);
    MTL::CommandBuffer *encode_step(std::size_t pos);
    void set_inputs(std::span<const std::uint32_t> seen);
    void drop_steps();
    [[nodiscard]] std::vector<MTL::Buffer *> states() const;
    void clear_caches(std::size_t first_row);

    // note(johnkimec): made in this order, and the pool goes last. it takes what Metal autoreleases
    // while the engine is built.
    NS::AutoreleasePool *pool_;
    Config config_;
    std::uint32_t max_tokens_;
    const gguf::Tensor &embd_;
    std::uint64_t vocab_;
    // The final 4 -> 1 mix and the LM head.
    const gguf::Tensor &head_gamma_;
    const gguf::Tensor &head_down_;
    const gguf::Tensor &head_up_;
    const gguf::Tensor &output_w_;

    MTL::Device *device_;
    std::optional<Profile> profile_;
    AccessMap access_;                                // what each pipeline reads and writes
    std::vector<MTL::ComputePipelineState *> loaded_; // all of them, to release
    Pipelines p_;
    MTL::CommandQueue *queue_;
    std::vector<MTL::Buffer *> buffers_; // all of them, to check and release
    MTL::Buffer *token_;                 // one uint32
    MTL::Buffer *x_;
    MTL::Buffer *streams_; // hc_init, layer 0's input
    Ple ple_;
    PleHash ple_hash_;
    const std::uint8_t *ple_table_; // the first byte of the PLE table, in the mapped file
    Weights weights_;
    // note(johnkimec): signalled when the CPU has copied the rows that a queued step reads.
    MTL::SharedEvent *rows_ready_;
    std::uint64_t rows_ticket_ = 0; // the value the last queued step waits for
    std::vector<Layer> layers_;
    HcMixBuffers head_mix_; // norm, hc_norm, hc_gate, result_norm
    MTL::Buffer *logits_;
    Picker pick_;
    std::optional<BatchBuffers> batch_;
    std::vector<KeptBatch> kept_; // per layer
    MTL::ResidencySet *resident_ = nullptr;
    double map_ms_ = 0;

    Plan plan_;     // up to kKeepAll tokens
    Plan top_plan_; // after that, where the indexer picks blocks. empty if max_tokens is not above
    std::vector<LayerLinks> layer_links_;
    MTL::Buffer *last_streams_ = nullptr; // the last layer's output
    bool picks_;

    MTL::CommandBuffer *next_ = nullptr;       // the next step, encoded by step()
    MTL::CommandBuffer *running_ = nullptr;    // the step next_pick waits for, or its second part
    MTL::CommandBuffer *first_part_ = nullptr; // and its first part, if it is in two
    std::size_t running_pos_ = 0;
    std::size_t used_rows_ = 0; // the first rows of the caches, the others are still 0

    // The copy of save_states, empty if there is none. While there is one, the rows of the caches
    // up to saved_tokens_.size() belong to these tokens.
    std::vector<std::uint32_t> saved_tokens_;
    std::vector<std::byte> saved_states_; // one of states() after the other
};

} // namespace qwen4
