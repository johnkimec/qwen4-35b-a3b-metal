#include "engine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>
#include <variant>

namespace qwen4 {

namespace {

std::uint32_t blocks_of(std::uint64_t vocab) {
    return static_cast<std::uint32_t>((vocab + kPickBlock - 1) / kPickBlock);
}

Picker make_picker(const NewFloats &floats, const PleHash &hash, std::uint64_t vocab,
                   std::uint32_t max_tokens) {
    constexpr std::uint32_t kTopFloats = sizeof(Top2) / sizeof(float);
    const Picker p{
        .blocks = floats(blocks_of(vocab) * kTopFloats),
        .hash = floats(sizeof(PleHash) / sizeof(float)),
        .seen = floats(max_tokens + 1),
        .top = floats(max_tokens * kTopFloats),
    };
    if (p.hash != nullptr) {
        std::memcpy(p.hash->contents(), &hash, sizeof(hash));
    }
    return p;
}

MTL::Device *default_device() {
    MTL::Device *device = MTL::CreateSystemDefaultDevice();
    if (device == nullptr) {
        throw std::runtime_error("no Metal device");
    }
    return device;
}

std::uint32_t checked_length(std::uint32_t max_tokens) {
    if (max_tokens == 0 || max_tokens > kMaxLength) {
        throw std::invalid_argument("the length has to be 1 to " + std::to_string(kMaxLength) +
                                    " tokens");
    }
    return max_tokens;
}

} // namespace

Top2 top_two(std::span<const float> logits) {
    // note(johnkimec): the largest of each block first, one maximum per lane, which the compiler
    // turns into vector code. only a block that beats the second best so far is searched, and there
    // are few of those among 248320 logits.
    constexpr std::size_t kBlock = 512;
    constexpr std::size_t kLanes = 16;
    Top2 t;
    for (std::size_t first = 0; first < logits.size(); first += kBlock) {
        const auto block = logits.subspan(first, std::min(kBlock, logits.size() - first));
        std::array<float, kLanes> top{};
        top.fill(-std::numeric_limits<float>::infinity());
        for (std::size_t i = 0; i + kLanes <= block.size(); i += kLanes) {
            for (std::size_t k = 0; k < kLanes; ++k) {
                top[k] = std::max(top[k], block[i + k]);
            }
        }
        // A last block that does not fill the lanes is always searched.
        if (block.size() % kLanes == 0 && *std::ranges::max_element(top) <= t.second_logit) {
            continue;
        }
        for (std::size_t i = 0; i < block.size(); ++i) {
            const auto id = static_cast<std::uint32_t>(first + i);
            if (block[i] > t.logit) {
                t.second_id = t.id;
                t.second_logit = t.logit;
                t.id = id;
                t.logit = block[i];
            } else if (block[i] > t.second_logit) {
                t.second_id = id;
                t.second_logit = block[i];
            }
        }
    }
    return t;
}

Pipelines Engine::load_pipelines() {
    const auto load = [this](const char *file, const char *kernel) {
        Access a;
        MTL::ComputePipelineState *pso = make_pipeline(device_, file, kernel, &a);
        if (pso == nullptr) {
            throw std::runtime_error(std::string("no pipeline for ") + kernel);
        }
        loaded_.push_back(pso);
        access_[pso] = a;
        if (profile_) {
            profile_->name(pso, kernel);
        }
        return pso;
    };
    return Pipelines{
        .embed = load("embed.metal", "embed_q8_0"),
        .rms_norm = load("rms_norm.metal", "rms_norm"),
        .mul = load("elementwise.metal", "mul_f32"),
        .scale = load("elementwise.metal", "scale_f32"),
        .matvec = load("q8_0_matvec.metal", "q8_0_matvec_r1"),
        .hc_norm = load("hc.metal", "hc_norm"),
        .hc_down_q8_0 = load("hc.metal", "hc_down_q8_0"),
        .hc_down_bf16 = load("hc.metal", "hc_down_bf16"),
        .hc_up_mix_q8_0 = load("hc.metal", "hc_up_mix_q8_0"),
        .hc_up_mix_bf16 = load("hc.metal", "hc_up_mix_bf16"),
        .bf16_matvec = load("bf16_matvec.metal", "bf16_matvec_r1"),
        .gdn_gates = load("deltanet.metal", "gdn_gates"),
        .gdn_conv_norm = load("deltanet.metal", "gdn_conv_norm"),
        .gdn_recurrent = load("deltanet.metal", "gdn_recurrent"),
        .gdn_norm_gate = load("deltanet.metal", "gdn_norm_gate"),
        .hc_post = load("hc.metal", "hc_post"),
        .hc_post_norm = load("hc.metal", "hc_post_norm"),
        .swiglu = load("elementwise.metal", "swiglu_f32"),
        .f32_matvec = load("f32_matvec.metal", "f32_matvec"),
        .shexp_gate = load("ffn.metal", "shexp_gate"),
        .moe_router = load("ffn.metal", "moe_router"),
        .expert_matvec = load("q4k_matvec.metal", "q4k_matvec_id"),
        .moe_combine = load("ffn.metal", "moe_combine"),
        .ple_unpack = load("ple.metal", "ple_unpack"),
        .ple_gate_value = load("ple.metal", "ple_gate"),
        .ple_conv = load("ple.metal", "ple_conv"),
        .split_q_gate = load("qsa.metal", "split_q_gate"),
        .mul_head = load("qsa.metal", "mul_head"),
        .rope = load("qsa.metal", "rope"),
        .store_f16 = load("qsa.metal", "store_f16"),
        .indexer_new_key = load("qsa.metal", "indexer_new_key"),
        .indexer_select = load("qsa.metal", "indexer_select"),
        .qsa_attn = load("qsa.metal", "qsa_attn"),
        .qsa_attn_merge = load("qsa.metal", "qsa_attn_merge"),
        .attn_gate = load("qsa.metal", "attn_gate"),
        .rope_rounded = load("qsa.metal", "rope_rounded"),
        .indexer_scores = load("qsa.metal", "indexer_scores"),
        .top_blocks = load("qsa.metal", "top_blocks"),
        .qsa_attn_top = load("qsa.metal", "qsa_attn_top"),
        .matvec_r8 = load("q8_0_matvec.metal", "q8_0_matvec_r8"),
        .block_top_two = load("next.metal", "block_top_two"),
        .pick_next = load("next.metal", "pick_next"),
        .rms_norm_mul_1 = load("rms_norm.metal", "rms_norm_mul_1"),
        .rms_norm_mul_8 = load("rms_norm.metal", "rms_norm_mul_8"),
        .matmul_q8_0 = load("matmul.metal", "matmul_q8_0"),
        .matmul_bf16 = load("matmul.metal", "matmul_bf16"),
        .matmul_f32 = load("matmul.metal", "matmul_f32"),
        .matmul_q8_0_wide = load("matmul.metal", "matmul_q8_0_wide"),
        .matmul_bf16_wide = load("matmul.metal", "matmul_bf16_wide"),
        .matmul_q8_0_wide_one_sum = load("matmul.metal", "matmul_q8_0_wide_one_sum"),
        .matmul_bf16_wide_one_sum = load("matmul.metal", "matmul_bf16_wide_one_sum"),
        .embed_batch = load("embed.metal", "embed_batch"),
        .hc_low_batch = load("hc.metal", "hc_low_batch"),
        .hc_mix_batch = load("hc.metal", "hc_mix_batch"),
        .hc_post_batch = load("hc.metal", "hc_post_batch"),
        .gdn_gates_batch = load("deltanet.metal", "gdn_gates_batch"),
        .gdn_conv_batch = load("deltanet.metal", "gdn_conv_batch"),
        .gdn_recurrent_batch = load("deltanet.metal", "gdn_recurrent_batch"),
        .gdn_out_gate_batch = load("deltanet.metal", "gdn_out_gate_batch"),
        .shexp_gate_batch = load("ffn.metal", "shexp_gate_batch"),
        .moe_router_batch = load("ffn.metal", "moe_router_batch"),
        .expert_order = load("ffn.metal", "expert_order"),
        .expert_tiles = load("ffn.metal", "expert_tiles"),
        .experts_batch = load("q4k_matvec.metal", "q4k_experts_batch"),
        .moe_combine_batch = load("ffn.metal", "moe_combine_batch"),
        .ple_gate_batch = load("ple.metal", "ple_gate_batch"),
        .ple_conv_batch = load("ple.metal", "ple_conv_batch"),
        .rope_batch = load("qsa.metal", "rope_batch"),
        .indexer_store_batch = load("qsa.metal", "indexer_store_batch"),
        .indexer_pool_batch = load("qsa.metal", "indexer_pool_batch"),
        .indexer_store_pool_batch = load("qsa.metal", "indexer_store_pool_batch"),
        .qsa_attn_batch = load("qsa.metal", "qsa_attn_batch"),
    };
}

// The weights on the GPU. No buffer holds the PLE table.
// note(johnkimec): Metal keeps the whole of a buffer in memory once it is bound, and the table is
// 11.5 GB of which a token reads 16 rows. the CPU copies those, llama.cpp reads them on the CPU
// too. what is left of the table's shard is cut at whole pages, as a no-copy buffer has to be.
Weights Engine::map_weights(const gguf::Model &f, const gguf::Tensor &table) {
    const auto page = static_cast<std::uint64_t>(getpagesize());
    const std::uint64_t end = table.offset + table.nbytes;
    Weights w{.shards = {},
              .after_table = nullptr,
              .table_shard = table.shard,
              .after_offset = end / page * page};
    const auto map = [&](const std::uint8_t *data, std::uint64_t bytes) {
        return buffers_.emplace_back(new_no_copy_buffer(device_, data, bytes));
    };
    for (std::uint32_t i = 0; i < f.shards.size(); ++i) {
        const gguf::Mapping &m = f.shards[i].map;
        if (i != table.shard) {
            w.shards.push_back(map(m.data(), m.mapped_size()));
            continue;
        }
        w.shards.push_back(map(m.data(), (table.offset + page - 1) / page * page));
        w.after_table = map(m.data() + w.after_offset, m.mapped_size() - w.after_offset);
        // note(johnkimec): no reading ahead in the table, its rows are read one by one. llama.cpp
        // says the same about it (lazy_ranges in src/llama-mmap.cpp).
        posix_madvise(const_cast<std::uint8_t *>(m.data()) + (table.offset / page * page),
                      w.after_offset - (table.offset / page * page), POSIX_MADV_RANDOM);
    }
    return w;
}

MTL::Buffer *Engine::new_floats(std::uint32_t n) {
    return buffers_.emplace_back(
        device_->newBuffer(std::size_t{n} * sizeof(float), MTL::ResourceStorageModeShared));
}

std::vector<Layer> Engine::make_layers(const gguf::Model &f, bool ref_f16_inputs) {
    const NewFloats floats = [this](std::uint32_t n) { return new_floats(n); };
    std::vector<Layer> layers;
    for (std::size_t i = 0; i < config_.recurrent.size(); ++i) {
        const int n = static_cast<int>(i);
        if (config_.recurrent[i]) {
            layers.emplace_back(make_deltanet_layer(f, n, config_.n_experts, floats));
            continue;
        }
        QsaLayer layer = make_qsa_layer(f, n, config_.n_experts, cache_cells(max_tokens_), floats);
        if (ref_f16_inputs) {
            layer.qb.f16 = f16_input_buffers(floats);
        }
        layers.emplace_back(layer);
    }
    return layers;
}

Engine::Engine(const gguf::Model &f, const Config &config, const EngineOptions &opts)
    : pool_(NS::AutoreleasePool::alloc()->init()), config_(config),
      max_tokens_(checked_length(opts.max_tokens)), embd_(embedding_table(f)), vocab_(embd_.ne[1]),
      head_gamma_(need(f, "output_hc_norm.weight", gguf::Type::F32, kHc, 1)),
      head_down_(need(f, "output_hc_down.weight", gguf::Type::BF16, kHc, kLowRank)),
      head_up_(need(f, "output_hc_up.weight", gguf::Type::BF16, kLowRank, kHc)),
      output_w_(need(f, "output.weight", gguf::Type::Q8_0, kEmbd, vocab_)),
      device_(default_device()),
      profile_(opts.profile ? std::optional<Profile>(std::in_place, device_, opts.profile_kernels)
                            : std::nullopt),
      p_(load_pipelines()), queue_(device_->newCommandQueue()), token_(new_floats(1)),
      x_(new_floats(kEmbd)), streams_(new_floats(kHc)),
      ple_(make_ple(f, [this](std::uint32_t n) { return new_floats(n); })),
      ple_hash_(read_ple_hash(f.meta(), ple_.table.ne[1])),
      ple_table_(f.shards.at(ple_.table.shard).map.data() + ple_.table.offset),
      weights_(map_weights(f, ple_.table)), rows_ready_(device_->newSharedEvent()),
      layers_(make_layers(f, opts.ref_f16_inputs)),
      head_mix_(mix_buffers([this](std::uint32_t n) { return new_floats(n); })),
      logits_(new_floats(static_cast<std::uint32_t>(vocab_))),
      pick_(make_picker([this](std::uint32_t n) { return new_floats(n); }, ple_hash_, vocab_,
                        max_tokens_)),
      kept_(layers_.size()), plan_{.enc = Encoder(access_), .layer_first = {}},
      top_plan_{.enc = Encoder(access_), .layer_first = {}}, layer_links_(layers_.size()),
      picks_(opts.picks) {
    if (opts.batch) {
        batch_ = batch_buffers([this](std::uint32_t n) { return new_floats(n); }, config_.n_experts,
                               cache_cells(max_tokens_));
    }
    // The last layer works attn_pregate out for one token only.
    for (std::size_t i = 0; i < opts.keep_batch.size() && i + 1 < layers_.size(); ++i) {
        if (opts.keep_batch[i] && std::holds_alternative<QsaLayer>(layers_[i])) {
            kept_[i] = {.pregate = new_floats(kBatch * kAttnOut),
                        .score = new_floats(kBatch * cache_cells(max_tokens_) / kIdxBlock),
                        .blocks = new_floats(kBatch * kTopBlocks)};
        }
    }
    if (std::ranges::find(buffers_, nullptr) != buffers_.end() || rows_ready_ == nullptr) {
        throw std::runtime_error("buffer allocation failed");
    }

    // The weights and buffers mapped for the GPU now, not when the first command buffer uses them.
    // note(johnkimec): llama.cpp does the same while it loads a model (ggml_metal_buffer_rset_init
    // in ggml-metal-device.m), so its prompt time does not include this either.
    const auto map_start = std::chrono::steady_clock::now();
    resident_ = make_resident(device_, buffers_);
    if (resident_ == nullptr) {
        throw std::runtime_error("the model does not fit in GPU memory");
    }
    queue_->addResidencySet(resident_);
    const std::chrono::duration<double, std::milli> map_ms =
        std::chrono::steady_clock::now() - map_start;
    map_ms_ = map_ms.count();
    record(plan_, 0);
    if (max_tokens_ > kKeepAll) {
        record(top_plan_, kKeepAll);
    }
}

Engine::~Engine() {
    drop_steps();
    resident_->endResidency();
    resident_->release();
    for (MTL::Buffer *b : buffers_) {
        b->release();
    }
    queue_->release();
    rows_ready_->release();
    for (MTL::ComputePipelineState *pso : loaded_) {
        pso->release();
    }
    device_->release();
    pool_->release();
}

// Waits for the queued step, and forgets the one that is only encoded.
void Engine::drop_steps() {
    stop_picks();
    if (next_ != nullptr) {
        std::exchange(next_, nullptr)->release();
    }
}

// The states of DeltaNet and PLE. With the caches of QSA they are all that is kept from token to
// token.
std::vector<MTL::Buffer *> Engine::states() const {
    std::vector<MTL::Buffer *> kept{ple_.hist};
    for (const Layer &layer : layers_) {
        if (const auto *deltanet = std::get_if<DeltaNetLayer>(&layer)) {
            kept.insert(kept.end(), {deltanet->db.conv_state, deltanet->db.gdn_state});
        }
    }
    return kept;
}

// Zeroes the rows from first_row on, as they were before anything was read.
void Engine::clear_caches(std::size_t first_row) {
    if (first_row >= used_rows_) {
        return;
    }
    for (const Layer &layer : layers_) {
        if (const auto *qsa = std::get_if<QsaLayer>(&layer)) {
            for (MTL::Buffer *cache : {qsa->qb.k_cache, qsa->qb.v_cache, qsa->qb.idx_cache}) {
                const std::size_t row = cache->length() / cache_cells(max_tokens_);
                std::memset(static_cast<std::byte *>(cache->contents()) + (first_row * row), 0,
                            (used_rows_ - first_row) * row);
            }
        }
    }
    used_rows_ = first_row;
}

void Engine::reset() {
    drop_steps();
    saved_tokens_.clear();
    if (used_rows_ == 0) {
        return; // nothing was read yet
    }
    for (MTL::Buffer *b : states()) {
        std::memset(b->contents(), 0, b->length());
    }
    clear_caches(0);
}

void Engine::save_states(std::span<const std::uint32_t> seen) {
    saved_tokens_.assign(seen.begin(), seen.end());
    const std::vector<MTL::Buffer *> kept = states();
    std::size_t bytes = 0;
    for (const MTL::Buffer *b : kept) {
        bytes += b->length();
    }
    saved_states_.resize(bytes);
    std::byte *to = saved_states_.data();
    for (MTL::Buffer *b : kept) {
        std::memcpy(to, b->contents(), b->length());
        to += b->length();
    }
}

std::size_t Engine::start(std::span<const std::uint32_t> text) {
    const std::size_t n = saved_tokens_.size();
    if (n == 0 || n >= text.size() || !std::ranges::equal(saved_tokens_, text.first(n))) {
        reset();
        return 0;
    }
    drop_steps();
    const std::byte *from = saved_states_.data();
    for (MTL::Buffer *b : states()) {
        std::memcpy(b->contents(), from, b->length());
        from += b->length();
    }
    clear_caches(n);
    // note(johnkimec): a step that fills no block stores a pooled key with row 0 (encode_indexer).
    // nothing reads it, but the batches up to here have left it 0.
    for (const Layer &layer : layers_) {
        if (const auto *qsa = std::get_if<QsaLayer>(&layer)) {
            auto *row = static_cast<std::uint16_t *>(qsa->qb.idx_cache->contents()); // f16
            std::fill_n(row + kIdxDim, kIdxDim, std::uint16_t{0});
        }
    }
    return n;
}

// QSA layer i at position pos. Its arguments, cache offsets and sizes are the only things that
// change from token to token.
void Engine::encode_qsa_layer(Encoder &enc, std::size_t i, std::uint32_t pos) {
    encode_layer(enc, p_, weights_, std::get<QsaLayer>(layers_[i]), layer_links_[i],
                 {.eps = config_.eps, .freq_base = config_.freq_base, .pos = pos});
}

// The output norm is a blend without inject rows. Then the LM head, a vocab-long matvec. in is
// nullptr if the last layer did the blend's norm.
void Engine::encode_head(Encoder &enc, MTL::Buffer *in) {
    encode_hc_mix(enc, p_, HcMixWeights{weights_, head_gamma_, head_down_, head_up_, 0}, in,
                  head_mix_, config_.eps);
    enc.group("LM head");
    encode_matvec<8>(enc, p_.matvec_r8, weights_, output_w_, head_mix_.mixed, logits_, kEmbd,
                     static_cast<std::uint32_t>(vocab_));
}

// The step's two largest logits (to pick_.top), and what the next step reads, the token and its PLE
// rows.
void Engine::encode_pick(Encoder &enc, std::uint32_t pos) {
    const PickArgs args{static_cast<std::uint32_t>(vocab_), blocks_of(vocab_), pos};
    enc.group("rest");
    enc.setComputePipelineState(p_.block_top_two);
    enc.setBuffer(logits_, 0, 0);
    enc.setBuffer(pick_.blocks, 0, 1);
    enc.setBytes(&args, sizeof(args), 2);
    enc.dispatchThreadgroups(MTL::Size(args.n_blocks, 1, 1), MTL::Size(kSimdWidth, 1, 1));
    enc.setComputePipelineState(p_.pick_next);
    enc.setBuffer(pick_.blocks, 0, 0);
    enc.setBuffer(pick_.hash, 0, 1);
    enc.setBuffer(pick_.seen, 0, 2);
    enc.setBuffer(token_, 0, 3);
    enc.setBuffer(ple_.row_ids, 0, 4);
    enc.setBuffer(pick_.top, 0, 5);
    enc.setBytes(&args, sizeof(args), 6);
    enc.dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(kSimdWidth, 1, 1));
}

// The dispatches of the token at position pos.
void Engine::record(Plan &plan, std::uint32_t pos) {
    Encoder &enc = plan.enc;
    const EmbedArgs embed_args{kEmbd, kStreams};
    enc.group("rest");
    // Embedding: x, and the streams as 4 copies of it (hc_init).
    enc.setComputePipelineState(p_.embed);
    weights_.bind(enc, embd_, 0);
    enc.setBuffer(token_, 0, 1);
    enc.setBuffer(x_, 0, 2);
    enc.setBuffer(streams_, 0, 3);
    enc.setBytes(&embed_args, sizeof(embed_args), 4);
    enc.dispatchThreads(MTL::Size(kEmbd, 1, 1), MTL::Size(256, 1, 1));

    const std::size_t n_layers = layers_.size();
    MTL::Buffer *in = streams_; // each layer's input, the output of the one before
    for (std::size_t i = 0; i < n_layers; ++i) {
        if (i == kPleLayer) {
            // PLE is the first to read ple_.rows, so a step can be cut before it.
            enc.split();
            encode_ple(enc, p_, weights_, ple_, in, config_.eps);
            in = ple_.streams;
        }
        plan.layer_first.push_back(enc.size());
        // PLE changes the streams between two layers, so a norm before it would be of no use.
        layer_links_[i] = {.in = in, .normed = i > 0 && i != kPleLayer, .next = std::nullopt};
        if (i + 1 == n_layers) {
            layer_links_[i].next = NextBlend{&head_gamma_, &head_mix_};
        } else if (i + 1 != kPleLayer) {
            layer_links_[i].next =
                std::visit([](const auto &l) { return NextBlend{l.w.attn_gamma, &l.b.attn_mix}; },
                           layers_[i + 1]);
        }
        if (const auto *deltanet = std::get_if<DeltaNetLayer>(&layers_[i])) {
            encode_layer(enc, p_, weights_, *deltanet, layer_links_[i], config_.eps);
        } else {
            encode_qsa_layer(enc, i, pos);
        }
        in = std::visit([](const auto &l) { return l.b.out; }, layers_[i]);
    }
    last_streams_ = in;
    encode_head(enc, nullptr);
    plan.pick_first = enc.size();
    if (picks_) {
        encode_pick(enc, pos);
    }
}

const Encoder &Engine::plan_step(std::size_t pos) {
    if (pos >= max_tokens_) {
        throw std::logic_error("no step at position " + std::to_string(pos) +
                               ", the caches are full");
    }
    used_rows_ = std::max(used_rows_, pos + 1);
    const auto at = static_cast<std::uint32_t>(pos);
    Plan &plan = at < kKeepAll ? plan_ : top_plan_;
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        if (std::holds_alternative<QsaLayer>(layers_[i])) {
            plan.enc.rewrite(plan.layer_first[i]);
            encode_qsa_layer(plan.enc, i, at);
        }
    }
    if (picks_) {
        plan.enc.rewrite(plan.pick_first);
        encode_pick(plan.enc, at);
    }
    plan.enc.end_rewrite();
    return plan.enc;
}

// The command buffer of one step.
MTL::CommandBuffer *Engine::encode_step(std::size_t pos) {
    return encode_pass(queue_, plan_step(pos), profile());
}

// The token and its rows of the PLE table, which the step reads.
// note(johnkimec): hashed on the CPU as llama.cpp does. it needs only the token ids, which the CPU
// has before the step starts.
void Engine::set_inputs(std::span<const std::uint32_t> seen) {
    std::memcpy(token_->contents(), &seen.back(), sizeof(std::uint32_t));
    const auto rows = ple_rows(ple_hash_, seen);
    copy_ple_rows(ple_table_, rows, ple_.rows->contents());
}

void Engine::read_batch(std::span<const std::uint32_t> seen, std::size_t n, bool output) {
    const std::size_t first = seen.size() - n;
    if (!batch_ || n == 0 || n > kBatch || first % kBatch != 0 || seen.size() > max_tokens_) {
        throw std::logic_error("read_batch: a batch of " + std::to_string(n) + " at position " +
                               std::to_string(first));
    }
    used_rows_ = std::max(used_rows_, seen.size());
    std::memcpy(batch_->tokens->contents(), &seen[first], n * sizeof(std::uint32_t));
    std::vector<std::uint32_t> row_ids;
    row_ids.reserve(n * kPleHeads);
    for (std::size_t t = 0; t < n; ++t) {
        const auto rows = ple_rows(ple_hash_, seen.first(first + t + 1));
        row_ids.insert(row_ids.end(), rows.begin(), rows.end());
    }
    copy_ple_rows(ple_table_, row_ids, batch_->ple_rows->contents());
    Encoder enc(access_);
    const std::uint32_t last_row =
        encode_batch(enc, p_, weights_, *batch_,
                     {.eps = config_.eps,
                      .freq_base = config_.freq_base,
                      .pos = static_cast<std::uint32_t>(first)},
                     static_cast<std::uint32_t>(n), embd_, layers_, ple_, kept_, output);
    if (output) {
        // The last token's streams to where the one-token path has them.
        const EltArgs copy_args{kHc, 1.0F};
        enc.setComputePipelineState(p_.scale);
        enc.setBuffer(batch_->streams, std::size_t{last_row} * kHc * sizeof(float), 0);
        enc.setBuffer(last_streams_, 0, 1);
        enc.setBytes(&copy_args, sizeof(copy_args), 2);
        dispatch_elementwise(enc, kHc);
        encode_head(enc, last_streams_);
    }
    if (run_pass(encode_pass(queue_, enc, profile()), [] {}, profile()) < 0) {
        throw std::runtime_error("the GPU failed on a batch of the prompt");
    }
}

double Engine::step(std::span<const std::uint32_t> seen, bool more) {
    const std::size_t pos = seen.size() - 1;
    set_inputs(seen);
    // note(johnkimec): the next step is encoded while the GPU runs this one. it needs only its
    // position, since the token and the PLE rows are read from buffers when it starts. a profile
    // reads one step's timestamps before it can take the next one's.
    MTL::CommandBuffer *cb = next_ != nullptr ? next_ : encode_step(pos);
    next_ = nullptr;
    const double gpu_ms = run_pass(
        cb,
        [&] {
            if (!profile_ && more) {
                next_ = encode_step(pos + 1);
            }
        },
        profile());
    if (gpu_ms < 0) {
        throw std::runtime_error("the GPU failed at position " + std::to_string(pos));
    }
    return gpu_ms;
}

// note(johnkimec): each step reads what the one before picked, so it is queued while that one runs.
// with the CPU in between, the GPU waited 0.7 ms per token, mostly for the driver to start the next
// command buffer.
void Engine::start_picks(std::span<const std::uint32_t> seen) {
    set_inputs(seen);
    std::ranges::copy(seen, static_cast<std::uint32_t *>(pick_.seen->contents()));
    running_pos_ = seen.size() - 1;
    running_ = encode_step(running_pos_);
    running_->commit();
}

// note(johnkimec): the next step reads the PLE rows of the token that the running one picks, and
// the CPU copies them. it is queued in two command buffers. the first, the embedding and layer 0,
// does not need the rows. the second waits for rows_ready_ before it starts, and the first one runs
// meanwhile. that costs 0.45 ms per token over a table that stays in memory. measured on the real
// model, one command buffer that waits costs 0.7 ms, and one queued after the copy about 2 ms,
// most of it the driver getting it ready.
Engine::Pick Engine::next_pick(bool more) {
    MTL::CommandBuffer *first_part = nullptr;
    MTL::CommandBuffer *rest = nullptr;
    if (more) {
        const Encoder &enc = plan_step(running_pos_ + 1);
        first_part = encode_pass(queue_, enc, nullptr, Part::kBeforeSplit);
        first_part->commit();
        rest = encode_pass(queue_, enc, nullptr, Part::kFromSplit, rows_ready_, ++rows_ticket_);
        rest->commit();
    }
    // Waits for the last part first, the one before it is then done too.
    double gpu_ms = finish_pass(running_, nullptr);
    if (first_part_ != nullptr) {
        const double first_ms = finish_pass(first_part_, nullptr);
        gpu_ms = gpu_ms < 0 || first_ms < 0 ? -1.0 : gpu_ms + first_ms;
    }
    first_part_ = first_part;
    running_ = rest;
    // Signalled even after a failure, or the queued step would wait for ever.
    if (rest != nullptr) {
        const auto *row_ids = static_cast<const std::uint32_t *>(ple_.row_ids->contents());
        copy_ple_rows(ple_table_, {row_ids, kPleHeads}, ple_.rows->contents());
        rows_ready_->setSignaledValue(rows_ticket_);
    }
    if (gpu_ms < 0) {
        throw std::runtime_error("the GPU failed at position " + std::to_string(running_pos_));
    }
    return {static_cast<const Top2 *>(pick_.top->contents())[running_pos_++], gpu_ms};
}

void Engine::stop_picks() {
    if (running_ != nullptr) {
        finish_pass(std::exchange(running_, nullptr), nullptr);
    }
    if (first_part_ != nullptr) {
        finish_pass(std::exchange(first_part_, nullptr), nullptr);
    }
}

} // namespace qwen4
