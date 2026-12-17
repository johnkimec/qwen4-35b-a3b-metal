// gguf_map: wrap each mmap'd GGUF shard in one no-copy Metal buffer, and check that the GPU reads
// the same bytes as the CPU. CAR-7.
//
//   build/release/bin/gguf_map models/Qwen4-35B-A3B-Q4_K_M-0000?-of-00003.gguf
//
// For each shard, the buffer must point at the mapping itself (no copy). Then the GPU and CPU
// hash the same bytes (src/kernels/hash.metal) twice. Once per 1 MB chunk of the whole buffer,
// and once over the first 1 MB of each tensor with the buffer bound at the tensor's offset, the
// way the engine will bind weights.

#include "gguf.h"
#include "metal_util.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <thread>
#include <vector>

namespace {

using qwen4::gguf::File;
using Clock = std::chrono::steady_clock;

constexpr std::uint64_t kMB = 1ULL << 20U;
constexpr std::uint32_t kChunkWords = kMB / 4; // 1 MB per threadgroup
constexpr std::uint32_t kThreads = 256;        // per threadgroup
constexpr int kMaxReported = 5;

double gb(std::uint64_t bytes) { return static_cast<double>(bytes) / 1e9; }

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Same layout as HashArgs in hash.metal.
struct HashArgs {
    std::uint64_t n_words;
    std::uint32_t chunk_words;
    std::uint32_t pad = 0;
};

// Same as mix() in hash.metal.
std::uint32_t mix(std::uint32_t w, std::uint32_t i) {
    return (w ^ (i * 0x9E3779B1U)) * 0x85EBCA77U;
}

// A run of 4-byte words, counted from some base pointer.
struct Words {
    std::uint64_t first = 0;
    std::uint64_t count = 0;
};

// Sum of mix(word i, i) for i in w, the CPU side of hash_chunks.
std::uint32_t cpu_hash(const std::uint8_t *base, Words w) {
    std::uint32_t h = 0;
    for (std::uint64_t i = w.first; i < w.first + w.count; ++i) {
        std::uint32_t x = 0;
        std::memcpy(&x, base + (i * 4), sizeof(x));
        h += mix(x, static_cast<std::uint32_t>(i));
    }
    return h;
}

// One hash per kChunkWords chunk of n_words words at base, on all CPU cores.
std::vector<std::uint32_t> cpu_chunks(const std::uint8_t *base, std::uint64_t n_words) {
    const std::uint64_t n_chunks = (n_words + kChunkWords - 1) / kChunkWords;
    std::vector<std::uint32_t> out(n_chunks);
    const unsigned n_threads = std::max(1U, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (unsigned t = 0; t < n_threads; ++t) {
        pool.emplace_back([&out, base, n_words, n_chunks, n_threads, t] {
            for (std::uint64_t c = t; c < n_chunks; c += n_threads) {
                const std::uint64_t first = c * kChunkWords;
                out[c] =
                    cpu_hash(base, {first, std::min<std::uint64_t>(kChunkWords, n_words - first)});
            }
        });
    }
    for (std::thread &th : pool) {
        th.join();
    }
    return out;
}

// Names of the tensors that overlap bytes [begin, end) of the file, for a mismatch report.
std::string tensors_in(const File &f, std::uint64_t begin, std::uint64_t end) {
    std::string names;
    if (begin < f.data_offset) {
        names = "header";
    }
    for (const auto &t : f.tensors) {
        if (t.offset < end && t.offset + t.nbytes > begin) {
            names += (names.empty() ? "" : ", ") + t.name;
            if (names.size() > 200) {
                return names + ", ...";
            }
        }
    }
    return names.empty() ? "padding" : names;
}

struct Ctx {
    MTL::Device *device;
    MTL::CommandQueue *queue;
    MTL::ComputePipelineState *pso;
};

// Whole buffer, one threadgroup per 1 MB chunk. Returns false after printing on a mismatch.
bool check_chunks(const Ctx &ctx, const File &f, MTL::Buffer *buf) {
    const std::uint64_t n_words = f.map.mapped_size() / 4;
    const std::uint64_t n_chunks = (n_words + kChunkWords - 1) / kChunkWords;
    MTL::Buffer *out =
        ctx.device->newBuffer(n_chunks * sizeof(std::uint32_t), MTL::ResourceStorageModeShared);
    if (out == nullptr) {
        qwen4::die("newBuffer failed");
        return false;
    }
    const HashArgs args{n_words, kChunkWords, 0};
    const qwen4::Encode encode = [&](MTL::ComputeCommandEncoder *enc) {
        enc->setComputePipelineState(ctx.pso);
        enc->setBuffer(buf, 0, 0);
        enc->setBuffer(out, 0, 1);
        enc->setBytes(&args, sizeof(args), 2);
        enc->dispatchThreadgroups(MTL::Size(n_chunks, 1, 1), MTL::Size(kThreads, 1, 1));
    };

    // note(johnkimec): the first command buffer that uses the buffer makes it resident, which
    // wires every page and reads from the SSD whatever is not in the page cache yet. host time
    // shows that cost, GPU time does not.
    auto t0 = Clock::now();
    const double first_gpu_ms = qwen4::run(ctx.queue, encode);
    const double first_host_ms = ms_since(t0);
    if (first_gpu_ms < 0) {
        out->release();
        return false;
    }
    std::printf("  first GPU pass: %.0f ms host, %.1f ms GPU\n", first_host_ms, first_gpu_ms);

    t0 = Clock::now();
    const std::vector<std::uint32_t> cpu = cpu_chunks(f.map.data(), n_words);
    const double cpu_ms = ms_since(t0);
    const auto *gpu = static_cast<const std::uint32_t *>(out->contents());
    std::uint64_t bad = 0;
    for (std::uint64_t c = 0; c < n_chunks; ++c) {
        if (gpu[c] == cpu[c]) {
            continue;
        }
        if (bad < kMaxReported) {
            const std::uint64_t begin = c * kMB;
            const std::uint64_t end = std::min(begin + kMB, f.map.size());
            std::printf("  chunk %llu (bytes %llu..%llu): gpu %08x, cpu %08x, in %s\n",
                        static_cast<unsigned long long>(c), static_cast<unsigned long long>(begin),
                        static_cast<unsigned long long>(end), gpu[c], cpu[c],
                        tensors_in(f, begin, end).c_str());
        }
        ++bad;
    }
    std::printf("  chunks: %llu of %llu (1 MB each) differ, CPU hash took %.0f ms\n",
                static_cast<unsigned long long>(bad), static_cast<unsigned long long>(n_chunks),
                cpu_ms);
    if (bad != 0) {
        out->release();
        return false;
    }

    // note(johnkimec): one number, not a sweep. the hash does ~10 integer ops per 16 bytes, so
    // this is a lower bound on what a plain read of the mapped weights reaches.
    const auto t = qwen4::time_runs(ctx.queue, encode, {.warmup = 1, .iters = 5});
    out->release();
    if (!t) {
        return false;
    }
    std::printf("  hash read: %.1f GB/s (median of 5, %.1f ms)\n",
                gb(f.map.mapped_size()) / (t->gpu_median_ms / 1e3), t->gpu_median_ms);
    return true;
}

// First 1 MB of every tensor, with the buffer bound at the tensor's offset. One command buffer,
// one dispatch per tensor. Returns false after printing on a mismatch.
bool check_tensors(const Ctx &ctx, const File &f, MTL::Buffer *buf) {
    const std::size_t n = f.tensors.size();
    // note(johnkimec): shard 1 of the real model holds only metadata (the vocab), and Metal
    // returns no buffer for length 0.
    if (n == 0) {
        std::printf("  tensors: none in this shard\n");
        return true;
    }
    MTL::Buffer *out =
        ctx.device->newBuffer(n * sizeof(std::uint32_t), MTL::ResourceStorageModeShared);
    if (out == nullptr) {
        qwen4::die("newBuffer failed");
        return false;
    }
    std::vector<std::uint64_t> n_words(n);
    for (std::size_t i = 0; i < n; ++i) {
        n_words[i] = std::min(f.tensors[i].nbytes, kMB) / 4;
    }
    // note(johnkimec): Metal wants a device buffer offset aligned to the type the kernel loads
    // (uint4, 16 bytes). tensor offsets are multiples of general.alignment (32 bytes), and
    // gguf.cpp checks that on open.
    const qwen4::Encode encode = [&](MTL::ComputeCommandEncoder *enc) {
        enc->setComputePipelineState(ctx.pso);
        for (std::size_t i = 0; i < n; ++i) {
            if (n_words[i] == 0) {
                continue;
            }
            const HashArgs args{n_words[i], static_cast<std::uint32_t>((n_words[i] + 3) / 4 * 4),
                                0};
            enc->setBuffer(buf, f.tensors[i].offset, 0);
            enc->setBuffer(out, i * sizeof(std::uint32_t), 1);
            enc->setBytes(&args, sizeof(args), 2);
            enc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(kThreads, 1, 1));
        }
    };
    if (qwen4::run(ctx.queue, encode) < 0) {
        out->release();
        return false;
    }
    const auto *gpu = static_cast<const std::uint32_t *>(out->contents());
    std::size_t bad = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto &t = f.tensors[i];
        if (n_words[i] == 0) {
            continue;
        }
        const std::uint32_t cpu = cpu_hash(f.map.data() + t.offset, {0, n_words[i]});
        if (gpu[i] == cpu) {
            continue;
        }
        if (bad < kMaxReported) {
            std::printf("  tensor %s (offset %llu): gpu %08x, cpu %08x\n", t.name.c_str(),
                        static_cast<unsigned long long>(t.offset), gpu[i], cpu);
        }
        ++bad;
    }
    out->release();
    std::printf("  tensors: %zu of %zu differ (first 1 MB of each, bound at its offset)\n", bad, n);
    return bad == 0;
}

// Wraps one shard and runs both checks. nullptr after printing if anything failed.
MTL::Buffer *map_shard(const Ctx &ctx, const File &f) {
    std::printf("\n%s\n  %.3f GB file, %.3f GB mapped (whole 16 KB pages), %zu tensors\n",
                f.path.c_str(), gb(f.map.size()), gb(f.map.mapped_size()), f.tensors.size());
    MTL::Buffer *buf = qwen4::new_no_copy_buffer(ctx.device, f.map.data(), f.map.mapped_size());
    if (buf == nullptr) {
        qwen4::die("newBufferWithBytesNoCopy failed");
        return nullptr;
    }
    if (buf->contents() != f.map.data() || buf->length() != f.map.mapped_size()) {
        qwen4::die("the buffer is not the mapping (Metal copied it)");
        buf->release();
        return nullptr;
    }
    std::printf("  no copy: buffer contents() is the mmap address %p\n", buf->contents());
    if (!check_chunks(ctx, f, buf) || !check_tensors(ctx, f, buf)) {
        buf->release();
        return nullptr;
    }
    return buf;
}

int run_gguf_map(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: gguf_map shard.gguf [shard.gguf ...]\n");
        return 2;
    }
    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    MTL::Device *device = MTL::CreateSystemDefaultDevice();
    if (device == nullptr) {
        return qwen4::die("no Metal device");
    }
    std::printf("device: %s, maxBufferLength %.1f GB, working-set limit %.1f GB\n",
                device->name()->utf8String(), gb(device->maxBufferLength()),
                gb(device->recommendedMaxWorkingSetSize()));
    MTL::ComputePipelineState *pso = qwen4::make_pipeline(device, "hash.metal", "hash_chunks");
    if (pso == nullptr) {
        return 1;
    }
    MTL::CommandQueue *queue = device->newCommandQueue();
    const Ctx ctx{device, queue, pso};

    // note(johnkimec): files is declared first so it is destroyed last. a buffer must be
    // released before its mapping is unmapped, or the GPU could read freed pages.
    std::vector<File> files;
    files.reserve(static_cast<std::size_t>(argc - 1));
    std::vector<MTL::Buffer *> buffers;
    std::uint64_t total = 0;
    for (int i = 1; i < argc; ++i) {
        files.push_back(File::open(argv[i]));
        MTL::Buffer *buf = map_shard(ctx, files.back());
        if (buf == nullptr) {
            return 1;
        }
        buffers.push_back(buf);
        total += files.back().map.mapped_size();
    }

    std::printf("\nall %zu shards wrapped: %.2f GB of buffers, Metal reports %.2f GB allocated "
                "(working-set limit %.1f GB)\n",
                buffers.size(), gb(total), gb(device->currentAllocatedSize()),
                gb(device->recommendedMaxWorkingSetSize()));
    std::printf("OK: the GPU reads the same bytes as the CPU in every shard\n");

    for (MTL::Buffer *buf : buffers) {
        buf->release();
    }
    queue->release();
    pso->release();
    device->release();
    pool->release();
    return 0;
}

} // namespace

// note(johnkimec): File::open, std::vector and std::thread can throw, and main must not.
int main(int argc, char **argv) {
    try {
        return run_gguf_map(argc, argv);
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
