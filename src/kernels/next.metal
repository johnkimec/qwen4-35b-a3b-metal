// The next token and its PLE rows, picked on the GPU, so that the next step can wait in the queue
// while this one runs. The same choice as top_two in src/engine.cpp and ple_rows in src/layers.cpp.
#include <metal_stdlib>
using namespace metal;

// Same layout as Top2 in src/kernel_args.h.
struct Top2 {
    uint id;
    uint second_id;
    float logit;
    float second_logit;
};

// Same layout as PickArgs in src/kernel_args.h.
struct PickArgs {
    uint n_logits;
    uint n_blocks; // blocks of 1024 logits, the last one may be shorter
    uint step;     // the step that gave the logits, its token's position
};

// Same layout as PleHash in src/kernel_args.h.
struct PleHash {
    ulong eos;
    ulong multiplier[3];
    ulong offset[16];
    ulong vocab[16];
};

constant uint kNone = 0xFFFFFFFFu; // no token yet

// A lane's two best so far, with one more logit. Ids must come in rising order.
static inline void add(thread Top2& t, uint id, float logit) {
    if (logit > t.logit) {
        t.second_id = t.id;
        t.second_logit = t.logit;
        t.id = id;
        t.logit = logit;
    } else if (logit > t.second_logit) {
        t.second_id = id;
        t.second_logit = logit;
    }
}

// The two best of all 32 lanes. The lowest id of equal logits wins.
static inline Top2 best_two(Top2 mine) {
    Top2 t;
    t.logit = simd_max(mine.logit);
    t.id = simd_min(mine.logit == t.logit ? mine.id : kNone);
    // The winner's lane goes on with its second best.
    const bool won = mine.id == t.id;
    const float logit = won ? mine.second_logit : mine.logit;
    const uint id = won ? mine.second_id : mine.id;
    t.second_logit = simd_max(logit);
    t.second_id = simd_min(logit == t.second_logit ? id : kNone);
    return t;
}

// The two largest of each block of 1024 logits, one SIMD group per block.
kernel void block_top_two(device const float* logits [[buffer(0)]],
                          device Top2* blocks        [[buffer(1)]],
                          constant PickArgs& a       [[buffer(2)]],
                          uint block [[threadgroup_position_in_grid]],
                          uint lane  [[thread_index_in_simdgroup]]) {
    Top2 mine = {kNone, kNone, -INFINITY, -INFINITY};
    for (uint k = 0; k < 1024; k += 32) {
        const uint id = block * 1024 + k + lane;
        if (id < a.n_logits) {
            add(mine, id, logits[id]);
        }
    }
    const Top2 t = best_two(mine);
    if (lane == 0) {
        blocks[block] = t;
    }
}

// The two largest of all blocks (to top[step]). The largest is the next token, which goes to token
// and after the tokens seen so far. Then the rows its 2-gram and 3-gram pick from the PLE table,
// one per lane. One SIMD group.
// note(johnkimec): an earlier EOS hides itself and everything before it, as in ple_rows.
kernel void pick_next(device const Top2* blocks [[buffer(0)]],
                      constant PleHash& h       [[buffer(1)]],
                      device uint* seen         [[buffer(2)]],
                      device uint* token        [[buffer(3)]],
                      device uint* rows         [[buffer(4)]],
                      device Top2* top          [[buffer(5)]],
                      constant PickArgs& a      [[buffer(6)]],
                      uint lane [[thread_index_in_simdgroup]]) {
    Top2 mine = {kNone, kNone, -INFINITY, -INFINITY};
    for (uint b = lane; b < a.n_blocks; b += 32) {
        const Top2 t = blocks[b];
        add(mine, t.id, t.logit);
        add(mine, t.second_id, t.second_logit);
    }
    const Top2 t = best_two(mine);

    const ulong before = seen[a.step]; // the token before the new one
    const ulong before2 = before != h.eos && a.step > 0 ? seen[a.step - 1] : h.eos;
    ulong mixed = (ulong(t.id) * h.multiplier[0]) ^ (before * h.multiplier[1]);
    if (lane >= 8) {
        mixed ^= before2 * h.multiplier[2];
    }
    if (lane < 16) {
        rows[lane] = uint(mixed % h.vocab[lane] + h.offset[lane]);
    }
    if (lane == 0) {
        top[a.step] = t;
        token[0] = t.id;
        seen[a.step + 1] = t.id;
    }
}
