import sys

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

GGUF_PATH = "models/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf"
TENSOR = "blk.36.ffn_gate_exps.weight"
BLOCK_BYTES = 144
WEIGHTS_PER_BLOCK = 256
N_CHECK = 1000


def dequant_q4k(block: np.ndarray) -> np.ndarray:
    """144 bytes in, 256 fp32 weights out."""
    block = np.ascontiguousarray(block, dtype=np.uint8)
    assert block.shape == (BLOCK_BYTES,), block.shape

    # note(johnkimec): layout is d (2) | dmin (2) | scales (12) | qs (128).
    # d and dmin are fp16 -> cast to fp32 before any math, same as the C.
    d = block[0:2].view(np.float16).astype(np.float32)[0]
    dmin = block[2:4].view(np.float16).astype(np.float32)[0]
    scales = block[4:16]
    qs = block[16:144]

    # note(johnkimec): 16 six-bit numbers in 12 bytes.
    # groups 0-3: low 6 bits of bytes 0-3 (sc) and 4-7 (mn).
    # groups 4-7: low 4 bits from bytes 8-11 + the spare top 2 bits of bytes 0-7.
    # see get_scale_min_k4 in ggml-quants.c
    sc = np.empty(8, dtype=np.float32)
    mn = np.empty(8, dtype=np.float32)
    sc[:4] = scales[:4] & 0x3F
    mn[:4] = scales[4:8] & 0x3F
    sc[4:] = (scales[8:12] & 0x0F) | ((scales[:4] >> 2) & 0x30)
    mn[4:] = (scales[8:12] >> 4) | ((scales[4:8] >> 2) & 0x30)

    # note(johnkimec): 32 bytes per 64 weights. low nibbles first, then the
    # high nibbles of the SAME bytes. so w0 and w32 share a byte, not w0 and w1.
    q = np.empty(WEIGHTS_PER_BLOCK, dtype=np.float32)
    for c in range(4):
        chunk = qs[c * 32 : (c + 1) * 32]
        q[c * 64 : c * 64 + 32] = chunk & 0x0F
        q[c * 64 + 32 : c * 64 + 64] = chunk >> 4

    # note(johnkimec): w = (d * sc[g]) * q - (dmin * mn[g]), g = i // 32.
    # keep this op order or it won't match bit for bit.
    out = np.empty(WEIGHTS_PER_BLOCK, dtype=np.float32)
    for g in range(8):
        sl = slice(g * 32, (g + 1) * 32)
        out[sl] = (d * sc[g]) * q[sl] - (dmin * mn[g])
    return out


def main() -> int:
    reader = GGUFReader(GGUF_PATH)
    t = next(t for t in reader.tensors if t.name == TENSOR)
    raw = np.asarray(t.data).reshape(-1)
    print(
        f"{TENSOR}: {t.tensor_type.name}, {raw.size:,} bytes = {raw.size // BLOCK_BYTES:,} blocks"
    )

    first = raw[:BLOCK_BYTES]
    mine0 = dequant_q4k(first)
    ref0 = dequantize(first, t.tensor_type)
    if not np.array_equal(mine0, ref0):
        bad = np.flatnonzero(mine0 != ref0)
        print(f"block 0: MISMATCH, {bad.size} weights differ, first at {bad[:10]}")
        print(f"  mine: {mine0[bad[:5]]}")
        print(f"  ref:  {ref0[bad[:5]]}")
        return 1
    print("block 0: MATCH")

    chunk = raw[: N_CHECK * BLOCK_BYTES]
    ref = dequantize(chunk, t.tensor_type).reshape(N_CHECK, WEIGHTS_PER_BLOCK)
    mine = np.stack(
        [dequant_q4k(chunk[i * BLOCK_BYTES : (i + 1) * BLOCK_BYTES]) for i in range(N_CHECK)]
    )
    bad_blocks = np.flatnonzero((mine != ref).any(axis=1))
    if bad_blocks.size:
        print(f"first {N_CHECK} blocks: MISMATCH in {bad_blocks.size}, first at {bad_blocks[:10]}")
        return 1
    print(f"first {N_CHECK} blocks: MATCH")
    return 0


if __name__ == "__main__":
    sys.exit(main())
