"""Replay dump_llama's input tokens on the tiny Hugging Face model.

Save next-token and router logits at each step for compare.py.
Use --mode step (default) for one token at a time or --mode full for the whole sequence.

uv run python reference/dump_hf.py --ref refs/tiny-bf16 -o refs/tiny-hf
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache, Qwen4MoeForCausalLM

ROOT = Path(__file__).resolve().parents[1]


def input_tokens(ref: Path) -> tuple[list[int], list[int]]:
    """(prompt, every token dump_llama fed). It feeds the prompt, then all generated tokens but
    the last (the last one is only an output)."""
    m = json.loads((ref / "manifest.json").read_text())
    prompt, gen = m["prompt_tokens"], m["generated_tokens"]
    n_steps = len(prompt) + max(0, len(gen) - 1)
    return prompt, (prompt + gen)[:n_steps]


def save_npy(path: Path, x: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, x.detach().to(torch.float32).cpu().numpy())


def capture_router(model: Qwen4MoeForCausalLM) -> list[list[torch.Tensor]]:
    """Hook every layer's router. calls[layer] collects its router logits in call order:
    one [1, n_experts] per step in step mode, one [n_steps, n_experts] in full mode."""
    calls: list[list[torch.Tensor]] = [[] for _ in model.model.layers]
    for i, layer in enumerate(model.model.layers):
        layer.mlp.gate.register_forward_hook(
            lambda _mod, _inp, out, i=i: calls[i].append(out[0].detach().float())
        )
    return calls


@torch.inference_mode()
def run_step(model: Qwen4MoeForCausalLM, seq: list[int]) -> list[torch.Tensor]:
    cache = DynamicCache(config=model.config)
    out = []
    for tok in seq:
        r = model(input_ids=torch.tensor([[tok]]), cache=cache, use_cache=True)
        out.append(r.logits[0, -1])
    return out


@torch.inference_mode()
def run_full(model: Qwen4MoeForCausalLM, seq: list[int]) -> list[torch.Tensor]:
    r = model(input_ids=torch.tensor([seq]), use_cache=False)
    return list(r.logits[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "tiny" / "hf")
    ap.add_argument(
        "--ref", type=Path, required=True, help="dump_llama output dir (for its tokens)"
    )
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["step", "full"], default="step")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    args = ap.parse_args()

    prompt, seq = input_tokens(args.ref)
    dtype = getattr(torch, args.dtype)
    model = Qwen4MoeForCausalLM.from_pretrained(
        args.model, dtype=dtype, attn_implementation="eager"
    ).eval()
    router_calls = capture_router(model)
    print(f"{args.model}: {args.mode}, {args.dtype}, {len(seq)} steps")

    t0 = time.perf_counter()
    logits = run_step(model, seq) if args.mode == "step" else run_full(model, seq)
    print(f"forward {time.perf_counter() - t0:.1f}s")

    router = [torch.cat(c, dim=0) for c in router_calls]  # per layer [n_steps, n_experts]
    argmax = []
    for i, lg in enumerate(logits):
        save_npy(args.out / f"step{i:03d}" / "logits.npy", lg)
        for layer, rl in enumerate(router):
            save_npy(args.out / f"step{i:03d}" / f"ffn_moe_logits-{layer}.npy", rl[i])
        argmax.append(int(lg.argmax()))
        print(f"step {i:3d}  in {seq[i]:6d}  argmax {argmax[-1]:6d}")

    (args.out / "tokens.txt").write_text("".join(f"{t}\n" for t in prompt))
    manifest = {
        "model": str(args.model),
        "engine": "hf",
        "mode": args.mode,
        "dtype": args.dtype,
        "n_vocab": int(logits[0].numel()),
        "prompt_tokens": prompt,
        "input_tokens": seq,
        "argmax": argmax,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
