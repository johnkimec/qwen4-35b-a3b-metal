"""Tiny random Qwen4: real widths, fewer layers and experts. Test fixture for engine bring-up.

uv run python reference/make_tiny.py
then reference/build_tiny.sh

The one with 8 layers for make batch-check:
uv run python reference/make_tiny.py --layers 8 --out models/tiny8
then reference/build_tiny.sh models/tiny8
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

ROOT = Path(__file__).resolve().parents[1]
TINY = ROOT / "models" / "tiny"

# note(johnkimec): only shrink what's a loop count. widths (hidden 2048, heads, head dims,
# expert dim 512, top-8, hc low rank) stay real so the engine runs the same kernels.
SHRINK = {
    "num_hidden_layers": 4,         # one 3 DeltaNet + 1 QSA cycle, --layers changes it
    "num_experts": 16,              # real 256, top-8 unchanged
    "ngram_vocab_size_base": 4096,  # real ~10M rows per head -> ~67K rows total
    "split_ngram_parts": 1,         # one shard: the converter expects exactly this many
    "num_mtp_layers": 0,
    "mtp_layer_types": None,
}

# note(johnkimec): transformers starts these at 0 or 1. an all-zero PLE conv outputs 0 and a norm
# weight of 1 does nothing, so a reference built from them cannot catch an engine that skips them.
# (name ending, mean, std, min, max) of the values in the official Q4_K_M GGUF, over all layers.
FILL = (
    (".attn_hyper_connection.hc_norm.weight", 1.02, 0.65, -5.5, 14.0),
    (".mlp_hyper_connection.hc_norm.weight", 1.20, 0.65, -1.5, 8.1),
    (".hyper_connection_mixer.hc_norm.weight", 3.37, 1.47, 0.46, 11.1),
    (".linear_attn.norm.weight", 1.10, 0.18, 0.79, 1.87),
    (".linear_attn.dt_bias", -4.22, 2.34, -10.5, 5.8),
    (".ple.conv1d.weight", -0.0018, 0.0065, -0.32, 0.054),
    (".ple.norm_conv.weight", 0.85, 0.075, 0.50, 1.25),
    (".ple.norm_key.weight", 0.92, 0.16, 0.64, 2.48),
    (".ple.norm_query.weight", 0.92, 0.16, 0.64, 2.48),
    (".indexer.k_layernorm.weight", 1.20, 0.32, -0.02, 2.11),
    (".indexer.q_layernorm.weight", 1.21, 0.28, -0.05, 2.13),
    (".self_attn.k_norm.weight", 1.51, 0.22, -0.02, 3.02),
    (".self_attn.q_norm.weight", 1.48, 0.20, -0.01, 2.06),
)
DROP = ("model_type", "architectures", "mtp", "mtp_num_hidden_layers", "transformers_version")


def tiny_config(src: Path, n_layers: int) -> Qwen4MoeTextConfig:
    full = json.loads((src / "config.json").read_text())
    text = dict(full.get("text_config", full))

    # note(johnkimec): eos lives on the top-level config in some checkpoints. PLE needs it
    # (n-grams reset on eos), so copy it down.
    if text.get("eos_token_id") is None and full.get("eos_token_id") is not None:
        text["eos_token_id"] = full["eos_token_id"]

    for k in DROP:
        text.pop(k, None)
    text.update(SHRINK, num_hidden_layers=n_layers)
    if text.get("layer_types"):
        text["layer_types"] = text["layer_types"][:n_layers]
    return Qwen4MoeTextConfig(**text)


def is_constant(p: torch.Tensor) -> bool:
    return p.numel() > 1 and bool((p == p.flatten()[0]).all())


@torch.no_grad()
def fill_constants(model: Qwen4MoeForCausalLM, seed: int) -> int:
    """Give every constant parameter random values from FILL. Returns how many it filled.
    Raises if one has no FILL entry or is still constant."""
    # note(johnkimec): its own generator, so the other weights stay those of the global seed.
    gen = torch.Generator().manual_seed(seed)
    n = 0
    for name, p in model.named_parameters():
        if not is_constant(p):
            continue
        rule = next((f for f in FILL if name.endswith(f[0])), None)
        if rule is None:
            raise RuntimeError(f"{name} is constant and has no FILL entry")
        _, mean, std, lo, hi = rule
        v = (torch.randn(p.shape, generator=gen) * std + mean).clamp(lo, hi)
        # note(johnkimec): FILL holds GGUF values. the converter adds 1 to norms stored around 0,
        # which are the ones transformers starts at 0. the conv starts at 0 too but is no norm.
        if "norm" in name and p.flatten()[0] == 0:
            v -= 1
        p.copy_(v)
        if is_constant(p):
            raise RuntimeError(f"{name} is still constant")
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B", help="HF repo for config + tokenizer (no weights)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", type=int, default=SHRINK["num_hidden_layers"], help="a multiple of 4")
    ap.add_argument("--out", type=Path, default=TINY, help="folder for hf/, the config stays in models/tiny/src")
    args = ap.parse_args()

    src = TINY / "src"
    snapshot_download(
        args.repo,
        local_dir=src,
        allow_patterns=["config.json", "generation_config.json", "tokenizer*", "tokenizer-compat/*", "*.jinja"],
    )

    cfg = tiny_config(src, args.layers)
    print(f"layers {cfg.layer_types}, experts {cfg.num_experts} top-{cfg.num_experts_per_tok}, "
          f"hidden {cfg.hidden_size}, ple layers {cfg.ple_layer_ids}")

    torch.manual_seed(args.seed)
    model = Qwen4MoeForCausalLM(cfg).to(torch.bfloat16).eval()
    print(f"filled {fill_constants(model, args.seed + 1)} constant tensors")
    n = sum(p.numel() for p in model.parameters())
    print(f"{n / 1e9:.2f}B params")

    out = args.out / "hf"
    model.save_pretrained(out)
    # note(johnkimec): the converter needs the real tokenizer next to the weights.
    for f in src.iterdir():
        if f.name.startswith("tokenizer") or f.suffix == ".jinja" or f.name == "generation_config.json":
            dst = out / f.name
            if f.is_dir():
                shutil.copytree(f, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(f, dst)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
