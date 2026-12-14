"""Tiny random Qwen4: real widths, fewer layers and experts. Test fixture for engine bring-up.

uv run python reference/make_tiny.py
then reference/build_tiny.sh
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
    "num_hidden_layers": 4,         # one 3 DeltaNet + 1 QSA cycle
    "num_experts": 16,              # real 256, top-8 unchanged
    "ngram_vocab_size_base": 4096,  # real ~10M rows per head -> ~67K rows total
    "split_ngram_parts": 1,         # one shard; the converter expects exactly this many
    "num_mtp_layers": 0,
    "mtp_layer_types": None,
}
DROP = ("model_type", "architectures", "mtp", "mtp_num_hidden_layers", "transformers_version")


def tiny_config(src: Path) -> Qwen4MoeTextConfig:
    full = json.loads((src / "config.json").read_text())
    text = dict(full.get("text_config", full))

    # note(johnkimec): eos lives on the top-level config in some checkpoints. PLE needs it
    # (n-grams reset on eos), so copy it down.
    if text.get("eos_token_id") is None and full.get("eos_token_id") is not None:
        text["eos_token_id"] = full["eos_token_id"]

    for k in DROP:
        text.pop(k, None)
    text.update(SHRINK)
    if text.get("layer_types"):
        text["layer_types"] = text["layer_types"][: SHRINK["num_hidden_layers"]]
    return Qwen4MoeTextConfig(**text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B", help="HF repo for config + tokenizer (no weights)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = TINY / "src"
    snapshot_download(
        args.repo,
        local_dir=src,
        allow_patterns=["config.json", "generation_config.json", "tokenizer*", "tokenizer-compat/*", "*.jinja"],
    )

    cfg = tiny_config(src)
    print(f"layers {cfg.layer_types}, experts {cfg.num_experts} top-{cfg.num_experts_per_tok}, "
          f"hidden {cfg.hidden_size}, ple layers {cfg.ple_layer_ids}")

    torch.manual_seed(args.seed)
    model = Qwen4MoeForCausalLM(cfg).to(torch.bfloat16).eval()
    n = sum(p.numel() for p in model.parameters())
    print(f"{n / 1e9:.2f}B params")

    out = TINY / "hf"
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
