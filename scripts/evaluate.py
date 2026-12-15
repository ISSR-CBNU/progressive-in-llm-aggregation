"""Evaluate a trained checkpoint.

Example
    python scripts/evaluate.py --config configs/crema_d/qwen_3b.yaml \
        --ckpt outputs/crema_d/qwen_3b_nq4_seed0/best.pt --split val
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from inllm_agg.build import build_encoder, build_model  # noqa: E402
from inllm_agg.data import build_loader  # noqa: E402
from inllm_agg.engine import Trainer, load_trainable_state_dict  # noqa: E402
from inllm_agg.utils import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    task = cfg["task"]["type"]

    model = build_model(cfg, device)
    load_trainable_state_dict(model, args.ckpt)
    encoder = build_encoder(cfg, device)
    loader = build_loader(cfg["data"][args.split], task, cfg["train"]["batch_size"], shuffle=False,
                          num_workers=cfg["data"].get("num_workers", 4), swmr=cfg["data"].get("swmr", False),
                          label_scale=cfg["data"].get("label_scale", 1.0))

    trainer = Trainer(model, encoder, None, None, task=task, device=device,
                      out_dir=os.path.dirname(args.ckpt) or ".", max_text_len=cfg["data"].get("max_text_len", 128),
                      loss=cfg["train"].get("loss"))
    print(json.dumps(trainer.evaluate(loader, desc=args.split), indent=2))


if __name__ == "__main__":
    main()
