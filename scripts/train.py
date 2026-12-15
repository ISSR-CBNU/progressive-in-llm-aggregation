"""Train progressive in-LLM multimodal aggregation.

Example
    python scripts/train.py --config configs/crema_d/qwen_3b.yaml                      # paper's best N_q
    python scripts/train.py --config configs/crema_d/qwen_3b.yaml model.num_queries=0  # baseline
    python scripts/train.py --config configs/crema_d/qwen_3b.yaml --seed 1 model.num_queries=16
"""
import argparse
import json
import logging
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from inllm_agg.build import build_encoder, build_model, build_optim  # noqa: E402
from inllm_agg.data import build_loader  # noqa: E402
from inllm_agg.engine import Trainer  # noqa: E402
from inllm_agg.utils import count_parameters, load_config, set_seed, setup_logging  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. model.num_queries=16")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed = args.seed if args.seed is not None else cfg["train"].get("seed", 0)
    name = os.path.splitext(os.path.basename(args.config))[0]
    nq = cfg["model"]["num_queries"]
    variant = f"nq{nq}" if nq > 0 else "baseline"
    out_dir = args.out_dir or os.path.join(cfg["train"].get("out_root", "outputs"), cfg["data"]["name"],
                                           f"{name}_{variant}_seed{seed}")
    setup_logging(out_dir)
    set_seed(seed)
    log = logging.getLogger("train")
    log.info("config: %s", json.dumps(cfg))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    task, d, tr = cfg["task"]["type"], cfg["data"], cfg["train"]

    model = build_model(cfg, device)
    trainable, total = count_parameters(model)
    log.info("trainable parameters: %.2fM / %.2fM", trainable / 1e6, total / 1e6)
    encoder = build_encoder(cfg, device)

    def loader(split, shuffle=False):
        return build_loader(d[split], task, tr["batch_size"], shuffle=shuffle,
                            num_workers=d.get("num_workers", 4), swmr=d.get("swmr", False),
                            label_scale=d.get("label_scale", 1.0))

    train_loader, val_loader = loader("train", shuffle=True), loader("val")
    test_loader = loader("test") if d.get("test") else None

    optimizer, scheduler = build_optim(cfg, model, len(train_loader))
    trainer = Trainer(model, encoder, optimizer, scheduler, task=task, device=device, out_dir=out_dir,
                      max_text_len=d.get("max_text_len", 128), grad_clip=tr.get("grad_clip", 1.0),
                      selection_metric=tr["selection_metric"], selection_mode=tr.get("selection_mode", "max"),
                      loss=tr.get("loss"), early_stopping_patience=tr.get("early_stopping_patience"))
    summary = trainer.fit(train_loader, val_loader, tr["epochs"], test_loader)
    log.info("done: %s", summary)


if __name__ == "__main__":
    main()
