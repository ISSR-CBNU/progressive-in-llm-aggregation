"""Build model, encoder, optimiser and scheduler from a config dict."""
import torch

from .models import ProgressiveInLLMAggregator, apply_lora

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def build_model(cfg, device):
    m, t = cfg["model"], cfg["task"]
    model = ProgressiveInLLMAggregator(
        backbone=m["backbone"],
        backbone_class=m.get("backbone_class", "auto"),
        num_queries=m["num_queries"],
        video_dim=m.get("video_dim", 768),
        audio_dim=m.get("audio_dim", 512),
        task=t["type"],
        num_outputs=t["num_outputs"],
        head_hidden_dim=m.get("head_hidden_dim", 512),
        head_dropout=m.get("head_dropout", 0.1),
        head_sigmoid=m.get("head_sigmoid"),
        attn_implementation=m.get("attn_implementation", "eager"),
        torch_dtype=DTYPES[m.get("dtype", "bfloat16")],
        device_map=str(device),
        trust_remote_code=m.get("trust_remote_code", False),
    )
    lora = cfg["lora"]
    model.llm = apply_lora(model.llm, r=lora["r"], alpha=lora["alpha"], dropout=lora["dropout"],
                           target_modules=lora["target_modules"], modules_to_save=lora["modules_to_save"],
                           task_type=None if m.get("backbone_class") == "base" else "CAUSAL_LM")
    return model.to(device)


def build_encoder(cfg, device):
    from .models.encoders import FrozenMultimodalEncoder
    e = cfg.get("encoders", {})
    return FrozenMultimodalEncoder(clip_name=e.get("clip", "ViT-L/14"), clap_ckpt=e.get("clap_ckpt"), device=device)


def build_optim(cfg, model, steps_per_epoch: int):
    """AdamW over the trainable parameters + an LR schedule.

    optim.scheduler
        "cosine" : linear warm-up (optim.warmup_ratio) then cosine decay  [emotion recognition]
        "none"   : constant learning rate                                 [personality benchmarks]
    """
    o = cfg["optim"]
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=o["lr"], weight_decay=o.get("weight_decay", 0.01))
    kind = o.get("scheduler", "cosine")
    if kind == "cosine":
        from transformers import get_cosine_schedule_with_warmup
        total = steps_per_epoch * cfg["train"]["epochs"]
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(total * o.get("warmup_ratio", 0.1)), total)
    elif kind in ("none", None):
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    else:
        raise ValueError(f"Unknown optim.scheduler: {kind!r} (expected 'cosine' or 'none')")
    return optimizer, scheduler
