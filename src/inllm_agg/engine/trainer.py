"""Training / evaluation loop."""
from __future__ import annotations

import json
import logging
import os
from typing import Dict, Optional

import torch
import torch.nn as nn
from tqdm import tqdm

from .metrics import classification_metrics, regression_metrics

log = logging.getLogger(__name__)


def trainable_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Only parameters that are trained (LoRA, embeddings, queries, projectors, head)."""
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in names}


def load_trainable_state_dict(model: nn.Module, path: str) -> None:
    """Load trainable parameters; fail loudly if the checkpoint does not match the model."""
    state = torch.load(path, map_location="cpu")
    _, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in checkpoint: {unexpected[:5]} ...")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    missing = sorted(trainable - set(state))
    if missing:
        raise RuntimeError(f"{len(missing)} trainable parameters missing from checkpoint, e.g. {missing[:3]}")


LOSSES = {"ce": nn.CrossEntropyLoss, "mse": nn.MSELoss, "l1": nn.L1Loss}


class Trainer:
    def __init__(self, model, encoder, optimizer, scheduler, task: str, device, out_dir: str,
                 max_text_len: int = 128, grad_clip: float = 1.0,
                 selection_metric: str = "UA", selection_mode: str = "max",
                 loss: Optional[str] = None, early_stopping_patience: Optional[int] = None):
        self.model, self.encoder = model, encoder
        self.optimizer, self.scheduler = optimizer, scheduler
        self.task, self.device, self.out_dir = task, device, out_dir
        self.max_text_len, self.grad_clip = max_text_len, grad_clip
        self.selection_metric, self.selection_mode = selection_metric, selection_mode
        loss = loss or ("ce" if task == "classification" else "mse")
        if loss not in LOSSES:
            raise ValueError(f"Unknown loss: {loss!r} (expected one of {sorted(LOSSES)})")
        self.criterion = LOSSES[loss]()
        self.patience = early_stopping_patience
        os.makedirs(out_dir, exist_ok=True)

    # ------------------------------------------------------------------ one step
    def _forward(self, batch):
        tok = self.model.tokenizer(batch["text"], return_tensors="pt", padding=True, truncation=True,
                                   max_length=self.max_text_len).to(self.device)
        video, audio = self.encoder(batch["frames"].to(self.device), batch["waveform"].to(self.device))
        out = self.model(tok["input_ids"], tok["attention_mask"], video, audio)
        labels = batch["label"].to(self.device)
        return out.logits, labels

    def train_epoch(self, loader, epoch: int) -> float:
        self.model.train()
        total = 0.0
        pbar = tqdm(loader, desc=f"train {epoch}", leave=False)
        for batch in pbar:
            logits, labels = self._forward(batch)
            loss = self.criterion(logits, labels)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip)
            self.optimizer.step()
            self.scheduler.step()
            total += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{self.scheduler.get_last_lr()[0]:.2e}")
        return total / max(len(loader), 1)

    @torch.no_grad()
    def evaluate(self, loader, desc: str = "eval") -> Dict[str, float]:
        self.model.eval()
        ys, ps, total = [], [], 0.0
        for batch in tqdm(loader, desc=desc, leave=False):
            logits, labels = self._forward(batch)
            total += self.criterion(logits, labels).item()
            ys.append(labels.cpu())
            ps.append(logits.argmax(-1).cpu() if self.task == "classification" else logits.float().cpu())
        y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
        metrics = classification_metrics(y, p) if self.task == "classification" else regression_metrics(y, p)
        metrics["loss"] = total / max(len(loader), 1)
        return metrics

    # ------------------------------------------------------------------ full run
    def fit(self, train_loader, val_loader, epochs: int, test_loader: Optional[object] = None) -> Dict:
        better = (lambda a, b: a > b) if self.selection_mode == "max" else (lambda a, b: a < b)
        best, best_epoch, history = None, -1, []
        ckpt = os.path.join(self.out_dir, "best.pt")

        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader, epoch)
            val = self.evaluate(val_loader, desc=f"val {epoch}")
            history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val.items()}})
            score = val[self.selection_metric]
            log.info("epoch %d | train loss %.4f | val %s", epoch, train_loss,
                     " ".join(f"{k}={v:.4f}" for k, v in val.items()))
            if best is None or better(score, best):
                best, best_epoch = score, epoch
                torch.save(trainable_state_dict(self.model), ckpt)
                log.info("  new best %s = %.4f (saved to %s)", self.selection_metric, best, ckpt)
            elif self.patience and epoch - best_epoch >= self.patience:
                log.info("early stopping: no improvement for %d epochs", self.patience)
                break

        summary = {"best_epoch": best_epoch, f"best_val_{self.selection_metric}": best}
        if test_loader is not None:
            load_trainable_state_dict(self.model, ckpt)
            summary["test"] = self.evaluate(test_loader, desc="test")
            log.info("test %s", summary["test"])

        with open(os.path.join(self.out_dir, "history.json"), "w") as f:
            json.dump({"history": history, "summary": summary}, f, indent=2)
        return summary
