"""Task-specific MLP heads applied to the mean-pooled latent-query representation."""
from typing import Optional

import torch.nn as nn


class MLPHead(nn.Sequential):
    def __init__(self, in_dim: int, num_outputs: int, hidden_dim: int = 512, dropout: float = 0.1, sigmoid: bool = False):
        layers = [nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
                  nn.Linear(hidden_dim, num_outputs)]
        if sigmoid:
            layers.append(nn.Sigmoid())
        super().__init__(*layers)


def build_head(task: str, in_dim: int, num_outputs: int, hidden_dim: int = 512, dropout: float = 0.1,
               sigmoid: Optional[bool] = None) -> nn.Module:
    """classification: emotion classes (logits); regression: OCEAN trait scores.

    ``sigmoid`` bounds regression outputs to [0, 1]; ``None`` means "True for regression".
    """
    if task == "classification":
        return MLPHead(in_dim, num_outputs, hidden_dim, dropout)
    if task == "regression":
        return MLPHead(in_dim, num_outputs, hidden_dim, dropout, sigmoid=True if sigmoid is None else sigmoid)
    raise ValueError(f"Unknown task: {task!r} (expected 'classification' or 'regression')")
