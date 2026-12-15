"""Trainable projection from a frozen-encoder feature space into the LLM embedding space."""
import torch.nn as nn


class ModalityProjector(nn.Sequential):
    """LayerNorm -> Linear -> GELU -> Linear -> LayerNorm.

    Linear layers use Xavier-uniform initialisation with a small gain (0.01) so that the
    projected tokens start close to zero and do not disturb the pretrained LLM early in training.
    """

    def __init__(self, in_dim: int, out_dim: int, init_gain: float = 0.01, ln_eps: float = 1e-4):
        super().__init__(
            nn.LayerNorm(in_dim, eps=ln_eps),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim, eps=ln_eps),
        )
        for layer in self:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight, gain=init_gain)
                nn.init.zeros_(layer.bias)
