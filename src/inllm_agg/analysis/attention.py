"""Modality-wise attention analysis (Sec. 4.8).

For a modality M in {T, V, A}, the score of the n-th latent query is the attention from q_n to the
tokens of M, averaged over the tokens of M and over the final four transformer layers; the scores are
then normalised across the three modalities to give an attention ratio.
"""
from typing import Dict, Sequence, Tuple

import torch

MODALITY_SPANS = {"text": ("text",), "video": ("video",), "audio": ("audio",)}


def modality_attention_ratio(attentions: Sequence[torch.Tensor], spans: Dict[str, Tuple[int, int]],
                             last_k: int = 4, text_mask: torch.Tensor = None) -> Dict[str, torch.Tensor]:
    """
    attentions : per-layer tensors (B, heads, L, L) from the LLM (``output_attentions=True``)
    spans      : segment ranges from ``ProgressiveInLLMAggregator.compute_spans``
    text_mask  : optional (B, text_len) attention mask so that padded text tokens are ignored
    returns    : {"text"|"video"|"audio": (B, N_q)} attention ratios that sum to 1 over modalities
    """
    q0, q1 = spans["queries"]
    layers = torch.stack([a.float().mean(dim=1) for a in attentions[-last_k:]])  # (k, B, L, L), head-averaged
    q_rows = layers[:, :, q0:q1, :].mean(dim=0)                                  # (B, N_q, L)

    scores = {}
    for name, (seg,) in MODALITY_SPANS.items():
        s0, s1 = spans[seg]
        block = q_rows[:, :, s0:s1]                                              # (B, N_q, |M|)
        if name == "text" and text_mask is not None:
            m = text_mask[:, None, :].float()
            scores[name] = (block * m).sum(-1) / m.sum(-1).clamp(min=1)
        else:
            scores[name] = block.mean(-1)
    total = sum(scores.values())
    return {k: v / total for k, v in scores.items()}
