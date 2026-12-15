"""Progressive in-LLM multimodal aggregation.

The unified input sequence is

    H(0) = [X_t, V_s, X~_v, V_e, A_s, X~_a, A_e, Q(0)]

text-token embeddings, the projected video tokens wrapped in <V_START>/<V_END>,
the projected audio token wrapped in <A_START>/<A_END>, followed by N_q learnable
latent queries. The sequence is processed by an unmodified decoder-only LLM; only the
final-layer latent-query states are mean-pooled and passed to a task-specific head.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import load_backbone
from .heads import build_head
from .projector import ModalityProjector

SPECIAL_TOKENS = ("<V_START>", "<V_END>", "<A_START>", "<A_END>")


@dataclass
class AggregatorOutput:
    logits: torch.Tensor
    query_states: Optional[torch.Tensor] = None
    attentions: Optional[Tuple[torch.Tensor, ...]] = None
    hidden_states: Optional[Tuple[torch.Tensor, ...]] = None
    spans: Optional[Dict[str, Tuple[int, int]]] = None


class ProgressiveInLLMAggregator(nn.Module):
    """Decoder-only LLM with learnable latent queries appended after the multimodal tokens."""

    def __init__(
        self,
        backbone: str,
        backbone_class: str = "auto",
        num_queries: int = 4,
        video_dim: int = 768,
        audio_dim: int = 512,
        task: str = "classification",
        num_outputs: int = 6,
        head_hidden_dim: int = 512,
        head_dropout: float = 0.1,
        head_sigmoid: Optional[bool] = None,
        attn_implementation: Optional[str] = "eager",
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: Optional[str] = None,
        trust_remote_code: bool = False,
        llm: Optional[nn.Module] = None,
        tokenizer=None,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.task = task

        # ---- decoder-only LLM + tokenizer (kept architecturally unchanged)
        if llm is None or tokenizer is None:
            llm, tokenizer = load_backbone(backbone, backbone_class, torch_dtype=torch_dtype,
                                           device_map=device_map, attn_implementation=attn_implementation,
                                           trust_remote_code=trust_remote_code)
        self.llm, self.tokenizer = llm, tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.llm.config.pad_token_id = self.tokenizer.eos_token_id

        # ---- modality start/end special tokens
        self.tokenizer.add_special_tokens({"additional_special_tokens": list(SPECIAL_TOKENS)})
        self.llm.resize_token_embeddings(len(self.tokenizer))
        self.register_buffer(
            "special_token_ids",
            torch.tensor(self.tokenizer.convert_tokens_to_ids(list(SPECIAL_TOKENS)), dtype=torch.long),
            persistent=False,
        )

        cfg = self.llm.config
        self.hidden_size = cfg.text_config.hidden_size if hasattr(cfg, "text_config") else cfg.hidden_size
        dtype = next(self.llm.parameters()).dtype

        # ---- learnable latent queries Q(0) in R^{N_q x d}
        #      num_queries = 0 gives the paper's baseline: no latent queries, and the hidden state of
        #      the last valid token (<A_END>, always the final position) is used for prediction.
        if num_queries > 0:
            self.latent_queries = nn.Parameter(torch.zeros(1, num_queries, self.hidden_size))
            nn.init.trunc_normal_(self.latent_queries, std=0.02)
        else:
            self.register_parameter("latent_queries", None)

        # ---- trainable projections into the LLM embedding space
        self.video_projector = ModalityProjector(video_dim, self.hidden_size).to(dtype)
        self.audio_projector = ModalityProjector(audio_dim, self.hidden_size).to(dtype)

        # ---- task-specific MLP head (kept in float32)
        self.head = build_head(task, self.hidden_size, num_outputs, head_hidden_dim, head_dropout, head_sigmoid).float()

    # ------------------------------------------------------------------ helpers
    @property
    def input_embeddings(self) -> nn.Module:
        return self.llm.get_input_embeddings()

    @staticmethod
    def compute_spans(text_len: int, video_len: int, audio_len: int, num_queries: int) -> Dict[str, Tuple[int, int]]:
        """Index ranges [start, end) of each segment in H(0)."""
        spans, pos = {}, 0
        for name, length in (("text", text_len), ("video_start", 1), ("video", video_len), ("video_end", 1),
                             ("audio_start", 1), ("audio", audio_len), ("audio_end", 1), ("queries", num_queries)):
            spans[name] = (pos, pos + length)
            pos += length
        return spans

    def build_inputs(self, input_ids, attention_mask, video_features, audio_features):
        """Construct H(0) and the matching attention mask."""
        dtype = self.input_embeddings.weight.dtype
        bsz = input_ids.size(0)

        # l2-normalise frozen-encoder features, then project
        v = self.video_projector(F.normalize(video_features.float(), p=2, dim=-1).to(dtype))
        a = self.audio_projector(F.normalize(audio_features.float(), p=2, dim=-1).to(dtype))
        if v.dim() == 2: v = v.unsqueeze(1)
        if a.dim() == 2: a = a.unsqueeze(1)

        special = self.input_embeddings(self.special_token_ids.to(input_ids.device))       # (4, d)
        v_s, v_e, a_s, a_e = (special[i].view(1, 1, -1).expand(bsz, 1, -1) for i in range(4))
        text = self.input_embeddings(input_ids)
        parts = [text, v_s, v, v_e, a_s, a, a_e]
        if self.latent_queries is not None:
            parts.append(self.latent_queries.expand(bsz, -1, -1).to(dtype))

        inputs_embeds = torch.cat(parts, dim=1)
        n_extra = inputs_embeds.size(1) - text.size(1)
        mask = torch.cat([attention_mask, attention_mask.new_ones(bsz, n_extra)], dim=1)
        spans = self.compute_spans(text.size(1), v.size(1), a.size(1), self.num_queries)
        return inputs_embeds, mask, spans

    # ------------------------------------------------------------------ forward
    def forward(self, input_ids, attention_mask, video_features, audio_features,
                output_attentions: bool = False, output_hidden_states: bool = False) -> AggregatorOutput:
        inputs_embeds, mask, spans = self.build_inputs(input_ids, attention_mask, video_features, audio_features)
        out = self.llm(inputs_embeds=inputs_embeds, attention_mask=mask, output_hidden_states=True,
                       output_attentions=output_attentions, return_dict=True)

        last = out.hidden_states[-1]
        if self.num_queries > 0:
            q0, q1 = spans["queries"]
            query_states = last[:, q0:q1, :]                        # Q(L)
            z = query_states.mean(dim=1)                            # mean pooling over N_q queries
        else:
            query_states = last[:, -1:, :]                          # baseline: last valid token (<A_END>)
            z = query_states[:, 0]
        logits = self.head(z.float())                               # task-specific MLP head

        return AggregatorOutput(
            logits=logits,
            query_states=query_states,
            attentions=out.attentions if output_attentions else None,
            hidden_states=out.hidden_states if output_hidden_states else None,
            spans=spans,
        )
