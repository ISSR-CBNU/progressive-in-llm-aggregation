"""Loading decoder-only LLM backbones and attaching LoRA adapters."""
from typing import Iterable, Optional, Sequence

import torch


def load_backbone(name: str, backbone_class: str = "auto", torch_dtype=torch.bfloat16,
                  device_map: Optional[str] = None, attn_implementation: Optional[str] = "eager",
                  trust_remote_code: bool = False):
    """Return (llm, tokenizer).

    backbone_class
        "auto"     : AutoModelForCausalLM (Qwen, Llama, Gemma, ...)
        "mistral3" : AutoModelForImageTextToText, which resolves to the Mistral 3
                     conditional-generation class (Ministral 3 checkpoints)
        "base"     : AutoModel, i.e. the bare decoder without an LM head
                     (used for Ministral-3-3B on KETI and Voxtral-Mini-3B on UDIVA)

    Only the final-layer hidden states are used, so the LM head is never needed.
    """
    from transformers import AutoTokenizer

    kwargs = dict(torch_dtype=torch_dtype)
    if device_map is not None:
        kwargs["device_map"] = device_map
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation

    if backbone_class == "auto":
        from transformers import AutoModelForCausalLM
        llm = AutoModelForCausalLM.from_pretrained(name, trust_remote_code=trust_remote_code, **kwargs)
    elif backbone_class == "base":
        from transformers import AutoModel
        llm = AutoModel.from_pretrained(name, trust_remote_code=trust_remote_code, **kwargs)
    elif backbone_class == "mistral3":
        from transformers import AutoModelForImageTextToText
        llm = AutoModelForImageTextToText.from_pretrained(name, ignore_mismatched_sizes=True, **kwargs)
    else:
        raise ValueError(f"Unknown backbone_class: {backbone_class!r}")

    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
    return llm, tokenizer


def apply_lora(llm, r: int = 16, alpha: int = 32, dropout: float = 0.05,
               target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
               modules_to_save: Iterable[str] = ("embed_tokens",), task_type: Optional[str] = "CAUSAL_LM"):
    """Wrap the LLM with LoRA adapters.

    ``embed_tokens`` is kept trainable so that the embeddings of the newly added
    modality start/end tokens can be learned. Use ``task_type=None`` for a bare
    ``AutoModel`` backbone (no LM head).
    """
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none", task_type=task_type,
                        target_modules=list(target_modules), modules_to_save=list(modules_to_save))
    return get_peft_model(llm, config)
