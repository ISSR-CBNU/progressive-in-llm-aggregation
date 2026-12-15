"""CPU smoke tests with a tiny randomly-initialised decoder-only LLM (no downloads)."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from inllm_agg.analysis import modality_attention_ratio  # noqa: E402
from inllm_agg.engine import load_trainable_state_dict, trainable_state_dict  # noqa: E402
from inllm_agg.engine.metrics import classification_metrics, regression_metrics  # noqa: E402
from inllm_agg.models import ProgressiveInLLMAggregator, apply_lora  # noqa: E402
from inllm_agg.utils import load_config  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def tiny_llm_and_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "<eos>", "i", "am", "so", "happy", "sad", "today"])}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>")
    cfg = LlamaConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128)
    cfg._attn_implementation = "eager"
    return LlamaForCausalLM(cfg), tokenizer


def build(task="classification", num_outputs=6, nq=4):
    llm, tok = tiny_llm_and_tokenizer()
    return ProgressiveInLLMAggregator("tiny", num_queries=nq, task=task, num_outputs=num_outputs,
                                      head_hidden_dim=16, llm=llm, tokenizer=tok)


def batch(model, bsz=2):
    tok = model.tokenizer(["i am so happy today", "sad"], return_tensors="pt", padding=True)
    return tok["input_ids"][:bsz], tok["attention_mask"][:bsz], torch.randn(bsz, 16, 768), torch.randn(bsz, 1, 512)


def test_sequence_layout_follows_paper():
    model = build(nq=4)
    ids, mask, v, a = batch(model)
    embeds, full_mask, spans = model.build_inputs(ids, mask, v, a)
    T = ids.size(1)
    # H(0) = [X_t, V_s, X~_v, V_e, A_s, X~_a, A_e, Q(0)]
    assert spans["text"] == (0, T)
    assert spans["video_start"] == (T, T + 1) and spans["video"] == (T + 1, T + 17) and spans["video_end"] == (T + 17, T + 18)
    assert spans["audio_start"] == (T + 18, T + 19) and spans["audio"] == (T + 19, T + 20) and spans["audio_end"] == (T + 20, T + 21)
    assert spans["queries"] == (T + 21, T + 25)
    assert embeds.shape[1] == full_mask.shape[1] == T + 25
    # latent queries are the last N_q positions and match the learnable parameter
    assert torch.allclose(embeds[0, -4:], model.latent_queries[0].to(embeds.dtype))
    # padded text positions stay masked, all added positions are visible
    assert torch.equal(full_mask[:, :T], mask) and bool(full_mask[:, T:].all())


@pytest.mark.parametrize("task,n", [("classification", 6), ("regression", 5)])
def test_forward_shapes(task, n):
    model = build(task=task, num_outputs=n, nq=8)
    out = model(*batch(model), output_attentions=True)
    assert out.logits.shape == (2, n)
    assert out.query_states.shape == (2, 8, model.hidden_size)
    if task == "regression":
        assert bool(((out.logits >= 0) & (out.logits <= 1)).all())


def test_lora_training_step_and_checkpoint_roundtrip(tmp_path):
    model = build()
    model.llm = apply_lora(model.llm, r=4, alpha=8)
    q_before = model.latent_queries.detach().clone()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    out = model(*batch(model))
    torch.nn.functional.cross_entropy(out.logits, torch.tensor([1, 2])).backward()
    opt.step()
    assert not torch.allclose(q_before, model.latent_queries.detach())

    names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any("lora_" in n for n in names) and "latent_queries" in names
    assert any(n.startswith("video_projector") for n in names) and any(n.startswith("head") for n in names)
    assert not any("lora_" not in n and "self_attn.q_proj.base_layer" in n for n in names)   # base LLM frozen

    path = tmp_path / "best.pt"
    torch.save(trainable_state_dict(model), path)
    fresh = build()
    fresh.llm = apply_lora(fresh.llm, r=4, alpha=8)
    load_trainable_state_dict(fresh, str(path))
    assert torch.allclose(fresh.latent_queries, model.latent_queries)


def test_attention_ratio_sums_to_one():
    model = build(nq=4)
    ids, mask, v, a = batch(model)
    out = model(ids, mask, v, a, output_attentions=True)
    ratio = modality_attention_ratio(out.attentions, out.spans, last_k=2, text_mask=mask)
    total = ratio["text"] + ratio["video"] + ratio["audio"]
    assert total.shape == (2, 4) and torch.allclose(total, torch.ones_like(total), atol=1e-5)


def test_metrics():
    m = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert m["UA"] == pytest.approx(0.75) and m["WA"] == pytest.approx(0.75)
    r = regression_metrics([[0.5] * 5, [0.5] * 5], [[0.6] * 5, [0.4] * 5])
    assert r["1-MAE"] == pytest.approx(0.9) and r["MSE"] == pytest.approx(0.01)



class _FakeEncoder(torch.nn.Module):
    """Stands in for frozen CLIP/CLAP: returns fixed-size random features."""
    def forward(self, frames, waveform):
        return torch.randn(frames.size(0), 16, 768), torch.randn(frames.size(0), 1, 512)


def test_trainer_fit_end_to_end(tmp_path):
    from transformers import get_cosine_schedule_with_warmup
    from inllm_agg.engine import Trainer

    torch.manual_seed(0)
    model = build()
    model.llm = apply_lora(model.llm, r=4, alpha=8)
    data = [{"frames": torch.zeros(2, 16, 3, 4, 4), "waveform": torch.zeros(2, 10),
             "label": torch.tensor([0, 1]), "text": ["i am happy", "so sad today"]} for _ in range(3)]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    sched = get_cosine_schedule_with_warmup(opt, 1, 6)
    trainer = Trainer(model, _FakeEncoder(), opt, sched, task="classification", device="cpu", out_dir=str(tmp_path))
    summary = trainer.fit(data, data, epochs=2, test_loader=data)
    assert (tmp_path / "best.pt").exists() and (tmp_path / "history.json").exists()
    assert set(summary["test"]) >= {"UA", "WA", "F1", "loss"}


@pytest.mark.parametrize("task,swmr", [("classification", False), ("regression", True)])
def test_h5_dataset(tmp_path, task, swmr):
    import h5py
    from inllm_agg.data import build_loader

    path = tmp_path / "split.h5"
    n = 3
    with h5py.File(path, "w", libver="latest") as f:
        f["video"] = np.zeros((n, 16, 3, 8, 8), dtype=np.float32)
        f["audio"] = np.zeros((n, 32), dtype=np.float32)
        f["label"] = np.arange(n) if task == "classification" else np.random.rand(n, 5).astype(np.float32)
        f.create_dataset("transcription", data=[b"i am happy", b"so sad", b"today"])
    b = next(iter(build_loader(str(path), task, batch_size=2, shuffle=False, num_workers=0, swmr=swmr)))
    assert b["frames"].shape == (2, 16, 3, 8, 8) and b["waveform"].shape == (2, 32)
    assert b["text"] == ["i am happy", "so sad"]
    if task == "classification":
        assert b["label"].dtype == torch.long and b["label"].shape == (2,)
    else:
        assert b["label"].dtype == torch.float32 and b["label"].shape == (2, 5)




def test_label_scale_and_head_sigmoid(tmp_path):
    import h5py
    from inllm_agg.data import MultimodalH5Dataset

    path = tmp_path / "keti.h5"
    with h5py.File(path, "w") as f:
        f["video"] = np.zeros((1, 16, 3, 8, 8), dtype=np.float32)
        f["audio"] = np.zeros((1, 32), dtype=np.float32)
        f["label"] = np.full((1, 5), 60.0, dtype=np.float32)
        f.create_dataset("transcription", data=[b"i am happy"])
    assert torch.allclose(MultimodalH5Dataset(str(path), "regression", label_scale=120)[0]["label"], torch.full((5,), 0.5))

    llm, tok = tiny_llm_and_tokenizer()
    lin = ProgressiveInLLMAggregator("tiny", num_queries=2, task="regression", num_outputs=5, head_sigmoid=False,
                                     head_hidden_dim=16, llm=llm, tokenizer=tok)
    assert not isinstance(lin.head[-1], torch.nn.Sigmoid)
    assert isinstance(build(task="regression", num_outputs=5).head[-1], torch.nn.Sigmoid)


def test_l1_loss_constant_lr_and_early_stopping(tmp_path):
    from inllm_agg.build import build_optim
    from inllm_agg.engine import Trainer

    torch.manual_seed(0)
    model = build(task="regression", num_outputs=5)
    model.llm = apply_lora(model.llm, r=4, alpha=8)
    cfg = {"optim": {"lr": 1e-6, "scheduler": "none"}, "train": {"epochs": 5}}
    opt, sched = build_optim(cfg, model, steps_per_epoch=1)
    data = [{"frames": torch.zeros(2, 16, 3, 4, 4), "waveform": torch.zeros(2, 10),
             "label": torch.rand(2, 5), "text": ["i am happy", "so sad today"]}]
    trainer = Trainer(model, _FakeEncoder(), opt, sched, task="regression", device="cpu", out_dir=str(tmp_path),
                      selection_metric="MSE", selection_mode="min", loss="l1", early_stopping_patience=1)
    assert isinstance(trainer.criterion, torch.nn.L1Loss)
    trainer.fit(data, data, epochs=50)
    assert sched.get_last_lr()[0] == pytest.approx(1e-6)          # constant LR
    import json
    hist = json.load(open(tmp_path / "history.json"))["history"]
    assert len(hist) < 50                                          # stopped early


def test_bare_decoder_backbone():
    """backbone_class: base -> AutoModel (no LM head) + LoRA with task_type=None."""
    from transformers import LlamaModel

    llm, tok = tiny_llm_and_tokenizer()
    bare = LlamaModel(llm.config)
    model = ProgressiveInLLMAggregator("tiny", num_queries=4, task="regression", num_outputs=5,
                                       head_hidden_dim=16, llm=bare, tokenizer=tok)
    model.llm = apply_lora(model.llm, r=4, alpha=8, task_type=None)
    out = model(*batch(model))
    assert out.logits.shape == (2, 5) and out.query_states.shape == (2, 4, 32)



PAPER_NQ = {  # best N_q per backbone in Tables 3 and 4
    "crema_d": [4, 4, 16, 16, 4, 4, 8, 8], "ravdess": [4, 32, 16, 8, 8, 32, 8, 4],
    "first_impression_v2": [64, 32, 16, 32, 16, 16, 64, 32], "keti": [8, 8, 8, 8, 8, 8, 16, 8],
    "udiva_v0.5": [64, 16, 8, 4, 8, 8, 4, 4],
}
BACKBONES = ["qwen_3b", "llama_3b", "voxtral_3b", "gemma_4b", "qwen_7b", "llama_8b", "ministral_8b", "gemma_7b"]


@pytest.mark.parametrize("dataset", sorted(PAPER_NQ))
def test_paper_configs(dataset):
    metric = {"crema_d": "UA", "ravdess": "UA", "udiva_v0.5": "MSE"}.get(dataset, "1-MAE")
    for name, nq in zip(BACKBONES, PAPER_NQ[dataset]):
        cfg = load_config(os.path.join(ROOT, "configs", dataset, f"{name}.yaml"))
        assert cfg["model"]["num_queries"] == nq and cfg["paper"]["metric"] == metric
        assert cfg["train"]["selection_metric"] == metric and cfg["lora"]["r"] == 16
        assert isinstance(cfg["optim"]["lr"], float)
        if dataset == "keti":
            assert cfg["data"]["label_scale"] == 120 and cfg["train"]["loss"] == "l1" and cfg["optim"]["lr"] == 1e-6
        if dataset == "udiva_v0.5":
            assert cfg["optim"]["lr"] == (1e-6 if nq == 64 else 1e-5) and cfg["train"]["selection_mode"] == "min"


def test_baseline_uses_last_token():
    model = build(nq=0)
    assert model.latent_queries is None
    ids, mask, v, a = batch(model)
    embeds, _, spans = model.build_inputs(ids, mask, v, a)
    assert embeds.shape[1] == ids.size(1) + 21 and spans["queries"][0] == spans["queries"][1]
    out = model(ids, mask, v, a, output_hidden_states=True)
    assert out.logits.shape == (2, 6)
    assert torch.allclose(out.query_states[:, 0], out.hidden_states[-1][:, -1])

