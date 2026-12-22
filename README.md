<div align="center">

# Progressive In-LLM Multimodal Aggregation for Affective Computing

**Taewan Kim** · **Xu Qiu** · **Bongjae Kim**<sup>\*</sup>

Department of Computer Engineering, Chungbuk National University, Cheongju, South Korea
<br><sup>\*</sup>Corresponding author

<!-- Optional: to show the official WACV 2027 logo, save it as assets/wacv2027_logo.png and uncomment the next line.
<a href="https://wacv.thecvf.com/"><img src="assets/wacv2027_logo.png" height="64" alt="WACV 2027"></a>
-->

[![Accepted at WACV 2027](https://img.shields.io/badge/Accepted%20at-WACV%202027-4b44ce.svg?style=for-the-badge)](https://wacv.thecvf.com/)

[![Paper](https://img.shields.io/badge/Paper-Coming%20Soon-lightgrey.svg)](#)
[![Project Page](https://img.shields.io/badge/Project-Page-cc785c.svg)](https://issr-cbnu.github.io/progressive-in-llm-aggregation/)
[![BibTeX](https://img.shields.io/badge/Cite-BibTeX-blue.svg)](#citation)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Method](#method) · [Results](#results) · [Analysis](#analysis) · [Quick Start](#quick-start) · [Citation](#citation)

</div>

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="Overview of the proposed progressive in-LLM multimodal aggregation framework">
</p>

<p align="center"><em>Learnable latent queries are appended to the preserved text, video and audio tokens and aggregate multimodal information progressively, layer by layer, inside a decoder-only LLM, instead of compressing modalities before the LLM.</em></p>

> **TL;DR** Instead of compressing modalities before the LLM, we keep all text, video and audio tokens and let a few learnable latent queries aggregate them **inside** a decoder-only LLM, layer by layer, through its own self-attention.

> [!NOTE]
> Accepted to **WACV 2027**. The paper link will be added once the proceedings are published.

## Highlights

- **Aggregation inside the LLM.** Modality tokens are kept intact, and a small set of latent queries gathers multimodal evidence through the LLM's own causal self-attention, with no pre-LLM aggregation module and no change to the LLM architecture.
- **Consistent gains.** Improvements over the corresponding baselines on five emotion and personality benchmarks with eight decoder-only LLMs (Qwen, Llama, Gemma, Mistral families, 3B–8B), including **+7.95%p UA on CREMA-D**.
- **Better than common aggregators.** Outperforms mean pooling, single-token (CLS) aggregation, the Perceiver Resampler and the Q-Former under matched settings.
- **Cheap.** With four latent queries, the overhead is +0.03 GB memory and +0.24 ms latency (Qwen-3B, CREMA-D).

## Results at a Glance

| Dataset | Metric | Best backbone | Baseline | Ours | Δ |
|:--|:--|:--|:-:|:-:|:-:|
| CREMA-D | UA (%) ↑ | Ministral-8B | 68.16 | **74.56** | +6.40 |
| RAVDESS | UA (%) ↑ | Gemma-7B | 77.46 | **79.45** | +1.99 |
| First Impression v2 | 1 − MAE ↑ | Gemma-7B | 0.9209 | **0.9222** | +0.0013 |
| KETI | 1 − MAE ↑ | Qwen-3B | 0.9105 | **0.9145** | +0.0040 |
| UDIVA v0.5 | MSE ↓ | Qwen-3B | 1.0356 | **0.9781** | −0.0575 |

Best configuration per dataset and its own baseline. The largest gain over a baseline is **+7.95%p UA** with Gemma-7B on CREMA-D (65.43 → 73.38). Results for all eight backbones are in [Results](#results).

## Quick Start

```bash
# 1. install (Python 3.10, PyTorch 2.10)
pip install -r requirements.txt && pip install -e .

# 2. prepare the HDF5 files under data/ (see docs/DATA.md)

# 3. train ours (paper's best N_q) and the baseline
python scripts/train.py --config configs/crema_d/qwen_3b.yaml
python scripts/train.py --config configs/crema_d/qwen_3b.yaml model.num_queries=0

# 4. evaluate
python scripts/evaluate.py --config configs/crema_d/qwen_3b.yaml \
    --ckpt outputs/crema_d/qwen_3b_nq4_seed0/best.pt
```

Details: [Installation](#installation) · [Data preparation](#data-preparation) · [Training](#training) · [Configs](#configs)

## Method

Given text, video, and audio inputs, modality-specific representations are projected into the embedding space of a decoder-only LLM and combined with a set of learnable latent queries to form a unified input sequence. Unlike conventional query-based interfaces such as the Perceiver Resampler and Q-Former, which aggregate modality representations before LLM processing, our framework preserves the modality tokens and performs aggregation within the LLM. The latent queries are propagated together with the multimodal tokens across transformer layers, progressively accumulating task-relevant information through causal self-attention. After the final transformer layer, the latent-query representations are mean pooled and passed to a task-specific MLP head for prediction:

$$
\hat{y} = \mathrm{MLP}\Big(\frac{1}{N_q}\sum_{i=1}^{N_q} Q^{(L)}_i\Big)
$$

**Multimodal encoders and projection.**

- *Text:* tokenized with the tokenizer of each LLM backbone and truncated to a maximum of 128 tokens.
- *Video:* 16 uniformly sampled frames are fed into a frozen CLIP visual encoder (768-dimensional representation per frame), ℓ2-normalized, and mapped to the LLM embedding dimension through a trainable linear projection.
- *Audio:* a frozen CLAP encoder produces a 512-dimensional global representation from the input waveform, which is ℓ2-normalized and projected into the LLM embedding space.

**Multimodal token construction.**

$$
H^{(0)} = \left[\, X_t,\ V_s,\ \tilde{X}_v,\ V_e,\ A_s,\ \tilde{X}_a,\ A_e,\ Q^{(0)} \,\right]
$$

where $X_t$ denotes the text-token embeddings, $V_s$ and $V_e$ are the start and end tokens for the visual modality, and $A_s$ and $A_e$ are the corresponding tokens for the audio modality. $Q^{(0)} \in \mathbb{R}^{N_q \times d}$ denotes $N_q$ learnable latent queries with the same dimensionality $d$ as the LLM embeddings. The projected modality representations are not replaced by the latent queries; both are retained in the unified sequence and jointly propagated through the transformer layers.

**Training.** The CLIP and CLAP encoders remain frozen during training. We optimize the modality projection layers, latent queries, prediction head, and LoRA parameters applied to the LLM.

<details>
<summary><b>Abstract</b></summary>

Multimodal large language models (MLLMs) provide a unified framework for integrating heterogeneous information, yet a common strategy is to aggregate high-dimensional modality representations before they are processed by the language model. Such early aggregation may discard modality-specific information before cross-modal interactions develop within the pretrained transformer. We propose a progressive in-LLM multimodal aggregation framework for affective computing that preserves modality-specific representations without additional pre-LLM aggregation while introducing a small set of learnable latent queries. Rather than serving as a pre-LLM aggregation interface, the latent queries coexist with the multimodal representations and repeatedly interact with them through self-attention as they propagate across transformer layers, enabling progressive aggregation without modifying the underlying LLM architecture. Experiments on five emotion and personality recognition benchmark datasets using diverse decoder-only LLMs show consistent improvements over the corresponding baselines, including a 7.95%p gain on CREMA-D. Our approach also outperforms pooling, single-token aggregation, Perceiver Resampler, and Q-Former alternatives under matched settings. Cross-dataset and efficiency analyses further demonstrate that the gains persist under dataset shift with modest computational overhead, while attention and layer-wise analyses provide evidence of progressive multimodal interaction within the LLM.

</details>

## Experimental Setup

**Datasets.**

| Dataset | Task | Subj. | Samples | Labels | Clip Len. |
|---|---|---|---|---|---|
| First Impression v2 | Personality | – | ∼10K | OCEAN | ∼15 s |
| KETI | Personality | 516 | 5,468 | OCEAN | ∼30 s |
| UDIVA v0.5 | Personality | 134 | 7,616 | OCEAN | ∼60 s |
| RAVDESS | Emotion | 24 | 2,452 | 8 classes | ∼3 s |
| CREMA-D | Emotion | 91 | 7,442 | 6 classes | ∼2–4 s |

**Metrics.** CREMA-D and RAVDESS are evaluated using unweighted accuracy (UA), which averages recall across emotion classes. First Impression v2 and KETI are evaluated using 1 − MAE, while UDIVA v0.5 is evaluated using mean squared error (MSE). Higher values indicate better performance for UA and 1 − MAE, whereas lower values are better for MSE.

**Model backbones.** Qwen, Llama, Gemma, and Mistral model families, with Voxtral and Ministral representing the Mistral family.

**Baseline.** The baseline uses the same multimodal encoders, projection layers, LLM backbone, and training configuration as our framework but does not include latent queries, and uses the hidden representation of the last valid token for downstream prediction.

All experiments are conducted with three different random seeds, and the mean performance across the three runs is reported. The tables report the baseline and the latent-query configuration selected based on validation performance for each backbone-dataset combination (N<sub>q</sub> ∈ {4, 8, 16, 32, 64}).

## Results

### Emotion recognition

Main emotion recognition results in UA (%). The best-performing latent-query configuration is shown for each backbone, with the number of latent queries in parentheses; **bold** marks the best result per dataset.

| Scale | Backbone | CREMA-D Base | CREMA-D Ours (N<sub>q</sub>) | RAVDESS Base | RAVDESS Ours (N<sub>q</sub>) |
|:---:|:---|---:|---:|---:|---:|
| 3B–4B | Qwen | 70.95 | 73.39 (4) | 76.04 | 78.22 (4) |
| 3B–4B | Llama | 71.44 | 73.07 (4) | 75.11 | 76.42 (32) |
| 3B–4B | Voxtral | 67.54 | 72.59 (16) | 75.43 | 77.29 (16) |
| 3B–4B | Gemma | 71.65 | 73.20 (16) | 74.55 | 77.38 (8) |
| 7B–8B | Qwen | 71.29 | 73.52 (4) | 76.47 | 79.44 (8) |
| 7B–8B | Llama | 72.03 | 73.13 (4) | 73.36 | 78.07 (32) |
| 7B–8B | Ministral | 68.16 | **74.56** (8) | 75.22 | 75.39 (8) |
| 7B–8B | Gemma | 65.43 | 73.38 (8) | 77.46 | **79.45** (4) |

### Personality recognition

Main personality recognition results. The best-performing latent-query configuration is shown for each backbone, with the number of latent queries in parentheses; **bold** marks the best result per dataset.

| Scale | Backbone | First Impression v2 Base (1 − MAE ↑) | First Impression v2 Ours (N<sub>q</sub>) | KETI Base (1 − MAE ↑) | KETI Ours (N<sub>q</sub>) | UDIVA v0.5 Base (MSE ↓) | UDIVA v0.5 Ours (N<sub>q</sub>) |
|:---:|:---|---:|---:|---:|---:|---:|---:|
| 3B–4B | Qwen | 0.9208 | 0.9217 (64) | 0.9105 | **0.9145** (8) | 1.0356 | **0.9781** (64) |
| 3B–4B | Llama | 0.9193 | 0.9216 (32) | 0.9093 | 0.9106 (8) | 1.0701 | 1.0480 (16) |
| 3B–4B | Voxtral | 0.9189 | 0.9217 (16/32) | 0.9084 | 0.9118 (8) | 1.0590 | 1.0298 (8) |
| 3B–4B | Gemma | 0.9203 | 0.9215 (32) | 0.9103 | 0.9120 (8) | 1.0482 | 1.0203 (4) |
| 7B–8B | Qwen | 0.9207 | 0.9216 (16/64) | 0.9093 | 0.9117 (8) | 1.0799 | 1.0073 (8) |
| 7B–8B | Llama | 0.9202 | 0.9215 (16) | 0.9116 | 0.9130 (8) | 1.0397 | 1.0297 (8) |
| 7B–8B | Ministral | 0.9207 | 0.9216 (64) | 0.9107 | 0.9130 (16) | 1.0583 | 1.0075 (4) |
| 7B–8B | Gemma | 0.9209 | **0.9222** (32) | 0.9102 | 0.9129 (8) | 1.0728 | 1.0693 (4) |

### More results

<details>
<summary><b>Comparison with aggregation strategies (Qwen-3B)</b></summary>

Comparison of multimodal aggregation strategies on emotion and personality recognition (Qwen-3B backbone, identical training configurations; four learnable queries for the Perceiver Resampler, Q-Former, and our method).

| | Baseline | Mean Pooling | CLS Token | Perceiver Resampler | Q-Former | Ours (N<sub>q</sub> = 4) |
|---|---|---|---|---|---|---|
| CREMA-D | 70.95 | 67.31 | 72.03 | 71.36 | 70.55 | **73.39** |
| FI v2 | 0.9208 | 0.9189 | 0.9188 | 0.9199 | 0.9195 | **0.9215** |

</details>

<details>
<summary><b>Cross-dataset evaluation (CREMA-D ↔ RAVDESS)</b></summary>

Bidirectional cross-dataset evaluation between CREMA-D and RAVDESS.

| Train | Zero-shot Test | Backbone | Baseline | N<sub>q</sub> = 4 | N<sub>q</sub> = 16 |
|---|---|---|---|---|---|
| RAVDESS | CREMA-D | Qwen-3B | 44.59 | 46.06 | 51.70 |
| | | Llama-3B | 47.23 | 49.75 | 49.67 |
| CREMA-D | RAVDESS | Qwen-3B | 55.90 | 57.12 | 56.91 |
| | | Llama-3B | 57.37 | 56.46 | 63.30 |

</details>

<details>
<summary><b>Efficiency analysis (Qwen-3B, CREMA-D)</b></summary>

Comparison of computational overhead (Qwen-3B, CREMA-D).

| Method | Length | Trainable Params. | Memory (GB) | Latency (ms) ↓ | UA (%) ↑ |
|---|---|---|---|---|---|
| Baseline | 29 | 330.08M | 8.04 | 3.46 ± 0.11 | 70.95 |
| Ours (N<sub>q</sub> = 4) | 33 | 330.08M | 8.07 | 3.70 ± 0.13 | 73.39 |
| Ours (N<sub>q</sub> = 64) | 93 | 330.21M | 8.27 | 6.46 ± 0.04 | 72.71 |

</details>

See the paper for the modality ablation study, the comparison with prior methods and the full latent-query ablations.

## Analysis

### Modality-wise attention of latent queries

Latent queries attend to all three modalities on every benchmark, while the relative distribution depends on the dataset: audio receives the largest attention ratio on KETI, RAVDESS, UDIVA v0.5 and First Impression v2, whereas video receives the largest ratio on CREMA-D. Together with the modality ablation, this suggests that attention allocation reflects how latent queries interact with the available modality representations rather than modality importance.

<table>
  <tr>
    <td align="center"><img src="assets/attn_crema_d.png" width="100%"><br><b>CREMA-D</b></td>
    <td align="center"><img src="assets/attn_ravdess.png" width="100%"><br><b>RAVDESS</b></td>
    <td align="center"><img src="assets/attn_fiv2.png" width="100%"><br><b>First Impression v2</b></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/attn_keti.png" width="100%"><br><b>KETI</b></td>
    <td align="center"><img src="assets/attn_udiva.png" width="100%"><br><b>UDIVA v0.5</b></td>
    <td></td>
  </tr>
</table>

<p align="center"><em>Modality-wise attention ratios of the latent queries (text: blue, video: orange, audio: green).</em></p>

### Layer-wise representations

t-SNE of hidden representations from 80 evaluation samples (Qwen-3B, 16 latent queries) at the input (Layer 0), intermediate (Layer 18) and final (Layer 36) layers. Modality representations show dataset-dependent structure at the input, and the latent-query representations gradually move away from their initial distribution and become more structurally organized in the later layers on both datasets.

<p align="center">
  <img src="assets/tsne_crema_d.png" width="100%" alt="Layer-wise t-SNE on CREMA-D"><br>
  <b>CREMA-D</b>
</p>
<p align="center">
  <img src="assets/tsne_fiv2.png" width="100%" alt="Layer-wise t-SNE on First Impression v2"><br>
  <b>First Impression v2</b>
</p>

<p align="center"><em>Text: blue, video: orange, audio: green, latent queries: red.</em></p>

## Getting Started

### Installation

```bash
git clone https://github.com/ISSR-CBNU/progressive-in-llm-aggregation.git
cd progressive-in-llm-aggregation

conda create -n inllm-agg python=3.10 -y
conda activate inllm-agg
pip install -r requirements.txt
pip install -e .
```

Tested with Python 3.10.13 and PyTorch 2.10.0 (CUDA 12.8). For a CUDA build of PyTorch, install it first following [pytorch.org](https://pytorch.org/get-started/locally/), e.g. `pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128`.

Some backbones (e.g., Llama, Gemma) are gated on the Hugging Face Hub; log in with `huggingface-cli login` before training.

### Data preparation

This repository does **not** redistribute any dataset. Please obtain each dataset from its official source under its own license, and convert each split into an HDF5 file as described in [docs/DATA.md](docs/DATA.md).

| Dataset | Task | Official page | License / access | Paper |
|:--|:--|:--|:--|:--|
| CREMA-D | Emotion (6 classes) | [GitHub](https://github.com/CheyneyComputerScience/CREMA-D) | Open Data Commons ODbL 1.0 (database) / DbCL 1.0 (contents); public download | [Cao et al., IEEE TAC 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4313618) |
| RAVDESS | Emotion (8 classes) | [Zenodo](https://zenodo.org/records/1188976) | CC BY-NC-SA 4.0; public download | [Livingstone & Russo, PLoS ONE 2018](https://doi.org/10.1371/journal.pone.0196391) |
| First Impression v2 | Personality (Big-Five) | [ChaLearn LAP](https://chalearnlap.cvc.uab.cat/dataset/24/description/) | Download after signing in to the ChaLearn LAP portal; see the portal for terms of use | [Ponce-López et al., ECCVW 2016](https://doi.org/10.1007/978-3-319-49409-8_32) · [Escalante et al., IEEE TAC 2022](https://dspace.library.uu.nl/handle/1874/430282) |
| UDIVA v0.5 | Personality (Big-Five) | [ChaLearn LAP](https://chalearnlap.cvc.uab.cat/dataset/41/description/) | On request, after signing the UDIVA v0.5 Dataset License; academic and non-commercial research only, no redistribution | [Palmero et al., WACVW 2021](https://openaccess.thecvf.com/content/WACV2021W/HBU/html/Palmero_Context-Aware_Personality_Inference_in_Dyadic_Scenarios_Introducing_the_UDIVA_Dataset_WACVW_2021_paper.html) |
| KETI | Personality (Big-Five) | – | Private dataset, not publicly available |  [KIPS Transactions (KCI), 2025](https://koreascience.or.kr/article/JAKO202526064829241.page) |

### Training

There is one config per dataset and backbone in Tables 3 and 4. Each config sets the number of latent queries N<sub>q</sub> that gave the reported result, and the reported numbers are stored in its `paper:` block. Setting `model.num_queries=0` trains the baseline, which has no latent queries and predicts from the hidden state of the last valid token.

```bash
# ours, with the paper's best N_q for this backbone
python scripts/train.py --config configs/crema_d/qwen_3b.yaml --seed 0

# baseline (no latent queries, last valid token)
python scripts/train.py --config configs/crema_d/qwen_3b.yaml --seed 0 model.num_queries=0

# change any config value from the command line
python scripts/train.py --config configs/keti/llama_3b.yaml --seed 1 model.num_queries=16

# Tables 3 and 4: baseline + ours for every backbone of a dataset, three seeds, then a summary
bash scripts/reproduce_paper.sh crema_d cuda:0

# N_q ablation (Appendix): N_q ∈ {4, 8, 16, 32, 64} over three seeds
bash scripts/run_sweep.sh configs/crema_d/qwen_3b.yaml cuda:0
```

Each run writes `config.json`, `train.log`, `history.json` and the best checkpoint (`best.pt`, trainable parameters only) to `outputs/<dataset>/<config>_<nq{N}|baseline>_seed<seed>/`. The checkpoint is selected by validation UA (CREMA-D, RAVDESS), validation 1 − MAE (First Impression v2, KETI) or validation MSE (UDIVA v0.5). `python scripts/summarize.py` prints the mean and standard deviation over seeds next to the paper's numbers.

<details>
<summary><b>Dataset-specific training settings</b></summary>

Dataset-specific training settings (`configs/<dataset>/_dataset.yaml`):

| | CREMA-D / RAVDESS | First Impression v2 | KETI | UDIVA v0.5 |
|---|---|---|---|---|
| Loss | cross-entropy | MSE | L1 | MSE |
| Learning rate | 1e-5 | 1e-5 | 1e-6 | 1e-5 (1e-6 for N<sub>q</sub> = 64) |
| LR schedule | warm-up + cosine | warm-up + cosine | constant | constant |
| Batch size | 8 | 8 | 4 | per config (2–8) |
| Output head | logits | sigmoid | linear | sigmoid (linear for Qwen2.5-3B) |
| Label scaling | – | – | ÷ 120 | – |
| Early stopping | – | – | patience 10 | – |

All other settings (LoRA r = 16, α = 32, dropout 0.05 on q/k/v/o; AdamW, weight decay 0.01; gradient clipping 1.0; 30 epochs; text truncated to 128 tokens) are shared through `configs/base.yaml`.

</details>

### Configs

Every entry of Tables 3 and 4 has its own config, `configs/<dataset>/<backbone>.yaml`, which fixes the backbone, the number of latent queries N<sub>q</sub> that gave the reported result, and the dataset-specific training settings. The reported scores are listed in [Results](#results) and stored in each config's `paper:` block.

**Backbones.** The same eight checkpoints are used on all five datasets.

| Scale | Family | `<backbone>` | Checkpoint |
|:--|:--|:--|:--|
| 3B–4B | Qwen | `qwen_3b` | [`Qwen/Qwen2.5-3B`](https://huggingface.co/Qwen/Qwen2.5-3B) |
|  | Llama | `llama_3b` | [`meta-llama/Llama-3.2-3B`](https://huggingface.co/meta-llama/Llama-3.2-3B) |
|  | Voxtral | `voxtral_3b` | [`mistralai/Voxtral-Mini-3B-2507`](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507) |
|  | Gemma | `gemma_4b` | [`google/gemma-3-4b-pt`](https://huggingface.co/google/gemma-3-4b-pt) |
| 7B–8B | Qwen | `qwen_7b` | [`Qwen/Qwen2-7B`](https://huggingface.co/Qwen/Qwen2-7B) |
|  | Llama | `llama_8b` | [`meta-llama/Meta-Llama-3-8B`](https://huggingface.co/meta-llama/Meta-Llama-3-8B) |
|  | Ministral | `ministral_8b` | [`mistralai/Ministral-3-8B-Base-2512`](https://huggingface.co/mistralai/Ministral-3-8B-Base-2512) |
|  | Gemma | `gemma_7b` | [`google/gemma-7b`](https://huggingface.co/google/gemma-7b) |

**Best N<sub>q</sub> per config** (each number links to its config).

| Scale | `<backbone>` | CREMA-D | RAVDESS | FI v2 | KETI | UDIVA v0.5 |
|:--|:--|:-:|:-:|:-:|:-:|:-:|
| 3B–4B | `qwen_3b` | [4](configs/crema_d/qwen_3b.yaml) | [4](configs/ravdess/qwen_3b.yaml) | [64](configs/first_impression_v2/qwen_3b.yaml) | [8](configs/keti/qwen_3b.yaml) | [64](configs/udiva_v0.5/qwen_3b.yaml) |
|  | `llama_3b` | [4](configs/crema_d/llama_3b.yaml) | [32](configs/ravdess/llama_3b.yaml) | [32](configs/first_impression_v2/llama_3b.yaml) | [8](configs/keti/llama_3b.yaml) | [16](configs/udiva_v0.5/llama_3b.yaml) |
|  | `voxtral_3b` | [16](configs/crema_d/voxtral_3b.yaml) | [16](configs/ravdess/voxtral_3b.yaml) | [16](configs/first_impression_v2/voxtral_3b.yaml) | [8](configs/keti/voxtral_3b.yaml) | [8](configs/udiva_v0.5/voxtral_3b.yaml) |
|  | `gemma_4b` | [16](configs/crema_d/gemma_4b.yaml) | [8](configs/ravdess/gemma_4b.yaml) | [32](configs/first_impression_v2/gemma_4b.yaml) | [8](configs/keti/gemma_4b.yaml) | [4](configs/udiva_v0.5/gemma_4b.yaml) |
| 7B–8B | `qwen_7b` | [4](configs/crema_d/qwen_7b.yaml) | [8](configs/ravdess/qwen_7b.yaml) | [16](configs/first_impression_v2/qwen_7b.yaml) | [8](configs/keti/qwen_7b.yaml) | [8](configs/udiva_v0.5/qwen_7b.yaml) |
|  | `llama_8b` | [4](configs/crema_d/llama_8b.yaml) | [32](configs/ravdess/llama_8b.yaml) | [16](configs/first_impression_v2/llama_8b.yaml) | [8](configs/keti/llama_8b.yaml) | [8](configs/udiva_v0.5/llama_8b.yaml) |
|  | `ministral_8b` | [8](configs/crema_d/ministral_8b.yaml) | [8](configs/ravdess/ministral_8b.yaml) | [64](configs/first_impression_v2/ministral_8b.yaml) | [16](configs/keti/ministral_8b.yaml) | [4](configs/udiva_v0.5/ministral_8b.yaml) |
|  | `gemma_7b` | [8](configs/crema_d/gemma_7b.yaml) | [4](configs/ravdess/gemma_7b.yaml) | [32](configs/first_impression_v2/gemma_7b.yaml) | [8](configs/keti/gemma_7b.yaml) | [4](configs/udiva_v0.5/gemma_7b.yaml) |

```bash
python scripts/train.py --config configs/<dataset>/<backbone>.yaml                      # ours (best N_q)
python scripts/train.py --config configs/<dataset>/<backbone>.yaml model.num_queries=0  # baseline
```

### Evaluation

```bash
python scripts/evaluate.py --config configs/crema_d/qwen_3b.yaml \
    --ckpt outputs/crema_d/qwen_3b_nq4_seed0/best.pt --split val
```

### Tests

```bash
pytest -q
```

The tests run on CPU with a tiny randomly initialised decoder-only LLM. They check the input-sequence layout, the baseline, forward pass, LoRA training step, checkpointing, the paper configs, and metrics.

<details>
<summary><b>Repository structure</b></summary>

```
progressive-in-llm-aggregation/
├── configs/
│   ├── base.yaml                 # shared hyper-parameters (LoRA, optimiser, schedule)
│   └── <dataset>/                # crema_d, ravdess, first_impression_v2, keti, udiva_v0.5
│       ├── _dataset.yaml         # task, data paths, loss, learning rate, model-selection metric
│       ├── qwen_3b.yaml  llama_3b.yaml  voxtral_3b.yaml  gemma_4b.yaml      # 3B–4B backbones
│       └── qwen_7b.yaml  llama_8b.yaml  ministral_8b.yaml  gemma_7b.yaml    # 7B–8B backbones
├── src/inllm_agg/
│   ├── models/
│   │   ├── model.py              # ProgressiveInLLMAggregator: H(0) construction, latent queries, mean pooling
│   │   ├── backbone.py           # decoder-only LLM loading, LoRA
│   │   ├── encoders.py           # frozen CLIP / CLAP encoders
│   │   ├── projector.py          # trainable modality projections
│   │   └── heads.py              # task-specific MLP heads
│   ├── data/h5_dataset.py        # HDF5 dataset and dataloader
│   ├── engine/                   # training loop, evaluation, metrics (UA, 1 − MAE, MSE)
│   ├── analysis/attention.py     # modality-wise attention analysis
│   └── utils/                    # config loading, seeding, logging
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── reproduce_paper.sh        # baseline + best N_q, three seeds (Tables 3 and 4)
│   ├── run_sweep.sh              # N_q ∈ {4, 8, 16, 32, 64} × three seeds
│   └── summarize.py              # mean ± std over seeds next to the paper's numbers
├── docs/
│   ├── DATA.md                   # data format
│   ├── index.html                # project page (GitHub Pages, built by build_page.py)
│   └── static/                   # figures used by the project page
├── LICENSE                       # MIT
└── tests/                        # CPU smoke tests with a tiny decoder-only LLM
```

</details>

## Citation

```bibtex
@inproceedings{kim2027progressive,
  title     = {Progressive In-LLM Multimodal Aggregation for Affective Computing},
  author    = {Kim, Taewan and Qiu, Xu and Kim, Bongjae},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## Acknowledgments

This work was partly supported by the Innovative Human Resource Development for Local Intellectualization program through the Institute of Information & Communications Technology Planning & Evaluation (IITP) grant funded by the Korea government (MSIT) (IITP-2026-RS-2020-II201462, 50%) and the Institute of Information & Communications Technology Planning & Evaluation (IITP) grant funded by the Korea government (MSIT) (RS-2022-II220043, Adaptive Personality for Intelligent Agents, 50%).

## License

The code in this repository is released under the [MIT License](LICENSE). The datasets and the pretrained backbone LLMs, CLIP and CLAP are not covered by this license; their use is subject to their own licenses and terms of use.
