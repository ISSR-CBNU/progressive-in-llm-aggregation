"""Build the project page (docs/index.html) for GitHub Pages.

Run from the repository root:  python docs/build_page.py
The page uses only static HTML/CSS; images are read from docs/static/.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_URL = "https://github.com/TODO-owner/progressive-in-llm-aggregation"

BACKBONES = ["Qwen", "Llama", "Voxtral", "Gemma", "Qwen", "Llama", "Ministral", "Gemma"]
SCALES = ["3B–4B"] * 4 + ["7B–8B"] * 4
EMO = [  # CREMA-D base, ours, nq, RAVDESS base, ours, nq
    (70.95, 73.39, 4, 76.04, 78.22, 4), (71.44, 73.07, 4, 75.11, 76.42, 32),
    (67.54, 72.59, 16, 75.43, 77.29, 16), (71.65, 73.20, 16, 74.55, 77.38, 8),
    (71.29, 73.52, 4, 76.47, 79.44, 8), (72.03, 73.13, 4, 73.36, 78.07, 32),
    (68.16, 74.56, 8, 75.22, 75.39, 8), (65.43, 73.38, 8, 77.46, 79.45, 4),
]
PER = [  # FI v2 base, ours, nq | KETI base, ours, nq | UDIVA base, ours, nq
    ("0.9208", "0.9217", "64", "0.9105", "0.9145", "8", "1.0356", "0.9781", "64"),
    ("0.9193", "0.9216", "32", "0.9093", "0.9106", "8", "1.0701", "1.0480", "16"),
    ("0.9189", "0.9217", "16/32", "0.9084", "0.9118", "8", "1.0590", "1.0298", "8"),
    ("0.9203", "0.9215", "32", "0.9103", "0.9120", "8", "1.0482", "1.0203", "4"),
    ("0.9207", "0.9216", "16/64", "0.9093", "0.9117", "8", "1.0799", "1.0073", "8"),
    ("0.9202", "0.9215", "16", "0.9116", "0.9130", "8", "1.0397", "1.0297", "8"),
    ("0.9207", "0.9216", "64", "0.9107", "0.9130", "16", "1.0583", "1.0075", "4"),
    ("0.9209", "0.9222", "32", "0.9102", "0.9129", "8", "1.0728", "1.0693", "4"),
]
BEST_EMO = {(6, 1), (7, 4)}                       # (row, column) of the best result per dataset
BEST_PER = {(7, 1), (0, 4), (0, 7)}
AGG = [("Baseline", 70.95), ("Mean pooling", 67.31), ("CLS token", 72.03),
       ("Perceiver Resampler", 71.36), ("Q-Former", 70.55), ("Ours (N_q = 4)", 73.39)]

BIBTEX = """@inproceedings{kim2027progressive,
  title     = {Progressive In-LLM Multimodal Aggregation for Affective Computing},
  author    = {Kim, Taewan and Qiu, Xu and Kim, Bongjae},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}"""


def scale_cell(i):
    return f'<td class="sc" rowspan="4">{SCALES[i]}</td>' if i % 4 == 0 else ""


def emo_rows():
    out = []
    for i, r in enumerate(EMO):
        cells = []
        for j, (b, o, n) in enumerate([(r[0], r[1], r[2]), (r[3], r[4], r[5])]):
            best = " class=\"best\"" if (i, 1 + 3 * j) in BEST_EMO else ""
            cells.append(f"<td>{b:.2f}</td><td{best}>{o:.2f} <span class=\"nq\">({n})</span></td>")
        out.append(f"<tr>{scale_cell(i)}<td class='bb'>{BACKBONES[i]}</td>{''.join(cells)}</tr>")
    return "\n".join(out)


def per_rows():
    out = []
    for i, r in enumerate(PER):
        cells = []
        for j in range(3):
            b, o, n = r[3 * j: 3 * j + 3]
            best = " class=\"best\"" if (i, 1 + 3 * j) in BEST_PER else ""
            cells.append(f"<td>{b}</td><td{best}>{o} <span class=\"nq\">({n})</span></td>")
        out.append(f"<tr>{scale_cell(i)}<td class=\"bb\">{BACKBONES[i]}</td>{''.join(cells)}</tr>")
    return "\n".join(out)


def agg_bars():
    lo, hi = 64.0, 75.0
    rows = []
    for name, v in AGG:
        w = (v - lo) / (hi - lo) * 100
        cls = " ours" if name.startswith("Ours") else ""
        label = name.replace("N_q", "N<sub>q</sub>")
        rows.append(f'<div class="bar{cls}"><span class="bn">{label}</span>'
                    f'<span class="bt"><span class="bf" style="width:{w:.1f}%"></span></span>'
                    f'<span class="bv">{v:.2f}</span></div>')
    return "\n".join(rows)


ATTN = [("crema_d", "CREMA-D"), ("ravdess", "RAVDESS"), ("fiv2", "First Impression v2"),
        ("keti", "KETI"), ("udiva", "UDIVA v0.5")]

BODY = f"""
<header class="hero band">
  <div class="in">
    <p class="venue"><span class="pill">WACV 2027</span></p>
    <h1>Progressive In-LLM Multimodal Aggregation for Affective Computing</h1>
    <p class="authors">Taewan Kim &nbsp;·&nbsp; Xu Qiu &nbsp;·&nbsp; Bongjae Kim<sup>*</sup></p>
    <p class="aff">Department of Computer Engineering, Chungbuk National University, Cheongju, South Korea<br><span class="muted"><sup>*</sup>Corresponding author</span></p>
    <nav class="links">
      <span class="btn off" title="Available once the proceedings are published">Paper · coming soon</span>
      <a class="btn primary" href="{REPO_URL}">Code</a>
      <a class="btn" href="#bibtex">BibTeX</a>
    </nav>
  </div>
</header>

<section class="band tight">
  <div class="in">
    <figure class="teaser card">
      <img src="static/architecture.png" alt="Overview of the progressive in-LLM multimodal aggregation framework" width="2600" height="1329">
    </figure>
    <p class="tldr"><b>TL;DR</b> Instead of compressing modalities before the LLM, we keep all text, video and audio tokens and let a few learnable latent queries aggregate them <em>inside</em> a decoder-only LLM, layer by layer, through its own self-attention.</p>
  </div>
</section>

<section class="band tight">
  <div class="in stats">
    <div class="stat"><b>+7.95<small>%p</small></b><span>UA gain on CREMA-D (Gemma-7B)</span></div>
    <div class="stat"><b>5</b><span>emotion &amp; personality benchmarks</span></div>
    <div class="stat"><b>8</b><span>decoder-only LLMs, 3B–8B</span></div>
    <div class="stat"><b>+0.24<small> ms</small></b><span>latency overhead with 4 queries</span></div>
  </div>
</section>

<section class="band tight" id="abstract">
  <div class="in narrow">
    <h2>Abstract</h2>
    <p>Multimodal large language models (MLLMs) provide a unified framework for integrating heterogeneous information, yet a common strategy is to aggregate high-dimensional modality representations before they are processed by the language model. Such early aggregation may discard modality-specific information before cross-modal interactions develop within the pretrained transformer. We propose a progressive in-LLM multimodal aggregation framework for affective computing that preserves modality-specific representations without additional pre-LLM aggregation while introducing a small set of learnable latent queries. Rather than serving as a pre-LLM aggregation interface, the latent queries coexist with the multimodal representations and repeatedly interact with them through self-attention as they propagate across transformer layers, enabling progressive aggregation without modifying the underlying LLM architecture. Experiments on five emotion and personality recognition benchmark datasets using diverse decoder-only LLMs show consistent improvements over the corresponding baselines, including a 7.95%p gain on CREMA-D. Our approach also outperforms pooling, single-token aggregation, Perceiver Resampler, and Q-Former alternatives under matched settings. Cross-dataset and efficiency analyses further demonstrate that the gains persist under dataset shift with modest computational overhead, while attention and layer-wise analyses provide evidence of progressive multimodal interaction within the LLM.</p>
  </div>
</section>

<section class="band alt" id="method">
  <div class="in narrow">
    <h2>Method</h2>
    <p>Given text, video, and audio inputs, modality-specific representations are projected into the embedding space of a decoder-only LLM and combined with a set of learnable latent queries to form a unified input sequence. Unlike conventional query-based interfaces such as the Perceiver Resampler and Q-Former, which aggregate modality representations before LLM processing, our framework preserves the modality tokens and performs aggregation within the LLM.</p>
    <div class="eq card">
      <math display="block"><msup><mi>H</mi><mrow><mo>(</mo><mn>0</mn><mo>)</mo></mrow></msup><mo>=</mo><mo>[</mo><msub><mi>X</mi><mi>t</mi></msub><mo>,</mo><msub><mi>V</mi><mi>s</mi></msub><mo>,</mo><msub><mover><mi>X</mi><mo>~</mo></mover><mi>v</mi></msub><mo>,</mo><msub><mi>V</mi><mi>e</mi></msub><mo>,</mo><msub><mi>A</mi><mi>s</mi></msub><mo>,</mo><msub><mover><mi>X</mi><mo>~</mo></mover><mi>a</mi></msub><mo>,</mo><msub><mi>A</mi><mi>e</mi></msub><mo>,</mo><msup><mi>Q</mi><mrow><mo>(</mo><mn>0</mn><mo>)</mo></mrow></msup><mo>]</mo></math>
    </div>
    <p>The latent queries <i>Q</i><sup>(0)</sup> ∈ ℝ<sup><i>N<sub>q</sub></i>×<i>d</i></sup> are propagated together with the multimodal tokens across transformer layers, progressively accumulating task-relevant information through causal self-attention. After the final layer, the latent-query representations are mean pooled and passed to a task-specific MLP head.</p>
    <ol class="steps">
      <li><b>Encode.</b> 16 frames through a frozen CLIP visual encoder, the waveform through a frozen CLAP encoder, text through the LLM tokenizer.</li>
      <li><b>Project.</b> Trainable projections map video and audio into the LLM embedding space, wrapped by modality start and end tokens.</li>
      <li><b>Aggregate.</b> Latent queries attend to all retained tokens in every layer of the LoRA-tuned LLM.</li>
      <li><b>Predict.</b> Mean-pooled query states feed an MLP head for emotion or personality recognition.</li>
    </ol>
  </div>
</section>

<section class="band" id="results">
  <div class="in">
    <h2>Results</h2>
    <p class="lead">Baseline versus ours with the best number of latent queries <i>N<sub>q</sub></i> (in parentheses), mean over three seeds. Highlighted cells are the best result per dataset.</p>

    <h3>Emotion recognition <span class="muted">UA (%) ↑</span></h3>
    <div class="tw"><table>
      <thead><tr><th rowspan="2">Scale</th><th rowspan="2" class="bb">Backbone</th><th colspan="2">CREMA-D</th><th colspan="2">RAVDESS</th></tr>
      <tr><th>Base</th><th>Ours</th><th>Base</th><th>Ours</th></tr></thead>
      <tbody>
{emo_rows()}
      </tbody></table></div>

    <h3>Personality recognition</h3>
    <div class="tw"><table>
      <thead><tr><th rowspan="2">Scale</th><th rowspan="2" class="bb">Backbone</th><th colspan="2">First Impression v2 <span class="muted">1 − MAE ↑</span></th><th colspan="2">KETI <span class="muted">1 − MAE ↑</span></th><th colspan="2">UDIVA v0.5 <span class="muted">MSE ↓</span></th></tr>
      <tr><th>Base</th><th>Ours</th><th>Base</th><th>Ours</th><th>Base</th><th>Ours</th></tr></thead>
      <tbody>
{per_rows()}
      </tbody></table></div>

    <div class="two">
      <div class="card pad">
        <h3>Against other aggregators</h3>
        <p class="muted small">CREMA-D UA (%), Qwen-3B, identical training; four queries for the query-based methods.</p>
        <div class="bars">
{agg_bars()}
        </div>
      </div>
      <div class="card pad">
        <h3>Efficiency</h3>
        <p class="muted small">Qwen-3B on CREMA-D.</p>
        <div class="tw"><table class="plain">
          <thead><tr><th>Method</th><th>Length</th><th>Memory</th><th>Latency</th><th>UA</th></tr></thead>
          <tbody>
            <tr><td>Baseline</td><td>29</td><td>8.04 GB</td><td>3.46 ms</td><td>70.95</td></tr>
            <tr><td>Ours, <i>N<sub>q</sub></i> = 4</td><td>33</td><td>8.07 GB</td><td>3.70 ms</td><td class="best">73.39</td></tr>
            <tr><td>Ours, <i>N<sub>q</sub></i> = 64</td><td>93</td><td>8.27 GB</td><td>6.46 ms</td><td>72.71</td></tr>
          </tbody></table></div>
        <p class="muted small">Trainable parameters stay at about 330M in all three settings.</p>
      </div>
    </div>
  </div>
</section>

<section class="band alt" id="analysis">
  <div class="in">
    <h2>Analysis</h2>
    <h3>Modality-wise attention of latent queries</h3>
    <p class="lead">Latent queries attend to all three modalities on every benchmark. Audio receives the largest attention ratio on KETI, RAVDESS, UDIVA v0.5 and First Impression v2, whereas video receives the largest ratio on CREMA-D. <span class="key"><i class="k t"></i>text <i class="k v"></i>video <i class="k a"></i>audio</span></p>
    <div class="attn">
{''.join(f'<figure class="card"><img src="static/attn_{k}.png" alt="Attention ratios on {n}" width="1536" height="882"><figcaption>{n}</figcaption></figure>' for k, n in ATTN)}
    </div>
    <h3>Layer-wise representations</h3>
    <p class="lead">t-SNE of hidden states at Layers 0, 18 and 36 (Qwen-3B, 16 latent queries, 80 evaluation samples). The latent queries move away from their initial distribution and become more structurally organized in the later layers. <span class="key"><i class="k t"></i>text <i class="k v"></i>video <i class="k a"></i>audio <i class="k q"></i>latent queries</span></p>
    <figure class="card wide"><img src="static/tsne_crema_d.png" alt="Layer-wise t-SNE on CREMA-D" width="3257" height="829"><figcaption>CREMA-D</figcaption></figure>
    <figure class="card wide"><img src="static/tsne_fiv2.png" alt="Layer-wise t-SNE on First Impression v2" width="3257" height="829"><figcaption>First Impression v2</figcaption></figure>
  </div>
</section>

<section class="band dark" id="bibtex">
  <div class="in narrow">
    <h2>Citation</h2>
    <div class="code"><button type="button" id="copy">Copy</button><pre id="bib">{BIBTEX}</pre></div>
    <h3>Acknowledgments</h3>
    <p class="small">This work was partly supported by the Innovative Human Resource Development for Local Intellectualization program through the Institute of Information &amp; Communications Technology Planning &amp; Evaluation (IITP) grant funded by the Korea government (MSIT) (IITP-2026-RS-2020-II201462, 50%) and the Institute of Information &amp; Communications Technology Planning &amp; Evaluation (IITP) grant funded by the Korea government (MSIT) (RS-2022-II220043, Adaptive Personality for Intelligent Agents, 50%).</p>
    <p class="small foot">Code released under the MIT License · <a href="{REPO_URL}">GitHub repository</a></p>
  </div>
</section>
"""

CSS = """
:root{color-scheme:light;--canvas:#faf9f5;--card:#efe9de;--ink:#141413;--body:#3d3d3a;--muted:#6c6a64;--coral:#cc785c;--coral-d:#a9583e;--dark:#181715;--dark2:#252320;--line:#e3ddd2}
*{box-sizing:border-box;min-width:0}
html{scroll-behavior:smooth;scroll-padding-top:24px}
body{margin:0;background:var(--canvas);color:var(--body);font:16px/1.65 Inter,system-ui,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif;overflow-x:clip}
h1,h2,h3{font-family:"EB Garamond",Georgia,"Times New Roman",serif;font-weight:400;color:var(--ink);letter-spacing:-.01em}
h1{font-size:clamp(34px,5.4vw,58px);line-height:1.06;margin:.25em 0 .45em}
h2{font-size:clamp(28px,3.6vw,40px);line-height:1.1;margin:0 0 .6em}
h3{font-size:clamp(21px,2.4vw,26px);line-height:1.2;margin:1.6em 0 .5em}
a{color:var(--coral-d)}
img{max-width:100%;height:auto;display:block}
.band{padding-block:clamp(36px,6vw,88px);padding-left:max(5vw,16px,env(safe-area-inset-left,0px));padding-right:max(5vw,16px,env(safe-area-inset-right,0px))}
.tight{padding-top:0}
.in{max-width:1200px;margin:0 auto}.narrow{max-width:820px}
.alt{background:var(--card)}
.dark{background:var(--dark);color:#d9d4c9}.dark h2,.dark h3{color:#faf9f5}.dark a{color:#e9a98f}
.hero{text-align:center;padding-top:calc(env(safe-area-inset-top,0px) + clamp(48px,8vw,104px))}
.hero .in{max-width:980px}
.pill{display:inline-block;border-radius:999px;background:var(--ink);color:var(--canvas);font-size:13px;font-weight:500;padding:5px 14px;letter-spacing:.02em}
.authors{font-size:clamp(17px,2vw,20px);color:var(--ink);margin:0 0 .4em}
.aff{font-size:15px;margin:0 0 1.6em}.muted{color:var(--muted)}
.links{display:flex;gap:10px;justify-content:center;flex-wrap:wrap}
.btn{display:inline-flex;align-items:center;min-height:44px;padding:0 20px;border-radius:8px;border:1px solid var(--line);background:var(--canvas);color:var(--ink);text-decoration:none;font-weight:500;font-size:15px}
.btn.primary{background:var(--coral);border-color:var(--coral);color:#fff}.btn.primary:active{background:var(--coral-d)}
.btn.off{color:var(--muted);cursor:default}
.btn:focus-visible,#copy:focus-visible{outline:2px solid var(--coral-d);outline-offset:2px}
.card{background:var(--card);border-radius:12px}.alt .card{background:var(--canvas)}
.pad{padding:clamp(18px,3vw,32px)}
.teaser{margin:0;padding:clamp(10px,2vw,24px);border-radius:16px;background:#fff}
.tldr{max-width:860px;margin:28px auto 0;font-size:clamp(17px,2vw,20px);line-height:1.55;color:var(--ink);text-align:center}
.tldr b{color:var(--coral-d);font-weight:600;margin-right:.3em}
.stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.stat{background:var(--card);border-radius:12px;padding:22px 20px}
.stat b{display:block;font-family:"EB Garamond",Georgia,serif;font-weight:400;font-size:clamp(34px,4.4vw,52px);line-height:1;color:var(--ink)}
.stat b small{font-size:.45em;margin-left:2px}.stat:first-child b{color:var(--coral-d)}
.stat span{display:block;margin-top:8px;font-size:14px;color:var(--muted)}
@media(max-width:820px){.stats{grid-template-columns:repeat(2,minmax(0,1fr))}}
.eq{padding:18px;margin:22px 0;overflow-x:auto;text-align:center;font-size:1.15em}
.steps{padding-left:1.2em}.steps li{margin:.45em 0}.steps b{color:var(--ink)}
.lead{max-width:820px}
.tw{overflow-x:auto;margin:0 0 8px;-webkit-overflow-scrolling:touch}
table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}
th,td{padding:9px 12px;text-align:center;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-weight:500;color:var(--ink);font-size:14px}
thead tr:first-child th{border-bottom-color:var(--ink)}
.bb,th.bb{text-align:left}
td.sc{color:var(--muted);text-align:left;vertical-align:top;font-size:14px}
tbody tr:nth-child(5) td{border-top:1px solid var(--ink)}
.nq{color:var(--muted);font-size:13px}
td.best{color:var(--coral-d);font-weight:600}td.best .nq{font-weight:400}
table.plain td:first-child,table.plain th:first-child{text-align:left}
.two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-top:28px}
.two h3{margin-top:0}.small{font-size:14px}
@media(max-width:820px){.two{grid-template-columns:minmax(0,1fr)}}
.bars{display:grid;gap:10px;margin-top:14px}
.bar{display:grid;grid-template-columns:minmax(0,9.5em) minmax(0,1fr) 3.4em;align-items:center;gap:10px;font-size:14px}
.bt{height:12px;background:var(--line);border-radius:999px;overflow:hidden}.alt .bt{background:var(--card)}
.bf{display:block;height:100%;background:#a8a39a;border-radius:999px}
.bar.ours .bf{background:var(--coral)}.bar.ours{color:var(--ink);font-weight:600}
.bv{text-align:right;font-variant-numeric:tabular-nums}
.attn{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
@media(max-width:900px){.attn{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:520px){.attn{grid-template-columns:minmax(0,1fr)}}
figure{margin:0}figure.card{padding:12px;background:#fff}
figcaption{text-align:center;font-size:14px;color:var(--ink);margin-top:6px;font-weight:500}
figure.wide{margin:0 0 16px}
.key{display:inline-flex;flex-wrap:wrap;gap:4px 12px;align-items:center;font-size:14px;color:var(--muted);margin-left:4px}
.k{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
.k.t{background:#1f77b4}.k.v{background:#ff7f0e}.k.a{background:#2ca02c}.k.q{background:#d62728}
.code{position:relative;background:var(--dark2);border-radius:12px}
.code pre{margin:0;padding:52px 22px 22px;overflow-x:auto;font:13.5px/1.6 "JetBrains Mono",ui-monospace,Menlo,Consolas,monospace;color:#f0ebe1}
#copy{position:absolute;top:10px;right:10px;min-height:36px;padding:0 14px;border-radius:8px;border:1px solid #3b3833;background:var(--dark);color:#d9d4c9;font:500 13px Inter,system-ui,sans-serif;cursor:pointer}
.foot{margin-top:2.4em;color:#9c968b}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
"""

SCRIPT = """{const b=document.getElementById('copy');b.addEventListener('click',async()=>{try{await navigator.clipboard.writeText(document.getElementById('bib').textContent);b.textContent='Copied'}catch(e){b.textContent='Select and copy'}setTimeout(()=>{b.textContent='Copy'},1800)})}"""

FONTS = '<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link href="https://fonts.googleapis.com/css2?family=EB+Garamond:wght@400;500&family=Inter:wght@400;500;600&family=JetBrains+Mono&display=swap" rel="stylesheet">'
TITLE = "Progressive In-LLM Multimodal Aggregation"
DESC = "Progressive In-LLM Multimodal Aggregation for Affective Computing (WACV 2027): learnable latent queries aggregate text, video and audio inside a decoder-only LLM."


def full_page():
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>{TITLE}</title>
<meta name="description" content="{DESC}">
<meta property="og:title" content="{TITLE} (WACV 2027)">
<meta property="og:description" content="{DESC}">
<meta property="og:image" content="static/architecture.png">
{FONTS}
<style>{CSS}</style>
</head>
<body>
{BODY}
<script>{SCRIPT}</script>
</body>
</html>
"""


def artifact_page():
    """Content-only variant for previewing the page as a claude.ai artifact."""
    search = ("An academic project page for a WACV 2027 paper on aggregating text, video and audio inside a "
              "large language model with learnable latent queries. It shows the title and authors, an architecture "
              "figure, headline numbers, method, results tables, bar comparison, attention and t-SNE figures and "
              "a BibTeX block to copy, on a warm cream background with serif headings.")
    return (f"<title>Project page preview</title>\n<meta name=\"claude:search\" content=\"{search}\">\n"
            f"<meta name=\"claude:viewport-fit-sides\" content=\"cover\">\n{FONTS}\n<style>{CSS}</style>\n{BODY}\n<script>{SCRIPT}</script>\n")


if __name__ == "__main__":
    with open(os.path.join(HERE, "index.html"), "w") as f:
        f.write(full_page())
    if len(os.sys.argv) > 1:
        with open(os.sys.argv[1], "w") as f:
            f.write(artifact_page())
    print("wrote docs/index.html")
