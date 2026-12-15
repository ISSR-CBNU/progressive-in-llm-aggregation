# Data preparation

This repository does not redistribute any dataset. Obtain each dataset from its official source under its own license.

## HDF5 layout

Training and evaluation read one HDF5 file per split (e.g. `data/crema_d/crema_train_data.h5`). Each file contains:

| Key | Shape | Description |
|---|---|---|
| `video` | `(N, 16, 3, 224, 224)` float | 16 uniformly sampled frames per clip, preprocessed with the CLIP ViT-L/14 image transform |
| `audio` | `(N, S)` float | raw waveform at the sampling rate expected by LAION-CLAP (48 kHz), fixed length `S` |
| `label` | `(N,)` int or `(N, 5)` float | emotion class index, or the five OCEAN trait scores |
| `transcription` | `(N,)` string | transcript of the utterance |

Frames and waveforms are encoded on the fly by the frozen CLIP and CLAP encoders
(`src/inllm_agg/models/encoders.py`), so features do not need to be precomputed.

## Labels

- **CREMA-D** (emotion, `label` int): `0 Neutral, 1 Happy, 2 Sad, 3 Angry, 4 Fear, 5 Disgust`
- **RAVDESS** (emotion, `label` int): emotion class index (`task.num_outputs` in `configs/ravdess/_dataset.yaml`)
- **First Impression v2** (personality, `label` float `(5,)`): OCEAN trait scores in `[0, 1]`
  in the order Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism

- **KETI** (personality, `label` float `(5,)`): raw OCEAN trait scores; divided by 120 when loaded
  (`data.label_scale: 120`) so that targets lie in `[0, 1]`
- **UDIVA v0.5** (personality, `label` float `(5,)`): OCEAN trait scores, used as stored

The First Impression v2, KETI and UDIVA v0.5 files were written in SWMR mode, so their configs set
`data.swmr: true` (the file is then opened with `h5py.File(path, "r", swmr=True)`).

## Expected directory layout

```
data/
├── crema_d/
│   ├── crema_train_data.h5
│   └── crema_val_data.h5
├── ravdess/
│   ├── ravdess_train_data.h5
│   └── ravdess_val_data.h5
├── first_impression_v2/
│   ├── fi_train_data.h5
│   └── fi_val_data.h5
├── keti/
│   ├── keti_scene3_train.h5
│   └── keti_scene3_val.h5
└── udiva_v0.5/
    ├── udiva_train_data_final.h5
    └── udiva_val_data_final.h5
```

Paths can be changed in `configs/<dataset>/_dataset.yaml` or on the command line, e.g.
`python scripts/train.py --config configs/crema_d/qwen_3b.yaml data.train=/path/to/train.h5`.
