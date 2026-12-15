"""Evaluation metrics used in the paper.

Emotion recognition : unweighted accuracy (UA) = recall averaged over classes (higher is better);
                      weighted accuracy (WA) and macro-F1 are reported for reference.
Personality         : 1 - MAE (higher is better) and MSE (lower is better), averaged over the five OCEAN traits.
"""
from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score


def classification_metrics(labels, preds) -> Dict[str, float]:
    labels, preds = np.asarray(labels), np.asarray(preds)
    return {
        "UA": float(recall_score(labels, preds, average="macro", zero_division=0)),
        "WA": float(accuracy_score(labels, preds)),
        "F1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def regression_metrics(targets, preds) -> Dict[str, float]:
    targets, preds = np.asarray(targets, dtype=np.float64), np.asarray(preds, dtype=np.float64)
    mae = np.abs(preds - targets).mean(axis=0)          # per trait
    mse = ((preds - targets) ** 2).mean(axis=0)
    return {"1-MAE": float(1.0 - mae.mean()), "MSE": float(mse.mean())}


PRIMARY_METRIC = {"classification": ("UA", "max"), "regression": ("1-MAE", "max")}
