"""Evaluation metrics and reproducibility utilities."""

from __future__ import annotations

import os
import random
from typing import Dict, Sequence

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def compute_binary_metrics(
    labels: Sequence[int] | np.ndarray,
    probs_pos: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    y_true = np.asarray(labels, dtype=np.int64)
    y_prob = np.asarray(probs_pos, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    metrics = {
        "acc": float(accuracy_score(y_true, y_pred) * 100.0),
        "precision": float(precision_score(y_true, y_pred, zero_division=0) * 100.0),
        "recall": float(recall_score(y_true, y_pred, zero_division=0) * 100.0),
        "f1": float(f1_score(y_true, y_pred, zero_division=0) * 100.0),
    }
    if len(np.unique(y_true)) == 2:
        metrics["auc"] = float(roc_auc_score(y_true, y_prob) * 100.0)
    else:
        metrics["auc"] = 0.0
    return metrics
