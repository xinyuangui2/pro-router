"""Pick the ship-or-escalate threshold for a deployment.

Verifier scores are not comparable across deployments. A different small
model, prompt style or answer length moves the score distribution, so a
threshold fit elsewhere can ship almost everything or almost nothing. Fit the
threshold on your own validation traces.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def threshold_for_ship_rate(scores: Sequence[float], ship_rate: float) -> float:
    """Threshold that ships the top `ship_rate` fraction of requests. Needs no labels."""
    if not 0.0 <= ship_rate <= 1.0:
        raise ValueError("ship_rate must be in [0, 1]")
    return float(np.quantile(np.asarray(scores, dtype=float), 1.0 - ship_rate))


def threshold_for_accuracy(scores: Sequence[float], labels: Sequence[int],
                           min_accuracy: float, min_shipped: int = 10) -> float:
    """Lowest threshold whose shipped answers are at least `min_accuracy` correct.

    Returns a threshold above every score, which ships nothing, when no
    threshold reaches the target with at least `min_shipped` shipped answers.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    precision = np.cumsum(y) / np.arange(1, len(s) + 1)
    best = None
    for k in range(len(s), 0, -1):
        tied_below = k < len(s) and s[k] == s[k - 1]
        if k >= min_shipped and not tied_below and precision[k - 1] >= min_accuracy:
            best = float(s[k - 1])
            break
    return best if best is not None else float(np.nextafter(s[0], np.inf)) if len(s) else 1.0


def threshold_for_loss(scores: Sequence[float], labels: Sequence[int],
                       max_loss: float) -> float:
    """Lowest threshold whose wrong shipped answers stay under `max_loss`.

    `max_loss` is a fraction of all requests. This is the criterion behind the
    threshold table released with the paper.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    loss = np.cumsum(1.0 - y) / max(1, len(s))
    ok = np.nonzero(loss <= max_loss)[0]
    if len(ok) == 0:
        return float(np.nextafter(s[0], np.inf)) if len(s) else 1.0
    return float(s[ok[-1]])


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Area under the ROC curve, with ties counted as half."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def report(scores: Sequence[float], labels: Sequence[int], threshold: float) -> dict:
    """Ship rate and accuracy of shipped answers at `threshold`."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    ship = s >= threshold
    return {
        "threshold": float(threshold),
        "n": int(len(s)),
        "ship_rate": float(ship.mean()) if len(s) else 0.0,
        "accuracy_shipped": float(y[ship].mean()) if ship.any() else None,
        "accuracy_small_model": float(y.mean()) if len(s) else None,
        "auroc": auroc(s, y),
    }
