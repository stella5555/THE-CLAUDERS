"""Shared validation metrics: recall@top-k% and ROC AUC (numpy/pandas only)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _validate(y_true, y_score) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype=float)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s):
        raise ValueError("y_true and y_score must be 1-D and have the same length")
    if len(y) == 0:
        raise ValueError("empty input")
    if np.isnan(s).any():
        raise ValueError("y_score contains NaN")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must contain only 0/1 (or False/True)")
    return y.astype(int), s


def recall_at_top_k(y_true, y_score, frac: float = 0.2) -> float:
    """Share of all positives that fall inside the top ``frac`` of scores.

    The top set has ``ceil(frac * n)`` contracts. Ties at the boundary are resolved by
    expected value (tied contracts share the remaining slots proportionally), so the
    result does not depend on row order and a constant score gives ~``frac``.
    Returns ``nan`` when there are no positives.
    """
    if not 0 < frac <= 1:
        raise ValueError("frac must be in (0, 1]")
    y, s = _validate(y_true, y_score)
    n = len(y)
    positives = y.sum()
    if positives == 0:
        return float("nan")
    k = max(1, math.ceil(round(frac * n, 9)))
    threshold = np.sort(s)[::-1][k - 1]
    above = s > threshold
    tied = s == threshold
    slots_for_tied = k - above.sum()
    captured = y[above].sum() + y[tied].sum() * slots_for_tied / tied.sum()
    return float(captured / positives)


def roc_auc(y_true, y_score) -> float:
    """ROC AUC via the rank-sum (Mann-Whitney) formula, ties get average ranks.

    Returns ``nan`` when only one class is present.
    """
    y, s = _validate(y_true, y_score)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(s).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
