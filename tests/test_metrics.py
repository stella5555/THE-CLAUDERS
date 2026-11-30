import math

import numpy as np
import pytest

from eval.metrics import recall_at_top_k, roc_auc


def test_perfect_ranking_captures_all_positives():
    y = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    s = [0.9, 0.8, 0.1, 0.2, 0.3, 0.05, 0.0, 0.15, 0.25, 0.35]
    assert recall_at_top_k(y, s, frac=0.2) == 1.0


def test_worst_ranking_captures_none():
    y = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    s = [0.0, 0.01, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
    assert recall_at_top_k(y, s, frac=0.2) == 0.0


def test_partial_capture():
    y = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    s = [0.9, 0.1, 0.2, 0.3, 0.8, 0.0, 0.05, 0.15, 0.25, 0.35]
    # top 2 = indices 0 and 4 -> 1 of 4 positives
    assert recall_at_top_k(y, s, frac=0.2) == 0.25


def test_top_k_rounds_up():
    y = np.zeros(11, dtype=int)
    y[0] = 1
    s = np.arange(11)[::-1].astype(float)  # positive has the highest score
    # ceil(0.2 * 11) = 3 slots
    assert recall_at_top_k(y, s, frac=0.2) == 1.0


def test_ties_are_order_independent_and_constant_score_gives_frac():
    rng = np.random.default_rng(0)
    y = (rng.random(100) < 0.2).astype(int)
    s = np.zeros(100)
    assert recall_at_top_k(y, s, frac=0.2) == pytest.approx(0.2)
    perm = rng.permutation(100)
    assert recall_at_top_k(y[perm], s[perm]) == recall_at_top_k(y, s)


def test_no_positives_returns_nan():
    assert math.isnan(recall_at_top_k([0, 0, 0], [0.1, 0.2, 0.3]))


@pytest.mark.parametrize("frac", [0, -0.1, 1.5])
def test_invalid_frac(frac):
    with pytest.raises(ValueError):
        recall_at_top_k([0, 1], [0.1, 0.9], frac=frac)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        recall_at_top_k([0, 1], [0.1])
    with pytest.raises(ValueError):
        recall_at_top_k([0, 2], [0.1, 0.2])
    with pytest.raises(ValueError):
        recall_at_top_k([0, 1], [0.1, float("nan")])


def test_roc_auc_basic_and_ties():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert math.isnan(roc_auc([1, 1], [0.1, 0.2]))
