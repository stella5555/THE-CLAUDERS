"""Modelling choices for Victor's pipeline (business rules live in eval/config.py)."""
from __future__ import annotations

from datetime import date, timedelta

from eval import config

# Folds: weekly Sundays. The test folds are the shared protocol cutoffs from eval/config.py.
# Earlier Sundays are used as extra TRAINING-ONLY folds (the GPS data starts 2026-09-01, so
# 2026-09-20 is the first as-of with a usable 19+ day GPS history).
TEST_FOLDS: tuple[date, ...] = ()
TRAIN_ONLY_FOLDS: tuple[date, ...] = ()
ALL_FOLDS: tuple[date, ...] = ()


def rebuild_folds() -> None:
    """Recompute the fold dates after a cutoff edit in ``eval/config.py`` (used by the stress
    harness). The two training-only folds are the Sundays one and two weeks before the first test
    fold, which reproduces the reference dates for the reference cutoffs."""
    global TEST_FOLDS, TRAIN_ONLY_FOLDS, ALL_FOLDS
    TEST_FOLDS = tuple(sorted(config.EXTRA_BACKTEST_CUTOFFS + (config.BACKTEST_CUTOFF,)))
    first = TEST_FOLDS[0]
    TRAIN_ONLY_FOLDS = (first - timedelta(days=14), first - timedelta(days=7))
    ALL_FOLDS = tuple(sorted(TRAIN_ONLY_FOLDS + TEST_FOLDS))


rebuild_folds()

DROPPED_FOLDS: tuple[date, ...] = ()


def drop_folds(dropped) -> None:
    """Remove test folds whose labels are not observable under the current rules (they are also
    left out of the final training set: their few observable contracts would be survivors only)."""
    global TEST_FOLDS, ALL_FOLDS, DROPPED_FOLDS
    drop = set(dropped)
    TEST_FOLDS = tuple(a for a in TEST_FOLDS if a not in drop)
    ALL_FOLDS = tuple(a for a in ALL_FOLDS if a not in drop)
    DROPPED_FOLDS = tuple(sorted(drop))

SEEDS = (0, 1, 2, 3, 4)
N_BOOT = 1000
TOP_K_PAY = 14        # features kept by in-fold selection, payment-only models
TOP_K_COMBINED = 22   # payment + GPS and GPS-only models

LGBM_PARAMS = dict(
    n_estimators=160, learning_rate=0.03, num_leaves=4, max_depth=3,
    min_child_samples=40, subsample=0.7, subsample_freq=1, colsample_bytree=0.6,
    reg_lambda=20.0, reg_alpha=0.0, min_split_gain=0.0, verbose=-1, n_jobs=4,
)
LOGIT_C = 0.1


def purge_horizon_days() -> int:
    """A training fold's labels are fully known only HORIZON + DELAY days after its as-of."""
    return config.HORIZON_DAYS + config.DELAY_DAYS


def label_known_by(as_of: date, test_as_of: date) -> bool:
    return as_of + timedelta(days=purge_horizon_days()) <= test_as_of
