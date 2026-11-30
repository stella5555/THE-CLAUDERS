"""Modelling choices for Victor's pipeline (business rules live in eval/config.py)."""
from __future__ import annotations

from datetime import date, timedelta

from eval import config

# Folds: weekly Sundays. The test folds are the shared protocol cutoffs from eval/config.py.
# Earlier Sundays are used as extra TRAINING-ONLY folds (the GPS data starts 2026-09-01, so
# 2026-09-20 is the first as-of with a usable 19+ day GPS history).
TEST_FOLDS = tuple(sorted(config.EXTRA_BACKTEST_CUTOFFS + (config.BACKTEST_CUTOFF,)))
TRAIN_ONLY_FOLDS = (date(2026, 9, 20), date(2026, 9, 27))
ALL_FOLDS = tuple(sorted(TRAIN_ONLY_FOLDS + TEST_FOLDS))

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
