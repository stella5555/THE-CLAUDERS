"""Model variants for the v004 experiments.

Every fitter has the signature ``fit(train, Xte) -> scores`` where ``train`` is the list of
``(as_of, X, y)`` training folds (all strictly earlier than the test fold) and ``Xte`` the test
features. Everything that is learned (feature selection, hyperparameters, calibrators, the
hazard encoder inside the features) only sees the training folds.
"""
from __future__ import annotations

import itertools
from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from eval import config
from eval.metrics import recall_at_top_k, roc_auc

from .. import settings
from ..models import Prep, select_top_k
from .extra_features import D4_COLUMNS, GX_COLUMNS, GXI_COLUMNS, HAZ_COLUMNS

Train = list  # list[(as_of, X, y)]
Fitter = Callable[[Train, pd.DataFrame], np.ndarray]

# haz_base is constant inside a fold (it would only act as a fold id), so it is never a model input.
GROUPS = {"d4": D4_COLUMNS, "haz": [c for c in HAZ_COLUMNS if c != "haz_base"],
          "gx": GX_COLUMNS, "gxi": GXI_COLUMNS}

# Direction of risk that business sense dictates (+1: more of it = more risk). Anything not listed
# (tenure, counts of history, partial payments, std) is left unconstrained.
MONO_SIGNS: dict[str, int] = {
    **{c: 1 for c in (
        "pay_n_open", "pay_n_open_late", "pay_n_open_ge_delay", "pay_max_open_age", "pay_sum_open_age",
        "pay_dpd_mean", "pay_dpd_max", "pay_dpd_last", "pay_dpd_mean_last3", "pay_dpd_last_minus_mean",
        "pay_dpd_diff_last2", "pay_share_ge_delay", "pay_share_ge1", "pay_n_ge_delay_last4",
        "pay_n_late_last4", "pay_settled_late_mean", "pay_settled_late_max", "pay_settled_late_last",
        "pay_weeks_since_ontime", "pay_d2fp_mean", "pay_d2fp_max", "pay_d2fp_last")},
    **{c: -1 for c in ("pay_settled_ontime_share", "pay_adv_started", "pay_adv_done")},
    **{c: 1 for c in D4_COLUMNS},
    **{c: 1 for c in GROUPS["haz"]},
}

PARAM_GRID = [dict(num_leaves=nl, n_estimators=ne, min_child_samples=mc)
              for nl, ne, mc in itertools.product((3, 4, 6), (100, 160, 260), (20, 40))]
SEARCH_SEEDS = (0, 1)


def columns(X: pd.DataFrame, groups: tuple[str, ...]) -> list[str]:
    base = [c for c in X.columns if c.startswith("pay_")]
    extra = [c for g in groups for c in GROUPS[g]]
    return base + extra


def _concat(train: Train) -> tuple[pd.DataFrame, np.ndarray]:
    X = pd.concat([t[1] for t in train])
    y = pd.concat([t[2] for t in train]).to_numpy().astype(int)
    return X, y


def _lgbm(seed: int, params: dict | None, mono: list[int] | None) -> lgb.LGBMClassifier:
    p = {**settings.LGBM_PARAMS, **(params or {})}
    if mono is not None and any(mono):
        p["monotone_constraints"] = mono
        p["monotone_constraints_method"] = "intermediate"
    return lgb.LGBMClassifier(random_state=seed, **p)


def _fit_lgbm(X, y, Xte, keep, params=None, mono=False, seeds=settings.SEEDS) -> np.ndarray:
    signs = [MONO_SIGNS.get(c, 0) for c in keep] if mono else None
    return np.mean([_lgbm(s, params, signs).fit(X[keep], y).predict_proba(Xte[keep])[:, 1]
                    for s in seeds], axis=0)


def lgbm_fitter(groups=(), mono=False, params=None, top_k=settings.TOP_K_PAY,
                seeds=settings.SEEDS) -> Fitter:
    def fit(train, Xte):
        X, y = _concat(train)
        cols = columns(X, groups)
        keep = select_top_k(X[cols], y, top_k, seeds=tuple(seeds[:3])) if top_k else cols
        return _fit_lgbm(X, y, Xte, keep, params, mono, seeds)
    return fit


def logit_fitter(groups=(), top_k=settings.TOP_K_PAY, C=settings.LOGIT_C) -> Fitter:
    def fit(train, Xte):
        X, y = _concat(train)
        cols = columns(X, groups)
        keep = select_top_k(X[cols], y, top_k) if top_k else cols
        prep = Prep.fit(X[keep])
        clf = LogisticRegression(C=C, max_iter=2000).fit(prep.transform(X[keep]), y)
        return clf.predict_proba(prep.transform(Xte[keep]))[:, 1]
    return fit


def _rank(s: np.ndarray) -> np.ndarray:
    return pd.Series(s).rank(pct=True).to_numpy()


def ensemble_fitter(fitters: list[Fitter], how: str = "rank") -> Fitter:
    def fit(train, Xte):
        preds = [f(train, Xte) for f in fitters]
        if how == "rank":
            return np.mean([_rank(p) for p in preds], axis=0)
        return np.mean(preds, axis=0)
    return fit


# ------------------------------------------------------------------ nested hyperparameter search
def inner_splits(train: Train):
    """Inner walk-forward inside the training folds: fold j is scored by a model trained on 0..j-1."""
    for j in range(1, len(train)):
        yield train[:j], train[j]


def pick_params(train: Train, groups=(), mono=False, top_k=settings.TOP_K_PAY) -> dict:
    scores = np.zeros(len(PARAM_GRID))
    n = 0
    for tr, (_, Xv, yv) in inner_splits(train):
        X, y = _concat(tr)
        cols = columns(X, groups)
        keep = select_top_k(X[cols], y, top_k)
        yv = yv.to_numpy().astype(int)
        for i, prm in enumerate(PARAM_GRID):
            s = _fit_lgbm(X, y, Xv, keep, prm, mono, SEARCH_SEEDS)
            scores[i] += recall_at_top_k(yv, s, config.TOP_FRAC) + roc_auc(yv, s)
        n += 1
    return PARAM_GRID[int(np.argmax(scores / max(n, 1)))]


def tuned_fitter(groups=(), mono=False, top_k=settings.TOP_K_PAY, log: list | None = None) -> Fitter:
    def fit(train, Xte):
        prm = pick_params(train, groups, mono, top_k)
        if log is not None:
            log.append({"as_of": str(train[-1][0]), "params": prm})
        X, y = _concat(train)
        cols = columns(X, groups)
        keep = select_top_k(X[cols], y, top_k)
        return _fit_lgbm(X, y, Xte, keep, prm, mono)
    return fit


# ----------------------------------------------------------------------------------- calibration
def oof_scores(train: Train, fitter: Fitter) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold (inner walk-forward) scores and labels over the training folds."""
    s, y = [], []
    for tr, (_, Xv, yv) in inner_splits(train):
        s.append(fitter(tr, Xv))
        y.append(yv.to_numpy().astype(int))
    return np.concatenate(s), np.concatenate(y)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def calibrated_fitter(base: Fitter, method: str) -> Fitter:
    """Fit ``base`` on the training folds; fit a Platt / isotonic map on the inner OOF scores."""
    def fit(train, Xte):
        s_oof, y_oof = oof_scores(train, base)
        raw = base(train, Xte)
        if method == "platt":
            m = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(s_oof)[:, None], y_oof)
            return m.predict_proba(_logit(raw)[:, None])[:, 1]
        if method == "isotonic":
            m = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(s_oof, y_oof)
            return m.predict(raw)
        raise ValueError(method)
    return fit


# ------------------------------------------------------------------ E5 stacking with GPS flags
GPS_FLAGS = {"gx_worked_drop": lambda x: x >= 0.3, "gx_nosig_w7": lambda x: x > 0,
             "gx_sudden_stop": lambda x: x >= 1}


def gps_flags(X: pd.DataFrame) -> np.ndarray:
    """Pre-specified binary GPS flags (a missing signal is 'no flag')."""
    return np.column_stack([fn(X[c].fillna(0.0)).to_numpy().astype(float) for c, fn in GPS_FLAGS.items()])


def stack_fitter(base: Fitter, C: float = 1.0) -> Fitter:
    """Second stage fitted on inner out-of-fold scores: logistic on [logit(payment score), GPS flags]."""
    def fit(train, Xte):
        Z, y = [], []
        for tr, (_, Xv, yv) in inner_splits(train):
            Z.append(np.column_stack([_logit(base(tr, Xv)), gps_flags(Xv)]))
            y.append(yv.to_numpy().astype(int))
        m = LogisticRegression(C=C, max_iter=1000).fit(np.vstack(Z), np.concatenate(y))
        return m.predict_proba(np.column_stack([_logit(base(train, Xte)), gps_flags(Xte)]))[:, 1]
    return fit
