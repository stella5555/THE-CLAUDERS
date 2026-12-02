"""Time-to-event and ordinal learners for Entregable 2 (v012, experiments S1 and S2).

The E2 label of a window installment is "not paid within ``DELAY_DAYS - 1`` days after the due date"
(unpaid at ``as_of + UNPAID_BY_DAYS`` is implied, ``Refinanciada`` is forced positive), i.e. the survival
function of the days-until-paid at day ``DELAY_DAYS``. This module expresses that in three ways:

* ``fit_hazard``: discrete-time hazard on person-period rows (one row per installment and day k = 0..6 at
  risk), ``S(7) = prod_k (1 - h_k)`` (the "Poisson trick" of the Kaggle survival notebooks, with a binary
  logistic objective because each installment can be paid at most once).
* ``fit_multiclass`` / ``fit_tweedie`` / ``fit_continuation``: ordinal buckets (on time, 1-3, 4-6, 7+),
  expected lateness and the continuation-ratio chain.

Everything is fitted inside the training folds (feature selection included). The outcome table is built
from the labelled rows only, exactly like the baseline label, so the two are consistent
(``outcomes`` asserts that ``bucket == 3`` iff the baseline label is 1).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from eval import config

from .. import settings
from ..models import select_top_k

KEY = "client_code"
K_DAYS = int(config.DELAY_DAYS)        # hazard rows k = 0 .. K_DAYS - 1
MID_DAYS = np.array([0.0, 2.0, 5.0, 9.0])      # representative lateness of each bucket (fixed beforehand)
HZ_K, HZ_DOW, HZ_LEAD = "hz_k", "hz_dow", "hz_lead"


def bucket_of(dl: np.ndarray) -> np.ndarray:
    """0 = on time or early, 1 = 1-3, 2 = 4-6, 3 = ``DELAY_DAYS`` or more."""
    return np.searchsorted((1.0, 4.0, float(K_DAYS)), np.maximum(dl, 0.0), side="right")


def outcomes(Z: pd.DataFrame, y: np.ndarray, cuotas: pd.DataFrame) -> pd.DataFrame:
    """Per labelled row of a fold table: ``dl`` (days late, clipped at 0; the age of the open installment at
    the end of the data when it is unpaid), ``event_day`` (0..K_DAYS-1 when paid inside the hazard window,
    NaN otherwise), ``bucket`` (0..3) and ``dl14`` (``dl`` capped at 14, forced to 14 for ``Refinanciada``)."""
    data_end = pd.Timestamp(config.FINAL_CUTOFF)
    c = cuotas[[KEY, "installment_no", "completed_date", "days_late", "is_refinanced", "due_date"]]
    m = Z[[KEY, "installment_no"]].merge(c, on=[KEY, "installment_no"], how="left", validate="1:1")
    done = (m["completed_date"].notna() & (m["completed_date"] <= data_end)).to_numpy()
    dl_paid = m["days_late"].to_numpy(dtype=float)
    age = (data_end - m["due_date"]).dt.days.to_numpy(dtype=float)
    dl = np.where(done, np.maximum(dl_paid, 0.0), np.maximum(age, 0.0))
    refin = m["is_refinanced"].fillna(False).to_numpy(dtype=bool)
    in_window = done & (dl_paid < K_DAYS) & ~refin
    event_day = np.where(in_window, np.maximum(dl_paid, 0.0), np.nan)
    bucket = np.where(in_window, bucket_of(dl), 3)
    assert ((bucket == 3) == (np.asarray(y) == 1)).all(), "ordinal bucket and baseline label disagree"
    dl14 = np.where(refin, 14.0, np.minimum(dl, 14.0))
    return pd.DataFrame({"dl": dl, "event_day": event_day, "bucket": bucket.astype(int), "dl14": dl14}, index=Z.index)


# --------------------------------------------------------------------------- person-period
def expand(X: pd.DataFrame, event_day: np.ndarray | None) -> tuple[pd.DataFrame, np.ndarray | None, np.ndarray]:
    """Person-period rows. With ``event_day`` (training): rows k = 0..event_day (or 0..K_DAYS-1 when the
    installment was not paid inside the window), target 1 only on the payment day. Without it (scoring):
    all K_DAYS rows. Returns (rows, target, source row position)."""
    n = len(X)
    last = np.full(n, K_DAYS - 1) if event_day is None else np.where(np.isnan(event_day), K_DAYS - 1, event_day).astype(int)
    pos = np.repeat(np.arange(n), last + 1)
    k = np.concatenate([np.arange(v + 1) for v in last])
    Xe = X.iloc[pos].reset_index(drop=True)
    Xe[HZ_K] = k.astype(float)
    due = pd.to_datetime(X["due_date"]).iloc[pos].reset_index(drop=True)
    Xe[HZ_DOW] = (due + pd.to_timedelta(k, unit="D")).dt.day_of_week.to_numpy(dtype=float)
    Xe[HZ_LEAD] = X["inst_days_to_due"].to_numpy()[pos] + k
    t = None
    if event_day is not None:
        t = ((~np.isnan(event_day[pos])) & (k == np.nan_to_num(event_day[pos], nan=-1))).astype(int)
    return Xe, t, pos


def fit_hazard(Xtr, ytr, event_tr, Xte, cols, top_k, seeds, n_estimators=None, learning_rate=None) -> np.ndarray:
    """Discrete-time hazard; returns P(not paid within the window) = prod_k (1 - h_k) for each test row."""
    sel_seeds, seeds = seeds
    keep = select_top_k(Xtr[cols], ytr, top_k, seeds=sel_seeds) if top_k else list(cols)
    Xe, te, _ = expand(Xtr, event_tr)
    Xs, _, pos = expand(Xte, None)
    feats = keep + [HZ_K, HZ_DOW, HZ_LEAD]
    params = dict(settings.LGBM_PARAMS)
    if n_estimators:
        params["n_estimators"] = n_estimators
    if learning_rate:
        params["learning_rate"] = learning_rate
    h = []
    for s in seeds:
        m = lgb.LGBMClassifier(random_state=s, **params).fit(Xe[feats], te)
        h.append(m.predict_proba(Xs[feats])[:, 1])
    h = np.mean(h, axis=0)
    surv = np.ones(len(Xte))
    np.multiply.at(surv, pos, 1.0 - h)
    return surv


# --------------------------------------------------------------------------- ordinal
def _keep(Xtr, ytr, cols, top_k, sel_seeds):
    return select_top_k(Xtr[cols], ytr, top_k, seeds=sel_seeds) if top_k else list(cols)


def fit_multiclass(Xtr, ytr, btr, Xte, cols, top_k, seeds) -> dict[str, np.ndarray]:
    """Softmax over the four buckets. Returns P(bucket 3) and the expected representative lateness."""
    sel_seeds, seeds = seeds
    keep = _keep(Xtr, ytr, cols, top_k, sel_seeds)
    P = []
    for s in seeds:
        m = lgb.LGBMClassifier(objective="multiclass", num_class=4, random_state=s, **settings.LGBM_PARAMS)
        m.fit(Xtr[keep], btr)
        p = np.zeros((len(Xte), 4))
        p[:, m.classes_] = m.predict_proba(Xte[keep])
        P.append(p)
    P = np.mean(P, axis=0)
    return {"p7": P[:, 3], "exp_days": P @ MID_DAYS}


def fit_tweedie(Xtr, ytr, dl14, Xte, cols, top_k, seeds) -> np.ndarray:
    """Expected days late with a Tweedie objective (non-negative, zero-inflated target capped at 14)."""
    sel_seeds, seeds = seeds
    keep = _keep(Xtr, ytr, cols, top_k, sel_seeds)
    P = [lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.3, random_state=s, **settings.LGBM_PARAMS)
         .fit(Xtr[keep], dl14).predict(Xte[keep]) for s in seeds]
    return np.mean(P, axis=0)


def fit_continuation(Xtr, ytr, btr, Xte, cols, top_k, seeds) -> np.ndarray:
    """Continuation ratios P(>=1) * P(>=4 | >=1) * P(>= DELAY_DAYS | >=4), three binary LightGBM chains."""
    sel_seeds, seeds = seeds
    keep = _keep(Xtr, ytr, cols, top_k, sel_seeds)
    out = np.ones(len(Xte))
    for lvl in (1, 2, 3):
        sub = btr >= lvl - 1
        tgt = (btr[sub] >= lvl).astype(int)
        if len(set(tgt)) < 2:
            continue
        p = np.mean([lgb.LGBMClassifier(random_state=s, **settings.LGBM_PARAMS).fit(Xtr[keep][sub], tgt)
                     .predict_proba(Xte[keep])[:, 1] for s in seeds], axis=0)
        out *= p
    return out
