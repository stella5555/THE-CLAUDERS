"""Model zoo: deterministic baseline, regularised LightGBM and logistic regression.

All learners are fitted inside the training folds only (feature selection included).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import settings
from .features import GPS_PREFIX, PAY_PREFIX


@dataclass(frozen=True)
class Spec:
    name: str
    kind: str                       # "rule" | "lgbm" | "logit"
    prefixes: tuple[str, ...] = ()
    contains: tuple[str, ...] = ()  # if set, only gps columns whose name contains one of these
    top_k: int = 0
    desc: str = ""
    complexity: int = 0             # for tie-breaking: lower = simpler

    def columns(self, df: pd.DataFrame) -> list[str]:
        cols = [c for c in df.columns if c.startswith(self.prefixes)]
        if self.contains:
            cols = [c for c in cols if not c.startswith(GPS_PREFIX) or any(t in c for t in self.contains)]
        return cols


GPS_CHANGE_TAGS = ("chg", "nosig", "n_sig", "days_avail", "longest", "days_since", "avail_any")

SPECS: dict[str, Spec] = {s.name: s for s in [
    Spec("rule_baseline", "rule", (PAY_PREFIX,), desc="eval/README deterministic payment rule", complexity=0),
    Spec("pay_logit", "logit", (PAY_PREFIX,), top_k=settings.TOP_K_PAY,
         desc="payments only, logistic regression", complexity=1),
    Spec("pay_lgbm", "lgbm", (PAY_PREFIX,), top_k=settings.TOP_K_PAY,
         desc="payments only, LightGBM", complexity=2),
    Spec("gps_logit", "logit", (GPS_PREFIX,), top_k=settings.TOP_K_COMBINED,
         desc="GPS only, logistic regression", complexity=3),
    Spec("gps_lgbm", "lgbm", (GPS_PREFIX,), top_k=settings.TOP_K_COMBINED,
         desc="GPS only, LightGBM (hypothesis test)", complexity=4),
    Spec("pay_gpschg_lgbm", "lgbm", (PAY_PREFIX, GPS_PREFIX), contains=GPS_CHANGE_TAGS,
         top_k=settings.TOP_K_COMBINED, desc="payments + GPS change/coverage features only",
         complexity=5),
    Spec("pay_gps_logit", "logit", (PAY_PREFIX, GPS_PREFIX), top_k=settings.TOP_K_COMBINED,
         desc="payments + GPS, logistic regression", complexity=6),
    Spec("pay_gps_lgbm", "lgbm", (PAY_PREFIX, GPS_PREFIX), top_k=settings.TOP_K_COMBINED,
         desc="payments + GPS, LightGBM", complexity=7),
]}


def rule_score(X: pd.DataFrame) -> np.ndarray:
    """Baseline from eval/README.md: largest current delay of an open installment, then number
    of installments paid late in the last 4 weeks, then the mean historical delay."""
    a = X["pay_max_open_age"].fillna(0).to_numpy()
    b = X["pay_n_late_last4"].fillna(0).to_numpy()
    c = X["pay_dpd_mean"].fillna(0).to_numpy()
    return a * 1e6 + b * 1e3 + c


def _lgbm(seed: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(random_state=seed, **settings.LGBM_PARAMS)


def select_top_k(X: pd.DataFrame, y: np.ndarray, k: int, seeds=(0, 1, 2)) -> list[str]:
    """In-fold feature selection by mean LightGBM gain (never sees test rows)."""
    gain = np.zeros(X.shape[1])
    for s in seeds:
        m = _lgbm(s).set_params(importance_type="gain").fit(X, y)
        gain += m.feature_importances_
    order = np.argsort(-gain)
    keep = [X.columns[i] for i in order[:k] if gain[i] > 0]
    return keep or list(X.columns[:k])


@dataclass
class Prep:
    """Winsorise (1-99 pct), median-impute with missing indicators, standardise. Fit on train only."""
    med: pd.Series
    lo: pd.Series
    hi: pd.Series
    mu: pd.Series
    sd: pd.Series
    miss_cols: list[str]
    cols: list[str]

    @classmethod
    def fit(cls, X: pd.DataFrame) -> "Prep":
        lo, hi = X.quantile(0.01), X.quantile(0.99)
        Xc = X.clip(lo, hi, axis=1)
        med = Xc.median()
        Xf = Xc.fillna(med)
        miss_cols = [c for c in X.columns if X[c].isna().any()]
        return cls(med, lo, hi, Xf.mean(), Xf.std().replace(0, 1.0).fillna(1.0), miss_cols,
                   list(X.columns))

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Xc = X[self.cols].clip(self.lo, self.hi, axis=1).fillna(self.med)
        z = ((Xc - self.mu) / self.sd).to_numpy()
        miss = X[self.miss_cols].isna().astype(float).to_numpy()
        return np.hstack([z, miss])


def fit_predict(spec: Spec, Xtr: pd.DataFrame, ytr: np.ndarray, Xte: pd.DataFrame,
                seeds=settings.SEEDS, return_models: bool = False):
    """Fit ``spec`` on the training rows and score the test rows. Returns scores in [0,1]
    (for the rule baseline a rank-normalised score)."""
    if spec.kind == "rule":
        s = rule_score(Xte)
        return pd.Series(s, index=Xte.index).rank(pct=True).to_numpy()
    cols = spec.columns(Xtr)
    keep = select_top_k(Xtr[cols], ytr, spec.top_k) if spec.top_k else cols
    if spec.kind == "lgbm":
        preds, models = [], []
        for s in seeds:
            m = _lgbm(s).fit(Xtr[keep], ytr)
            preds.append(m.predict_proba(Xte[keep])[:, 1])
            models.append(m)
        out = np.mean(preds, axis=0)
        return (out, models, keep) if return_models else out
    if spec.kind == "logit":
        prep = Prep.fit(Xtr[keep])
        clf = LogisticRegression(C=settings.LOGIT_C, max_iter=2000)
        clf.fit(prep.transform(Xtr[keep]), ytr)
        out = clf.predict_proba(prep.transform(Xte[keep]))[:, 1]
        return (out, [clf], keep) if return_models else out
    raise ValueError(spec.kind)
