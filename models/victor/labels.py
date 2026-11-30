"""Cuotas loading and contract-level labels for a given as-of date.

Label definition (all thresholds come from ``eval/config.py``):

* An installment is in the window when ``as_of < due_date <= as_of + HORIZON_DAYS``.
* Known positive: completed with ``days_late >= DELAY_DAYS``; or still open at the final
  cutoff with ``due_date + DELAY_DAYS <= FINAL_CUTOFF`` (it has already reached the threshold).
* Known negative: completed with ``days_late < DELAY_DAYS``; or flagged ``Refinanciada``
  (never a positive by itself).
* Unknown (right-censored): open at the final cutoff but ``due_date + DELAY_DAYS >
  FINAL_CUTOFF``.
* Optional rule switches in ``eval/config.py`` (default off): ``REFINANCED_AS_UNPAID`` (no
  forced negative for ``Refinanciada``), ``PARTIAL_AS_LATE`` (an installment with a payment plan
  still in progress is a known positive) and ``MIN_HISTORY_INSTALLMENTS`` (contracts with fewer
  installments due by the as-of date are excluded).
* Contract label = 1 if any window installment is a known positive, 0 if every window
  installment is a known negative, otherwise NaN (excluded from training/validation).
"""
from __future__ import annotations

import pandas as pd

from eval import config

from . import paths

KEY = "client_code"


def load_cuotas() -> pd.DataFrame:
    df = pd.read_parquet(paths.parquet_dir() / "cuotas.parquet")
    for col in ("due_date", "first_payment_date", "completed_date"):
        df[col] = pd.to_datetime(df[col]).dt.normalize()
    df["days_late"] = df["days_late"].astype("float64")
    df["days_to_first_payment"] = df["days_to_first_payment"].astype("float64")
    return df.sort_values([KEY, "due_date"]).reset_index(drop=True)


def window_bounds(as_of) -> tuple[pd.Timestamp, pd.Timestamp]:
    a = pd.Timestamp(as_of).normalize()
    return a, a + pd.Timedelta(days=config.HORIZON_DAYS)


def installment_labels(cuotas: pd.DataFrame, as_of) -> pd.DataFrame:
    """Per-installment label for the window after ``as_of`` (1/0, NaN = unknown)."""
    lo, hi = window_bounds(as_of)
    final = pd.Timestamp(config.FINAL_CUTOFF)
    w = cuotas[(cuotas["due_date"] > lo) & (cuotas["due_date"] <= hi)].copy()
    completed = w["completed_date"].notna() & (w["completed_date"] <= final)
    reached = w["days_late"] >= config.DELAY_DAYS
    open_past = (~completed) & (w["due_date"] + pd.Timedelta(days=config.DELAY_DAYS) <= final)
    lab = pd.Series(float("nan"), index=w.index)
    lab[completed & reached] = 1.0
    lab[completed & ~reached] = 0.0
    lab[open_past] = 1.0
    if config.PARTIAL_AS_LATE:
        lab[w["installment_plan_ongoing"]] = 1.0
    if not config.REFINANCED_AS_UNPAID:
        lab[w["is_refinanced"]] = 0.0
    w["label"] = lab
    return w


def contract_labels(cuotas: pd.DataFrame, as_of) -> pd.Series:
    """Contract-level label indexed by client_code (NaN rows removed)."""
    w = installment_labels(cuotas, as_of)
    if w.empty:
        return pd.Series(dtype="float64", name="y")
    g = w.groupby(KEY)["label"]
    any_pos = g.max() == 1.0
    all_known = g.apply(lambda s: s.notna().all())
    y = pd.Series(float("nan"), index=g.size().index, name="y")
    y[any_pos] = 1.0
    y[(~any_pos) & all_known] = 0.0
    y = y.dropna()
    if config.MIN_HISTORY_INSTALLMENTS > 0:
        n_hist = cuotas[cuotas["due_date"] <= pd.Timestamp(as_of).normalize()].groupby(KEY).size()
        enough = n_hist.reindex(y.index).fillna(0) >= config.MIN_HISTORY_INSTALLMENTS
        y = y[enough]
    return y
