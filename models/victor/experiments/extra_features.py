"""Experimental feature groups for v004 (none of them is part of the base feature table).

Every group is computed from the same censored view as the base features
(``features.censor_history``): payments completed after ``as_of`` count as open, GPS rows on or
after ``as_of`` are never read. Column prefixes deliberately avoid ``pay_`` / ``gps_`` so the base
model specs never pick them up by accident.

* ``d4_*``   E1  Day-4 stickiness features (the "bonus finding": delinquency gets sticky at 4+ days).
* ``haz_*``  E2  empirical P(next installment >= DELAY | bucket of the previous one), fitted on the
                 history visible at ``as_of`` only (``HazardTable.fit`` takes the censored history).
* ``gx_*``   E5  robust GPS features; ``gxi_*`` are their interactions with payment risk.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from eval import config

from ..features import KEY, WORKED_KM, censor_history

STICKY_DAYS = 4          # day from which a late payment tends to become 7+ (bonus finding)
PRIOR_STRENGTH = 10.0    # Beta-smoothing pseudo-counts for the hazard tables
MIN_SIG_7 = 3            # minimum signal days in the last 7 to trust a 7-day worked rate
MIN_SIG_28 = 10          # minimum signal days in the 28-day window
STOP_RUN_DAYS = 3        # a "sudden stop" is >= 3 trailing days with signal but < WORKED_KM km
STOP_PRIOR_ACTIVE = 0.5  # ... after a period (previous 14 days) that was worked at least this share


def _longest_run(flags: np.ndarray) -> float:
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return float(best)


def _trailing_run(flags: np.ndarray) -> float:
    n = 0
    for f in flags[::-1]:
        if not f:
            break
        n += 1
    return float(n)


# ------------------------------------------------------------------------------- E1: day 4
D4_COLUMNS = ["d4_n_4to6", "d4_share_4to6", "d4_n_ge4", "d4_share_ge4", "d4_n_ge4_last4",
              "d4_last_ge4", "d4_open_n_ge4", "d4_open_max_4to6", "d4_streak_ge4_max",
              "d4_streak_ge4_now", "d4_streak_late_max", "d4_streak_late_now"]


def day4_features(cuotas: pd.DataFrame, as_of, hist: pd.DataFrame | None = None) -> pd.DataFrame:
    as_of = pd.Timestamp(as_of).normalize()
    if hist is None:
        hist = censor_history(cuotas, as_of)
    delay = config.DELAY_DAYS
    rows = {}
    for client, g in hist.groupby(KEY, sort=False):
        g = g.sort_values("due_date")
        d = g["dpd"].to_numpy(dtype=float)
        d = d[~np.isnan(d)]
        ages = g.loc[g["open"], "age"].to_numpy(dtype=float)
        r = {c: np.nan for c in D4_COLUMNS}
        r["d4_open_n_ge4"] = float((ages >= STICKY_DAYS).sum())
        r["d4_open_max_4to6"] = float(((ages >= STICKY_DAYS) & (ages < delay)).any())
        if len(d):
            mid = (d >= STICKY_DAYS) & (d < delay)
            ge4 = d >= STICKY_DAYS
            r["d4_n_4to6"] = float(mid.sum())
            r["d4_share_4to6"] = float(mid.mean())
            r["d4_n_ge4"] = float(ge4.sum())
            r["d4_share_ge4"] = float(ge4.mean())
            r["d4_n_ge4_last4"] = float(ge4[-4:].sum())
            r["d4_last_ge4"] = float(ge4[-1])
            r["d4_streak_ge4_max"] = _longest_run(ge4)
            r["d4_streak_ge4_now"] = _trailing_run(ge4)
            late = d >= 1
            r["d4_streak_late_max"] = _longest_run(late)
            r["d4_streak_late_now"] = _trailing_run(late)
        rows[client] = r
    out = pd.DataFrame.from_dict(rows, orient="index")[D4_COLUMNS]
    out.index.name = KEY
    return out


# ------------------------------------------------------------------------ E2: hazard / transitions
def _bucket(d: np.ndarray) -> np.ndarray:
    """0: on time / <1 day, 1: 1-3 days, 2: 4..DELAY-1 days, 3: DELAY+ days; -1 for NaN."""
    d = np.asarray(d, dtype=float)
    b = np.full(d.shape, -1, dtype=int)
    ok = ~np.isnan(d)
    b[ok] = np.digitize(d[ok], [1.0, float(STICKY_DAYS), float(config.DELAY_DAYS)])
    return b


class HazardTable:
    """P(next installment reaches DELAY days | bucket of the previous one), plus a two-step version
    P(next | bucket(prev2), bucket(prev1)) shrunk towards the one-step rate.

    Fitted from the censored history at one as-of date: a transition counts only when the *next*
    installment's outcome was already known at that date (paid: its final lateness; open: positive if
    its age already reached DELAY, otherwise unknown and skipped). Window installments (due after
    as-of) are never part of the fit, so a contract's own label can not enter its feature.
    """

    def __init__(self, k1, n1, k2, n2, base):
        self.base, self.k1, self.n1, self.k2, self.n2 = base, k1, n1, k2, n2

    @classmethod
    def fit(cls, hist: pd.DataFrame) -> "HazardTable":
        delay = config.DELAY_DAYS
        k1, n1 = np.zeros(4), np.zeros(4)
        k2, n2 = np.zeros((4, 4)), np.zeros((4, 4))
        for _, g in hist.groupby(KEY, sort=False):
            g = g.sort_values("due_date")
            dpd = g["dpd"].to_numpy(dtype=float)
            paid = g["paid"].to_numpy()
            dl = g["dl"].to_numpy(dtype=float)
            age = g["age"].to_numpy(dtype=float)
            refin = g["refin_asof"].to_numpy()
            b = _bucket(dpd)
            for i in range(1, len(g)):
                if refin[i] or b[i - 1] < 0:
                    continue
                if paid[i]:
                    y = float(dl[i] >= delay)
                elif age[i] >= delay:
                    y = 1.0
                else:
                    continue                       # outcome not yet known at as-of
                k1[b[i - 1]] += y
                n1[b[i - 1]] += 1
                if i >= 2 and b[i - 2] >= 0:
                    k2[b[i - 2], b[i - 1]] += y
                    n2[b[i - 2], b[i - 1]] += 1
        base = k1.sum() / max(n1.sum(), 1.0)
        return cls(k1, n1, k2, n2, base)

    def rate1(self, b: int) -> float:
        return (self.k1[b] + PRIOR_STRENGTH * self.base) / (self.n1[b] + PRIOR_STRENGTH)

    def rate2(self, b2: int, b1: int) -> float:
        prior = self.rate1(b1)
        return (self.k2[b2, b1] + PRIOR_STRENGTH * prior) / (self.n2[b2, b1] + PRIOR_STRENGTH)


HAZ_COLUMNS = ["haz_last", "haz_last2", "haz_mean4", "haz_open", "haz_base"]


def hazard_features(cuotas: pd.DataFrame, as_of, hist: pd.DataFrame | None = None,
                    fit_hist: pd.DataFrame | None = None) -> pd.DataFrame:
    """``fit_hist`` (default: ``hist``) is the censored history the table is fitted on; pass the
    history of ALL contracts so the table does not depend on which contracts have a label."""
    as_of = pd.Timestamp(as_of).normalize()
    if hist is None:
        hist = censor_history(cuotas, as_of)
    table = HazardTable.fit(hist if fit_hist is None else fit_hist)
    rows = {}
    for client, g in hist.groupby(KEY, sort=False):
        g = g.sort_values("due_date")
        d = g["dpd"].to_numpy(dtype=float)
        d = d[~np.isnan(d)]
        r = {c: np.nan for c in HAZ_COLUMNS}
        r["haz_base"] = table.base
        if len(d):
            b = _bucket(d)
            r["haz_last"] = table.rate1(b[-1])
            r["haz_mean4"] = float(np.mean([table.rate1(x) for x in b[-4:]]))
            if len(d) >= 2:
                r["haz_last2"] = table.rate2(b[-2], b[-1])
            ages = g.loc[g["open"], "age"].to_numpy(dtype=float)
            r["haz_open"] = table.rate1(_bucket(np.array([ages.max()]))[0]) if len(ages) else r["haz_last"]
        rows[client] = r
    out = pd.DataFrame.from_dict(rows, orient="index")[HAZ_COLUMNS]
    out.index.name = KEY
    return out


# ------------------------------------------------------------------------------- E5: robust GPS
GX_COLUMNS = ["gx_nosig_w7", "gx_nosig_w28", "gx_worked_w7", "gx_worked_w28", "gx_worked_drop",
              "gx_stop_run", "gx_sudden_stop"]
GXI_COLUMNS = ["gxi_stop_x_open_late", "gxi_nosig7_x_open_age", "gxi_drop_x_late_share"]


def gps_robust_features(gps: pd.DataFrame, as_of, units: pd.Series) -> pd.DataFrame:
    """``units`` maps client_code -> unit_code. Only grid rows with date in [as_of-28, as_of-1]."""
    as_of = pd.Timestamp(as_of).normalize()
    vis = gps[(gps["date"] < as_of) & (gps["date"] >= as_of - pd.Timedelta(days=28))]
    by_unit = {u: g.sort_values("date") for u, g in vis.groupby("unit_code")}
    rows = {}
    for client, unit in units.items():
        r = {c: np.nan for c in GX_COLUMNS}
        g = by_unit.get(unit)
        if g is not None and not g.empty:
            d0 = (as_of - g["date"]).dt.days.to_numpy()          # 1 = yesterday
            sig = g["has_signal"].to_numpy(dtype=bool)
            worked = sig & (g["km"].fillna(0.0).to_numpy() >= WORKED_KM)
            w7 = d0 <= 7
            r["gx_nosig_w7"] = float(1 - sig[w7].mean()) if w7.any() else np.nan
            r["gx_nosig_w28"] = float(1 - sig.mean())
            n7, n28 = sig[w7].sum(), sig.sum()
            if n7 >= MIN_SIG_7:
                r["gx_worked_w7"] = float(worked[w7].sum() / n7)
            if n28 >= MIN_SIG_28:
                r["gx_worked_w28"] = float(worked.sum() / n28)
            if n7 >= MIN_SIG_7 and n28 >= MIN_SIG_28:
                r["gx_worked_drop"] = r["gx_worked_w28"] - r["gx_worked_w7"]
            order = np.argsort(d0)                                # yesterday first
            stopped = (sig & ~worked)[order]
            n = 0
            for f in stopped:                                     # consecutive days back from yesterday
                if not f:
                    break
                n += 1
            r["gx_stop_run"] = float(n)
            prev = order[n:n + 14]
            prev_sig = sig[prev]
            prior_ok = len(prev) >= 7 and prev_sig.sum() >= MIN_SIG_7
            prior_worked = worked[prev].sum() / prev_sig.sum() if prior_ok else np.nan
            if prior_ok:
                r["gx_sudden_stop"] = float(n >= STOP_RUN_DAYS and prior_worked >= STOP_PRIOR_ACTIVE)
        rows[client] = r
    out = pd.DataFrame.from_dict(rows, orient="index")[GX_COLUMNS]
    out.index.name = KEY
    return out


def gps_interactions(base: pd.DataFrame, gx: pd.DataFrame) -> pd.DataFrame:
    """Interactions of the robust GPS signals with the payment risk already visible in ``base``."""
    gx = gx.reindex(base.index)
    out = pd.DataFrame(index=base.index)
    out["gxi_stop_x_open_late"] = gx["gx_sudden_stop"] * (base["pay_n_open_late"] > 0).astype(float)
    out["gxi_nosig7_x_open_age"] = gx["gx_nosig_w7"] * base["pay_max_open_age"]
    out["gxi_drop_x_late_share"] = gx["gx_worked_drop"] * base["pay_share_ge1"]
    return out[GXI_COLUMNS]


# ---------------------------------------------------------------------------------- public API
def extra_features(as_of, cuotas: pd.DataFrame, gps: pd.DataFrame, base: pd.DataFrame,
                   clients: list[str] | None = None) -> pd.DataFrame:
    """All experimental groups for ``as_of``, indexed like ``base`` (the base feature table)."""
    as_of = pd.Timestamp(as_of).normalize()
    c = cuotas if clients is None else cuotas[cuotas[KEY].isin(clients)]
    fit_hist = censor_history(cuotas, as_of)
    hist = fit_hist if clients is None else fit_hist[fit_hist[KEY].isin(clients)]
    units = c.drop_duplicates(KEY).set_index(KEY)["unit_code"]
    gx = gps_robust_features(gps, as_of, units)
    parts = [day4_features(c, as_of, hist), hazard_features(c, as_of, hist, fit_hist), gx,
             gps_interactions(base, gx)]
    out = pd.concat([p.reindex(base.index) for p in parts], axis=1)
    return out
