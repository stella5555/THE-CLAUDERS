"""Installment-level features for Entregable 2 that differ between the two installments of a contract.

Added in v011 (experiments X1 and X4, see ``VERSIONS.md``). Visibility rules, enforced here and by
``tests/test_victor_inst_features.py``:

* ``i2_*``  payments only, censored at ``as_of`` through ``features.censor_history`` (an installment is
  paid only if ``completed_date <= as_of``; nothing dated after ``as_of`` is read). The contract's two
  installments of the window share the history but differ in ``pos`` / ``days_to_due``, so the
  lag-conditional lateness, the projected age at the due date and the sibling's advance payment
  separate them. ``i2_cal_*`` (calendar payday proxies) use only the due date.
* ``pd_*``  GPS of the days just before the due date: only days ``<= as_of + GPS_EXTRA_DAYS`` and strictly
  ``< due_date``. For the second installment the window is the last observable days (the days between
  the end of the visible data and the due date are NOT observed; ``pd_unobs_days`` says how many).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from eval import config

from . import features

KEY = "client_code"
I2_PREFIX = "i2_"
PD_PREFIX = "pd_"
CAL_PREFIX = "i2_cal_"
PRIOR_RATE = 0.15   # smoothing prior of the lag-conditional rates (about the fold base rate)
PRIOR_N = 2.0
LAST_DAYS = 3       # "days just before due" window of the pre-due GPS features


def _cond_rate(dpd: np.ndarray, lag: int, cond_late: bool) -> float:
    """Smoothed share of installments >= DELAY_DAYS late among those ``lag`` steps after an
    installment that was (not) late (>= 1 day). Pairs with an unknown (refinanced) side are skipped."""
    if len(dpd) <= lag:
        return PRIOR_RATE
    a, b = dpd[:-lag], dpd[lag:]
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    sel = (a >= 1) if cond_late else (a < 1)
    n = float(sel.sum())
    k = float((b[sel] >= config.DELAY_DAYS).sum())
    return (k + PRIOR_RATE * PRIOR_N) / (n + PRIOR_N)


def _streak(dpd: np.ndarray) -> float:
    n = 0
    for v in dpd[::-1]:
        if np.isnan(v) or v < 1:
            break
        n += 1
    return float(n)


def _last_payday_gap(d: pd.Timestamp) -> float:
    """Days since the most recent payday-like date (the 15th or the last day of the month)."""
    cands = [pd.Timestamp(d.year, d.month, 15), d.replace(day=1) - pd.Timedelta(days=1)]
    cands = [c for c in cands if c <= d]
    return float((d - max(cands)).days)


def build_i2_features(as_of, cuotas: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """One row per window installment in ``rows`` (columns: client_code, installment_no, due_date,
    first_payment_date, completed_date). Index = (client_code, installment_no)."""
    a = pd.Timestamp(as_of).normalize()
    clients = rows[KEY].unique()
    c = cuotas[cuotas[KEY].isin(clients)]
    hist = features.censor_history(c, a)
    r = rows.reset_index(drop=True)
    r["pos"] = r.groupby(KEY)["due_date"].rank(method="first").astype(float)
    adv_done = (r["completed_date"].notna() & (r["completed_date"] <= a)).astype(float)
    adv_start = (r["first_payment_date"].notna() & (r["first_payment_date"] <= a)).astype(float)
    sib = {}
    for client, g in r.assign(adv_done=adv_done, adv_start=adv_start).groupby(KEY):
        for i, row in g.iterrows():
            other = g.drop(i)
            sib[i] = (float(other["adv_done"].iloc[0]), float(other["adv_start"].iloc[0])) if len(other) else (np.nan, np.nan)
    by_client = {k: g.sort_values("due_date") for k, g in hist.groupby(KEY, sort=False)}
    out = []
    for i, row in r.iterrows():
        g = by_client.get(row[KEY])
        pos, dtd = float(row["pos"]), float((row["due_date"] - a).days)
        f: dict[str, float] = {f"{I2_PREFIX}sib_adv_done": sib[i][0], f"{I2_PREFIX}sib_adv_started": sib[i][1],
                               f"{I2_PREFIX}days_to_due": dtd}
        if g is not None and len(g):
            dpd = g["dpd"].to_numpy(dtype=float)
            last_late = bool(len(dpd) and not np.isnan(dpd[-1]) and dpd[-1] >= 1)
            lag = int(pos)
            f[f"{I2_PREFIX}lag_rate"] = _cond_rate(dpd, lag, last_late)
            f[f"{I2_PREFIX}lag1_rate"] = _cond_rate(dpd, 1, last_late)
            f[f"{I2_PREFIX}lag2_rate"] = _cond_rate(dpd, 2, last_late)
            f[f"{I2_PREFIX}lag2_minus_lag1"] = f[f"{I2_PREFIX}lag2_rate"] - f[f"{I2_PREFIX}lag1_rate"]
            f[f"{I2_PREFIX}last_late"] = float(last_late)
            st = _streak(dpd)
            f[f"{I2_PREFIX}streak"] = st
            f[f"{I2_PREFIX}streak_at_due"] = st + pos if st > 0 else 0.0
            op = g[g["open"]]
            ages = op["age"].to_numpy(dtype=float)
            proj = (ages.max() + dtd) if len(ages) else 0.0
            f[f"{I2_PREFIX}proj_open_age"] = proj
            f[f"{I2_PREFIX}proj_ge_delay"] = float(proj >= config.DELAY_DAYS)
            f[f"{I2_PREFIX}proj_over"] = proj - config.DELAY_DAYS
            # parity of the installment number: biweekly payers pay every other installment
            par = (g["installment_no"].to_numpy() % 2) == (int(row["installment_no"]) % 2)
            v = ~np.isnan(dpd)
            for tag, m in (("same", par & v), ("opp", ~par & v)):
                d = dpd[m]
                f[f"{I2_PREFIX}par_{tag}_dpd"] = float(d.mean()) if len(d) else np.nan
                f[f"{I2_PREFIX}par_{tag}_ge1"] = float((d >= 1).mean()) if len(d) else np.nan
            if not (np.isnan(f[f"{I2_PREFIX}par_same_dpd"]) or np.isnan(f[f"{I2_PREFIX}par_opp_dpd"])):
                f[f"{I2_PREFIX}par_diff_dpd"] = f[f"{I2_PREFIX}par_same_dpd"] - f[f"{I2_PREFIX}par_opp_dpd"]
            # habitual payment weekday vs the due weekday (payday proxy from the driver's own history)
            sett = g[g["paid"] & g["completed_date"].notna()]
            if len(sett) >= 3:
                dow = sett["completed_date"].dt.day_of_week.to_numpy()
                mode = np.bincount(dow, minlength=7)
                m_dow = int(mode.argmax())
                f[f"{I2_PREFIX}paydow_gap"] = float((m_dow - row["due_date"].day_of_week) % 7)
                f[f"{I2_PREFIX}paydow_conc"] = float(mode.max() / len(dow))
        f[f"{CAL_PREFIX}days_since_payday"] = _last_payday_gap(row["due_date"])
        out.append(f)
    df = pd.DataFrame(out)
    df.index = pd.MultiIndex.from_arrays([r[KEY], r["installment_no"]], names=[KEY, "installment_no"])
    return df


def build_pd_features(as_of, rows: pd.DataFrame, gps: pd.DataFrame, units: pd.Series,
                      base: pd.DataFrame) -> pd.DataFrame:
    """Pre-due GPS activity per installment. ``base`` holds the contract features (``gps_w28_km`` is the
    driver's own pre-``as_of`` level). Days used: ``[end - LAST_DAYS + 1, end]`` with
    ``end = min(due - 1, as_of + GPS_EXTRA_DAYS)`` and never ``>= due``."""
    a = pd.Timestamp(as_of).normalize()
    cap = a + pd.Timedelta(days=config.GPS_EXTRA_DAYS)
    vis = gps[(gps["date"] >= a - pd.Timedelta(days=28)) & (gps["date"] <= cap)]
    by_unit = {u: g for u, g in vis.groupby("unit_code")}
    r = rows.reset_index(drop=True)
    out = []
    for client, due in zip(r[KEY], r["due_date"]):
        end = min(due - pd.Timedelta(days=1), cap)
        start = end - pd.Timedelta(days=LAST_DAYS - 1)
        f: dict[str, float] = {f"{PD_PREFIX}unobs_days": float((due - pd.Timedelta(days=1) - end).days)}
        g = by_unit.get(units.get(client))
        if g is not None:
            w = g[(g["date"] >= max(start, a)) & (g["date"] <= end) & (g["date"] < due)]
            sig = w[w["has_signal"]]
            f[f"{PD_PREFIX}days_avail"] = float(len(w))
            f[f"{PD_PREFIX}n_sig"] = float(len(sig))
            f[f"{PD_PREFIX}nosig_flag"] = float(len(w) >= LAST_DAYS and len(sig) == 0)
            if len(sig):
                km = float(sig["km"].mean())
                f[f"{PD_PREFIX}km"] = km
                f[f"{PD_PREFIX}worked_share"] = float((sig["km"] >= features.WORKED_KM).mean())
                b = base.at[client, f"{features.GPS_PREFIX}w28_km"] if f"{features.GPS_PREFIX}w28_km" in base else np.nan
                if b == b and b > 0:
                    f[f"{PD_PREFIX}km_ratio"] = min(km / b, features.RATIO_CLIP)
                    f[f"{PD_PREFIX}drop_flag"] = float(km / b < 0.5)
            prior = g[g["date"] < max(start, a)]
            hist_sig = prior[prior["has_signal"]]
            if len(sig) and len(hist_sig) >= 5 and hist_sig["km"].mean() > 0:
                f[f"{PD_PREFIX}km_vs_recent"] = min(float(sig["km"].mean()) / float(hist_sig["km"].mean()), features.RATIO_CLIP)
        out.append(f)
    df = pd.DataFrame(out)
    df.index = pd.MultiIndex.from_arrays([r[KEY], r["installment_no"]], names=[KEY, "installment_no"])
    return df
