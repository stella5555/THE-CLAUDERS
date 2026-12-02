"""Leakage-safe feature builder: ``build_features(as_of, cuotas, gps_daily)``.

One row per contract (``client_code``). Rules enforced here:

* Payment info is censored at ``as_of``: an installment counts as paid only if
  ``completed_date <= as_of``; otherwise it is open and its lateness so far is
  ``as_of - due_date``. ``days_late`` / ``completed_date`` after ``as_of`` are never read.
  ``n_payments`` (a count at 2026-11-01) is never used; partial payment is derived from
  ``first_payment_date <= as_of``.
* ``Refinanciada`` is censored too: it is only recognised when the next installment already had
  a payment on or before ``as_of``. It is never treated as late.
* GPS features use days in ``[as_of - w, as_of - 1]`` only (the real run: GPS ends 2026-10-31,
  cutoff 2026-11-01).
* No signal is not inactivity: usage averages are taken over days WITH signal; coverage is
  modelled explicitly (``gps_*_nosig_share``, longest silent run, days since last signal) with
  availability flags. Days without data in the grid (before the GPS start) are not counted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from eval import config

KEY = "client_code"
WORKED_KM = 20.0       # a signal day counts as "worked" when it has at least this many km
MIN_SIG_RECENT = 3     # minimum signal days in the last 7 to compute a change ratio
MIN_SIG_PREV = 7       # minimum signal days in the previous 21 to compute a change ratio
RATIO_CLIP = 5.0       # change ratios are capped (a 0.1 km/day baseline would explode the ratio)

PAY_PREFIX = "pay_"
GPS_PREFIX = "gps_"


# --------------------------------------------------------------------------- payments
def censor_history(cuotas: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Installments due on or before ``as_of`` seen exactly as they were known at ``as_of``.

    ``paid`` only if ``completed_date <= as_of``; ``dpd`` is the lateness known at ``as_of``
    (final ``days_late`` when paid, age of the open installment otherwise, NaN when refinanced).
    Nothing dated after ``as_of`` is read. Shared by the base and the experimental features.
    """
    c = cuotas.copy()
    nxt_first = c.groupby(KEY)["first_payment_date"].shift(-1)
    c["refin_asof"] = (c["is_refinanced"] & nxt_first.notna() & (nxt_first <= as_of)
                       & (not config.REFINANCED_AS_UNPAID))
    hist = c[c["due_date"] <= as_of].copy()
    hist["paid"] = hist["completed_date"].notna() & (hist["completed_date"] <= as_of)
    hist["started"] = hist["first_payment_date"].notna() & (hist["first_payment_date"] <= as_of)
    hist["age"] = (as_of - hist["due_date"]).dt.days.astype("float64")
    hist["dl"] = hist["days_late"].where(hist["paid"])                   # known only if paid by as_of
    hist["dpd"] = np.where(hist["paid"], hist["dl"].clip(lower=0), hist["age"])
    hist.loc[hist["refin_asof"], "dpd"] = np.nan                           # refinanced != unpaid
    hist["open"] = (~hist["paid"]) & (~hist["refin_asof"])
    hist["d2fp"] = hist["days_to_first_payment"].where(hist["started"])
    hist["ontime"] = hist["paid"] & (hist["dl"] <= 0)
    hist["partial_open"] = hist["started"] & ~hist["paid"]
    if config.PARTIAL_AS_LATE:                                             # in-progress plan = late
        hist.loc[hist["partial_open"], "dpd"] = hist["dpd"].clip(lower=delay)
    hist["split_done"] = hist["paid"] & ((hist["n_payments"] > 1) | hist["is_installment_plan"])
    return hist


def _payment_features(cuotas: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    delay = config.DELAY_DAYS
    c = cuotas
    hist = censor_history(c, as_of)

    rows = {}
    for client, g in hist.groupby(KEY, sort=False):
        g = g.sort_values("due_date")
        dpd = g["dpd"].to_numpy(dtype=float)
        valid = ~np.isnan(dpd)
        d = dpd[valid]
        settled = g[g["paid"]]
        dl = settled["dl"].to_numpy(dtype=float)
        op = g[g["open"]]
        ages = op["age"].to_numpy(dtype=float)
        last4 = d[-4:] if len(d) else d
        last_ontime = settled.loc[settled["ontime"], "completed_date"]
        r = {
            "n_hist": float(len(g)),
            "n_settled": float(len(settled)),
            "n_open": float(len(op)),
            "n_open_late": float((ages > 0).sum()),
            "n_open_ge_delay": float((ages >= delay).sum()),
            "max_open_age": ages.max() if len(ages) else 0.0,
            "sum_open_age": ages.sum() if len(ages) else 0.0,
            "dpd_mean": d.mean() if len(d) else np.nan,
            "dpd_max": d.max() if len(d) else np.nan,
            "dpd_std": d.std() if len(d) > 1 else np.nan,
            "dpd_last": d[-1] if len(d) else np.nan,
            "dpd_last_minus_mean": (d[-1] - d.mean()) if len(d) else np.nan,
            "dpd_diff_last2": (d[-1] - d[-2]) if len(d) > 1 else np.nan,
            "dpd_mean_last3": d[-3:].mean() if len(d) else np.nan,
            "share_ge_delay": float((d >= delay).mean()) if len(d) else np.nan,
            "share_ge1": float((d >= 1).mean()) if len(d) else np.nan,
            "n_ge_delay_last4": float((last4 >= delay).sum()) if len(d) else np.nan,
            "n_late_last4": float((last4 >= 1).sum()) if len(d) else np.nan,
            "settled_late_mean": dl.mean() if len(dl) else np.nan,
            "settled_late_max": dl.max() if len(dl) else np.nan,
            "settled_late_last": dl[-1] if len(dl) else np.nan,
            "settled_ontime_share": float((dl <= 0).mean()) if len(dl) else np.nan,
            "d2fp_mean": g["d2fp"].mean(),
            "d2fp_max": g["d2fp"].max(),
            "d2fp_last": g["d2fp"].dropna().iloc[-1] if g["d2fp"].notna().any() else np.nan,
            "n_partial_open": float(g["partial_open"].sum()),
            "n_split_done": float(g["split_done"].sum()),
            "n_refin_asof": float(g["refin_asof"].sum()),
            "weeks_since_ontime": ((as_of - last_ontime.max()).days / 7.0
                                   if len(last_ontime) else np.nan),
            "tenure_days": float((as_of - g["due_date"].min()).days),
        }
        rows[client] = r
    feats = pd.DataFrame.from_dict(rows, orient="index")
    feats.index.name = KEY

    # window installments (the ones being predicted): advance payments already known at as_of
    horizon = as_of + pd.Timedelta(days=config.HORIZON_DAYS)
    w = c[(c["due_date"] > as_of) & (c["due_date"] <= horizon)].copy()
    w["adv_started"] = w["first_payment_date"].notna() & (w["first_payment_date"] <= as_of)
    w["adv_done"] = w["completed_date"].notna() & (w["completed_date"] <= as_of)
    wf = w.groupby(KEY).agg(n_window_inst=("due_date", "size"),
                            adv_started=("adv_started", "sum"),
                            adv_done=("adv_done", "sum"),
                            due_dow=("due_date", lambda s: s.iloc[0].day_of_week))
    feats = feats.join(wf, how="outer")
    feats.columns = [PAY_PREFIX + col for col in feats.columns]
    return feats


# --------------------------------------------------------------------------- GPS
def _longest_run(flags: np.ndarray) -> float:
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return float(best)


def _window_stats(g: pd.DataFrame, tag: str) -> dict[str, float]:
    """Stats of one unit over one window. ``g`` holds the grid rows (signal and no-signal days)."""
    n_avail = len(g)
    s = g[g["has_signal"]]
    n_sig = len(s)
    out = {f"{tag}_days_avail": float(n_avail), f"{tag}_n_sig": float(n_sig)}
    out[f"{tag}_nosig_share"] = (1 - n_sig / n_avail) if n_avail else np.nan
    if n_sig == 0:
        return out
    km_sum = s["km"].sum()
    out[f"{tag}_km"] = s["km"].mean()
    out[f"{tag}_km_cv"] = (s["km"].std() / s["km"].mean()) if n_sig > 2 and s["km"].mean() > 0 else np.nan
    out[f"{tag}_drive_h"] = s["drive_hours"].mean()
    out[f"{tag}_idle_h"] = s["idle_hours"].mean()
    out[f"{tag}_active_h"] = s["active_hours"].mean()
    out[f"{tag}_trips"] = s["n_trips"].mean()
    out[f"{tag}_days_worked"] = float((s["km"] >= WORKED_KM).sum())
    out[f"{tag}_worked_share"] = float((s["km"] >= WORKED_KM).mean())
    out[f"{tag}_max_speed"] = s["max_speed"].mean()
    out[f"{tag}_mean_speed"] = s["mean_speed_moving"].mean()
    dh = s["drive_hours"].sum()
    out[f"{tag}_night_share"] = s["night_hours"].sum() / dh if dh > 0 else np.nan
    out[f"{tag}_harsh_per_100km"] = 100 * s["harsh_total"].sum() / km_sum if km_sum > 0 else np.nan
    out[f"{tag}_harsh_per_day"] = s["harsh_total"].mean()
    out[f"{tag}_first_move_h"] = s["first_move_hour"].mean()
    out[f"{tag}_last_move_h"] = s["last_move_hour"].mean()
    out[f"{tag}_max_gap_h"] = s["max_gap_hours"].max()
    out[f"{tag}_gaps_30m"] = s["n_gaps_30m"].mean()
    out[f"{tag}_gnss_valid"] = s["gnss_valid_share"].mean()
    out[f"{tag}_signal_pct"] = s["signal_pct_mean"].mean()
    out[f"{tag}_batt_min"] = s["ext_battery_min"].min()
    return out


def _gps_features(gps: pd.DataFrame, as_of: pd.Timestamp, units: pd.Series) -> pd.DataFrame:
    """``units`` maps client_code -> unit_code. Only rows with date < as_of are visible."""
    vis = gps[(gps["date"] < as_of) & (gps["date"] >= as_of - pd.Timedelta(days=28))]
    by_unit = {u: g.sort_values("date") for u, g in vis.groupby("unit_code")}
    rows = {}
    for client, unit in units.items():
        g = by_unit.get(unit)
        r: dict[str, float] = {}
        if g is None or g.empty:
            r["avail_any"] = 0.0
            rows[client] = r
            continue
        r["avail_any"] = 1.0
        d0 = (as_of - g["date"]).dt.days   # 1 = yesterday
        w7, w14, w28 = g[d0 <= 7], g[d0 <= 14], g
        prev21 = g[d0 > 7]
        prev14 = g[(d0 > 14)]
        for tag, w in (("w7", w7), ("w14", w14), ("w28", w28)):
            r.update(_window_stats(w, tag))
        ps = _window_stats(prev21, "p21")
        r["p21_n_sig"] = ps["p21_n_sig"]
        # change ratios: last 7 vs the previous 21 days, averaged over days WITH signal
        enough = (r["w7_n_sig"] >= MIN_SIG_RECENT) and (ps["p21_n_sig"] >= MIN_SIG_PREV)
        for m in ("km", "drive_h", "active_h", "trips", "worked_share", "idle_h"):
            a, b = r.get(f"w7_{m}", np.nan), ps.get(f"p21_{m}", np.nan)
            r[f"chg7v21_{m}"] = min(a / b, RATIO_CLIP) if enough and b and b > 0 else np.nan
        # level of the previous 21 days (what the driver 'normally' does) for context
        r["p21_km"] = ps.get("p21_km", np.nan)
        s14, sp14 = w14[w14["has_signal"]], prev14[prev14["has_signal"]]
        if len(s14) >= 5 and len(sp14) >= 5 and sp14["km"].mean() > 0:
            r["chg14v14_km"] = min(s14["km"].mean() / sp14["km"].mean(), RATIO_CLIP)
        s3 = g[(d0 <= 3) & g["has_signal"]]
        s28 = g[g["has_signal"]]
        if len(s3) >= 2 and len(s28) >= 7 and s28["km"].mean() > 0:
            r["chg3v28_km"] = min(s3["km"].mean() / s28["km"].mean(), RATIO_CLIP)
        # coverage dynamics
        flags = (~g["has_signal"]).to_numpy()
        r["longest_nosig_run"] = _longest_run(flags)
        sig_days = d0[g["has_signal"]]
        r["days_since_signal"] = float(sig_days.min() - 1) if len(sig_days) else float(d0.max())
        # operational events over the last 14 days (counted on signal days only)
        s14e = w14[w14["has_signal"]]
        if len(s14e):
            r["ev14_tamper_per_day"] = s14e["ev_tamper"].mean()
            r["ev14_coverage_err"] = s14e["ev_coverage_error"].sum()
            r["ev14_low_batt"] = s14e["ev_low_battery"].sum()
            r["ev14_ext_off"] = s14e["ev_ext_power_off"].sum()
            r["ev14_overspeed_per_day"] = s14e["ev_overspeed"].mean()
        rows[client] = r
    feats = pd.DataFrame.from_dict(rows, orient="index")
    feats.index.name = KEY
    feats.columns = [GPS_PREFIX + col for col in feats.columns]
    return feats


# --------------------------------------------------------------------------- public API
def build_features(as_of, cuotas: pd.DataFrame, gps_daily: pd.DataFrame,
                   clients: list[str] | None = None) -> pd.DataFrame:
    """Feature table (index = client_code) using only information strictly before ``as_of``
    for GPS and payments recorded up to and including ``as_of``."""
    as_of = pd.Timestamp(as_of).normalize()
    c = cuotas
    if clients is not None:
        c = c[c[KEY].isin(clients)]
    units = c.drop_duplicates(KEY).set_index(KEY)["unit_code"]
    pay = _payment_features(c, as_of)
    gps = _gps_features(gps_daily, as_of, units)
    feats = pay.join(gps, how="left")
    feats[f"{GPS_PREFIX}avail_any"] = feats[f"{GPS_PREFIX}avail_any"].fillna(0.0)
    return feats.sort_index()


def payment_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(PAY_PREFIX)]


def gps_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(GPS_PREFIX)]
