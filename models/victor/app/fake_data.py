"""Deterministic generator of FICTITIOUS contracts for the public demo.

Nothing here is derived from real clients: codes are ``DEMO0001``-style, unit codes are
``DEMO-U0001``-style (they can never match the real ``CLI\\d{5}`` / ``[A-Z]{6}\\d{4}`` formats),
and every number comes from a seeded random generator with plausible shapes (weekly
installments, sticky lateness, daily GPS summaries with no-signal gaps).

The output has the same schema the pipeline expects:

* ``cuotas``: what ``models.victor.labels.load_cuotas`` returns, censored at ``FINAL_CUTOFF``
  (a payment after the cutoff is not visible: the installment is simply open).
* ``gps``: what ``models.victor.gps_daily.build_gps_daily`` returns: one row per unit and day
  with ``has_signal`` and NULL metrics (never 0 km) on days without reports.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from eval import config

N_INSTALLMENTS = 11
GPS_START = pd.Timestamp("2026-09-01")
CLIENT_PREFIX = "DEMO"
UNIT_PREFIX = "DEMO-U"

# Next-installment lateness bucket given the previous one (buckets: <=0, 1-3, 4-6, 7+ days).
# Rows are shaped after the stickiness the team measured (RESULTS.md: late from 4 days is sticky).
_TRANS = np.array([
    [0.62, 0.26, 0.10, 0.02],
    [0.40, 0.33, 0.20, 0.07],
    [0.15, 0.20, 0.40, 0.25],
    [0.05, 0.10, 0.15, 0.70],
])
_TYPE_SHIFT = {            # multiplicative tilt of the (<=0, 7+) columns per payer type
    "good": (1.35, 0.30),
    "avg": (1.0, 1.0),
    "bad": (0.50, 2.4),
}
_TYPE_P = {"good": 0.45, "avg": 0.30, "bad": 0.25}
_DOW_KM = np.array([1.0, 1.05, 1.05, 1.05, 1.1, 1.0, 0.72])  # Monday..Sunday


def client_code(i: int, prefix: str = CLIENT_PREFIX) -> str:
    return f"{prefix}{i:04d}"


def unit_code(i: int, prefix: str = UNIT_PREFIX) -> str:
    return f"{prefix}{i:04d}"


def _bucket_value(rng: np.random.Generator, b: int) -> int:
    if b == 0:
        return int(rng.choice([-3, -2, -1, 0], p=[0.05, 0.10, 0.25, 0.60]))
    if b == 1:
        return int(rng.integers(1, 4))
    if b == 2:
        return int(rng.integers(4, 7))
    return int(min(7 + rng.geometric(0.2) - 1, 35))


def _lateness_path(rng: np.random.Generator, kind: str, n: int) -> list[int]:
    lo, hi = _TYPE_SHIFT[kind]
    rows = _TRANS.copy()
    rows[:, 0] *= lo
    rows[:, 3] *= hi
    rows /= rows.sum(axis=1, keepdims=True)
    start = rows[0] if kind != "bad" else rows[2]
    b = int(rng.choice(4, p=start))
    out = [_bucket_value(rng, b)]
    for _ in range(n - 1):
        b = int(rng.choice(4, p=rows[b]))
        out.append(_bucket_value(rng, b))
    return out


def _make_cuotas(rng: np.random.Generator, n: int, client_prefix: str, unit_prefix: str):
    final = pd.Timestamp(config.FINAL_CUTOFF)
    kinds = rng.choice(list(_TYPE_P), size=n, p=list(_TYPE_P.values()))
    first_due_offsets = rng.choice([-1, 0, 1, 2, 3, 4, 5], size=n, p=[.05, .20, .21, .19, .19, .15, .01])
    rows, bad_score = [], {}
    for i in range(n):
        code, unit = client_code(i + 1, client_prefix), unit_code(i + 1, unit_prefix)
        dls = _lateness_path(rng, str(kinds[i]), N_INSTALLMENTS)
        bad_score[unit] = float(np.mean(np.array(dls) >= 4))
        plan_idx = set(rng.choice(N_INSTALLMENTS, size=int(rng.random() < 0.10) * int(rng.integers(1, 3)),
                                  replace=False).tolist())
        for k in range(N_INSTALLMENTS):
            due = pd.Timestamp("2026-09-01") + pd.Timedelta(days=int(first_due_offsets[i]) + 7 * k)
            dl = dls[k]
            pay = due + pd.Timedelta(days=dl)
            plan = k in plan_idx
            completed = pay <= final
            row = dict(client_code=code, unit_code=unit, installment_no=40 + k, due_date=due,
                       n_payments=0, first_payment_date=pd.NaT, completed_date=pd.NaT,
                       days_to_first_payment=np.nan, days_late=np.nan,
                       is_installment_plan=plan, is_refinanced=False)
            if completed:
                n_pay = int(rng.integers(2, 5)) if plan else 1
                first = pay - pd.Timedelta(days=int(rng.integers(2, 9)) if plan else 0)
                first = max(first, due - pd.Timedelta(days=3)) if plan else first
                row.update(n_payments=n_pay, first_payment_date=first, completed_date=pay,
                           days_to_first_payment=float((first - due).days), days_late=float(dl))
            elif due <= final:                      # open and overdue at the cutoff
                if rng.random() < 0.22:             # partial payment already started
                    span = max((final - due).days, 0)
                    first = due + pd.Timedelta(days=int(rng.integers(0, span + 1)))
                    row.update(n_payments=1, first_payment_date=first,
                               days_to_first_payment=float((first - due).days),
                               is_installment_plan=True)
            elif rng.random() < 0.03:               # paid in advance (not yet due)
                first = final - pd.Timedelta(days=int(rng.integers(0, 4)))
                row.update(n_payments=1, first_payment_date=first,
                           days_to_first_payment=float((first - due).days))
            rows.append(row)
    cuotas = pd.DataFrame(rows)
    for col in ("due_date", "first_payment_date", "completed_date"):
        cuotas[col] = pd.to_datetime(cuotas[col])
    cuotas["n_payments"] = cuotas["n_payments"].astype("int32")
    cuotas["installment_no"] = cuotas["installment_no"].astype("int32")
    return cuotas.sort_values(["client_code", "due_date"]).reset_index(drop=True), bad_score


GPS_COLS = ["km", "drive_hours", "idle_hours", "active_hours", "n_trips", "night_hours", "max_speed",
            "mean_speed_moving", "first_move_hour", "last_move_hour", "harsh_total", "max_gap_hours",
            "n_gaps_30m", "gnss_valid_share", "signal_pct_mean", "ext_battery_min", "ev_tamper",
            "ev_low_battery", "ev_coverage_error", "ev_ext_power_off", "ev_overspeed"]


def _make_gps(rng: np.random.Generator, n: int, unit_prefix: str, bad_score: dict[str, float]) -> pd.DataFrame:
    end = pd.Timestamp(config.FINAL_CUTOFF) - pd.Timedelta(days=1)       # last GPS day = cutoff - 1
    days = pd.date_range(GPS_START, end, freq="D")
    nd = len(days)
    dow = days.day_of_week.to_numpy()
    frames = []
    for i in range(n):
        unit = unit_code(i + 1, unit_prefix)
        base = float(np.clip(rng.normal(131, 45), 25, 320))
        km = base * _DOW_KM[dow] * rng.lognormal(0.0, 0.22, nd)
        # a usage drop that tends to coincide with lateness (concurrent, not leading)
        if rng.random() < 0.10 + 0.30 * bad_score.get(unit, 0.0):
            length = int(rng.integers(5, 13))
            km[nd - length:] *= rng.uniform(0.30, 0.70)
        signal = np.ones(nd, dtype=bool)
        for _ in range(int(rng.integers(1, 4)) if rng.random() < 0.12 else 0):
            s, ln = int(rng.integers(0, nd - 6)), int(rng.integers(1, 5))
            signal[s:s + ln] = False
        if rng.random() < 0.05:                                          # silent for the last days
            signal[nd - int(rng.integers(2, 6)):] = False
        msp = float(np.clip(rng.normal(25.6, 3.0), 15, 40))
        drive = km / msp * rng.uniform(0.85, 1.1, nd)
        df = pd.DataFrame({
            "unit_code": unit, "date": days, "has_signal": signal,
            "km": km, "drive_hours": drive,
            "idle_hours": rng.gamma(4.0, 0.95, nd),
            "active_hours": np.clip(np.round(7 + drive * 1.3 + rng.normal(0, 1.5, nd)), 3, 24),
            "n_trips": np.round(np.clip(km / 10.7 + rng.normal(0, 2.0, nd), 0, None)),
            "night_hours": drive * rng.uniform(0.0, 0.35, nd),
            "max_speed": np.clip(rng.normal(80, 10, nd), 45, 130).round(),
            "mean_speed_moving": msp * rng.uniform(0.92, 1.08, nd),
            "first_move_hour": np.clip(rng.normal(5.5, 2.0, nd), 0, 10),
            "last_move_hour": np.clip(rng.normal(22.0, 1.2, nd), 17, 23.9),
            "harsh_total": rng.poisson(np.clip(km, 1, None) * 0.2).astype(float),
            "max_gap_hours": rng.exponential(0.3, nd) + 0.02,
            "n_gaps_30m": rng.poisson(0.5, nd).astype(float),
            "gnss_valid_share": np.clip(rng.normal(0.997, 0.003, nd), 0.9, 1.0),
            "signal_pct_mean": np.clip(rng.normal(97.5, 1.0, nd), 85, 100),
            "ext_battery_min": rng.normal(11.7, 0.25, nd),
            "ev_tamper": rng.poisson(9, nd).astype(float),
            "ev_low_battery": rng.poisson(0.05, nd).astype(float),
            "ev_coverage_error": rng.poisson(0.05, nd).astype(float),
            "ev_ext_power_off": np.zeros(nd),
            "ev_overspeed": rng.poisson(1.0, nd).astype(float),
        })
        df.loc[~signal, GPS_COLS] = np.nan                               # no signal != 0 km
        df["night_share"] = df["night_hours"] / df["drive_hours"].where(df["drive_hours"] > 0)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def generate_demo(n: int = 150, seed: int = 7, client_prefix: str = CLIENT_PREFIX,
                  unit_prefix: str = UNIT_PREFIX) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(cuotas, gps_daily)`` for ``n`` fictitious contracts, fully determined by ``seed``."""
    rng = np.random.default_rng(seed)
    cuotas, bad_score = _make_cuotas(rng, n, client_prefix, unit_prefix)
    gps = _make_gps(rng, n, unit_prefix, bad_score)
    return cuotas, gps


def generate_training_population(n: int = 450, seed: int = 2026) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A bigger fictitious population (``TRN`` codes) used ONLY to train the in-app fallback model
    and to re-train when a business rule changes. Never displayed."""
    return generate_demo(n, seed, client_prefix="TRN", unit_prefix="TRN-U")
