"""Leakage guards and label rules for Victor's pipeline. Fully synthetic data (no real codes)."""
import numpy as np
import pandas as pd
import pytest

from eval import config
from models.victor import features, labels

AS_OF = pd.Timestamp("2026-10-18")


def make_cuotas(n_clients: int = 6, seed: int = 0) -> pd.DataFrame:
    """Weekly installments 2026-08-31 .. 2026-11-15 with random payment behaviour."""
    rng = np.random.default_rng(seed)
    final = pd.Timestamp(config.FINAL_CUTOFF)
    rows = []
    for c in range(n_clients):
        for k, due in enumerate(pd.date_range("2026-08-31", "2026-11-15", freq="7D")):
            delay = int(rng.choice([-1, 0, 0, 1, 2, 4, 9, 14, 25], p=[.1, .3, .15, .1, .1, .1, .05, .05, .05]))
            pay_date = due + pd.Timedelta(days=delay)
            paid = pay_date <= final
            rows.append({
                "client_code": f"C{c}", "unit_code": f"unit{c}", "installment_no": 40 + k, "due_date": due,
                "n_payments": int(paid) + int(paid and rng.random() < .2),
                "first_payment_date": pay_date if paid else pd.NaT,
                "completed_date": pay_date if paid else pd.NaT,
                "days_to_first_payment": float(delay) if paid else np.nan,
                "days_late": float(delay) if paid else np.nan,
                "is_installment_plan": bool(paid and rng.random() < .1),
                "is_refinanced": bool((not paid) and rng.random() < .3),
                "is_target_installment": due > final,
            })
    df = pd.DataFrame(rows)
    return df.sort_values(["client_code", "due_date"]).reset_index(drop=True)


def make_gps(units, start="2026-09-01", end="2026-10-31", seed=1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for u in units:
        for d in pd.date_range(start, end):
            sig = rng.random() > 0.05
            row = {"unit_code": u, "date": d, "has_signal": sig}
            names = ["km", "drive_hours", "idle_hours", "active_hours", "n_trips", "max_speed",
                     "mean_speed_moving", "night_hours", "harsh_total", "first_move_hour", "last_move_hour",
                     "max_gap_hours", "n_gaps_30m", "gnss_valid_share", "signal_pct_mean", "ext_battery_min",
                     "ev_tamper", "ev_coverage_error", "ev_low_battery", "ev_ext_power_off", "ev_overspeed"]
            for n in names:
                row[n] = float(rng.uniform(1, 100)) if sig else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def perturb_future(cuotas: pd.DataFrame, as_of: pd.Timestamp, seed: int = 5) -> pd.DataFrame:
    """Scramble every payment fact that happened AFTER as_of (and flags only knowable later)."""
    rng = np.random.default_rng(seed)
    c = cuotas.copy()
    late_done = c["completed_date"] > as_of
    shift = pd.to_timedelta(rng.integers(1, 20, late_done.sum()), unit="D")
    c.loc[late_done, "completed_date"] = c.loc[late_done, "completed_date"] + shift
    c.loc[late_done, "days_late"] = (c.loc[late_done, "completed_date"] - c.loc[late_done, "due_date"]).dt.days
    late_first = c["first_payment_date"] > as_of
    c.loc[late_first, "first_payment_date"] = c.loc[late_first, "first_payment_date"] + pd.Timedelta(days=3)
    c.loc[late_first, "days_to_first_payment"] = c.loc[late_first, "days_to_first_payment"] + 3
    c.loc[c["completed_date"] > as_of, "n_payments"] += 2
    nxt = c.groupby("client_code")["first_payment_date"].shift(-1)
    unknown_refin = ~(nxt.notna() & (nxt <= as_of))
    c.loc[unknown_refin, "is_refinanced"] = ~c.loc[unknown_refin, "is_refinanced"]
    return c


def test_payment_features_ignore_everything_after_as_of():
    cuotas, gps = make_cuotas(), make_gps([f"unit{i}" for i in range(6)])
    base = features.build_features(AS_OF, cuotas, gps)
    other = features.build_features(AS_OF, perturb_future(cuotas, AS_OF), gps)
    pd.testing.assert_frame_equal(base, other)


def test_gps_rows_on_or_after_as_of_are_ignored():
    cuotas, gps = make_cuotas(), make_gps([f"unit{i}" for i in range(6)])
    base = features.build_features(AS_OF, cuotas, gps)
    junk = gps.copy()
    future = junk["date"] >= AS_OF
    for col in junk.columns.difference(["unit_code", "date", "has_signal"]):
        junk.loc[future, col] = 1e6
    junk.loc[future, "has_signal"] = True
    pd.testing.assert_frame_equal(base, features.build_features(AS_OF, cuotas, junk))


def test_open_installment_is_open_even_if_paid_later():
    c = make_cuotas(1)
    due = pd.Timestamp("2026-10-05")
    i = c.index[c["due_date"] == due][0]
    c.loc[i, ["completed_date", "first_payment_date"]] = pd.Timestamp("2026-10-25")
    c.loc[i, "days_late"] = 18.0
    c.loc[i, "is_refinanced"] = False
    f = features.build_features(AS_OF, c, make_gps(["unit0"]))
    assert f.loc["C0", "pay_n_open"] >= 1
    assert f.loc["C0", "pay_max_open_age"] >= (AS_OF - due).days   # lateness so far, not the final 18


def test_no_signal_days_are_not_zero_km():
    c = make_cuotas(1)
    gps = make_gps(["unit0"])
    window = (gps["date"] >= AS_OF - pd.Timedelta(days=7)) & (gps["date"] < AS_OF)
    gps.loc[window, ["has_signal", "km"]] = [True, 100.0]
    silent = gps["date"].isin(pd.date_range(AS_OF - pd.Timedelta(days=7), periods=4))
    gps.loc[silent, ["has_signal", "km"]] = [False, np.nan]
    f = features.build_features(AS_OF, c, gps).loc["C0"]
    assert f["gps_w7_km"] == pytest.approx(100.0)            # mean over signal days only
    assert f["gps_w7_nosig_share"] == pytest.approx(4 / 7)    # coverage modelled explicitly
    assert f["gps_w7_n_sig"] == 3


def test_gps_window_starts_before_data_does_not_count_missing_grid_days():
    c = make_cuotas(1)
    early = pd.Timestamp("2026-09-10")
    f = features.build_features(early, c, make_gps(["unit0"])).loc["C0"]
    assert f["gps_w28_days_avail"] == 9   # only 2026-09-01..09-09 exist in the grid


def _row(due, **kw):
    base = {"client_code": "C0", "unit_code": "unit0", "installment_no": 1, "due_date": pd.Timestamp(due),
            "n_payments": 1, "first_payment_date": pd.NaT, "completed_date": pd.NaT,
            "days_to_first_payment": np.nan, "days_late": np.nan, "is_installment_plan": False,
            "is_refinanced": False, "is_target_installment": False}
    base.update(kw)
    return base


def test_label_rules_censoring_refinanced_and_threshold():
    final = pd.Timestamp(config.FINAL_CUTOFF)
    as_of = final - pd.Timedelta(days=14)
    d = lambda k: as_of + pd.Timedelta(days=k)  # noqa: E731
    rows = [
        _row(d(1), completed_date=d(1 + config.DELAY_DAYS), days_late=float(config.DELAY_DAYS)),   # positive
        _row(d(2), completed_date=d(2), days_late=0.0),                                            # negative
    ]
    pos = labels.contract_labels(pd.DataFrame(rows).assign(client_code="C1"), as_of)
    assert pos["C1"] == 1.0
    # open at the final cutoff but too recent to be known -> unknown -> excluded
    recent = pd.DataFrame([_row(final - pd.Timedelta(days=2))]).assign(client_code="C2")
    assert "C2" not in labels.contract_labels(recent, final - pd.Timedelta(days=10)).index
    # open at the cutoff and already past the threshold -> positive
    old_open = pd.DataFrame([_row(d(1))]).assign(client_code="C3")
    assert labels.contract_labels(old_open, as_of)["C3"] == 1.0
    # refinanced is never positive by itself
    refin = pd.DataFrame([_row(d(1), is_refinanced=True)]).assign(client_code="C4")
    assert labels.contract_labels(refin, as_of)["C4"] == 0.0


def test_delay_threshold_is_read_from_config(monkeypatch):
    as_of = pd.Timestamp(config.FINAL_CUTOFF) - pd.Timedelta(days=20)
    due = as_of + pd.Timedelta(days=2)
    c = pd.DataFrame([_row(due, completed_date=due + pd.Timedelta(days=8), days_late=8.0)])
    assert labels.contract_labels(c, as_of)["C0"] == 1.0          # 8 >= 7
    monkeypatch.setattr(config, "DELAY_DAYS", 10)
    assert labels.contract_labels(c, as_of)["C0"] == 0.0          # rule change = one-line edit


def test_final_cutoff_features_use_only_prior_gps():
    cuotas = make_cuotas()
    gps = make_gps([f"unit{i}" for i in range(6)])
    f = features.build_features(config.FINAL_CUTOFF, cuotas, gps)
    assert (f["gps_w7_days_avail"] == 7).all()
