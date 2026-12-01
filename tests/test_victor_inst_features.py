"""Leakage guards for the v011 installment features (``i2_*`` payments, ``pd_*`` pre-due GPS). Synthetic data only."""
import numpy as np
import pandas as pd

from eval import config
from models.victor import inst_features as IF
from models.victor import installment as inst
from test_victor_leakage import _row, make_cuotas, make_gps, perturb_future  # noqa: F401

AS_OF = pd.Timestamp("2026-10-18")
CAP = AS_OF + pd.Timedelta(days=config.GPS_EXTRA_DAYS)
UNITS = [f"unit{i}" for i in range(6)]


def _rows(cuotas, as_of=AS_OF):
    lab = inst.installment_labels(cuotas, as_of)
    return lab[~lab["client_code"].isin(inst.arrears_contracts(cuotas, as_of))].reset_index(drop=True)


def _units(cuotas):
    return cuotas.drop_duplicates("client_code").set_index("client_code")["unit_code"]


def _base(cuotas):
    return pd.DataFrame({"gps_w28_km": 50.0}, index=_units(cuotas).index)


def test_i2_features_ignore_every_payment_fact_after_as_of():
    cuotas = make_cuotas()
    rows = _rows(cuotas)
    base = IF.build_i2_features(AS_OF, cuotas, rows)
    other = IF.build_i2_features(AS_OF, perturb_future(cuotas, AS_OF), rows)
    pd.testing.assert_frame_equal(base, other)


def test_i2_features_differ_between_the_two_installments_of_a_contract():
    cuotas = make_cuotas()
    f = IF.build_i2_features(AS_OF, cuotas, _rows(cuotas))
    assert (f.groupby(level=0)["i2_days_to_due"].nunique() == 2).all()
    c = cuotas.copy()                                  # an open installment aged 6 days at the as-of date
    due = pd.Timestamp("2026-10-12")
    i = c.index[(c["client_code"] == "C0") & (c["due_date"] == due)]
    assert len(i) == 1
    c.loc[i, ["completed_date", "first_payment_date"]] = pd.NaT
    c.loc[i, ["days_late", "days_to_first_payment"]] = np.nan
    c.loc[i, "is_refinanced"] = False
    rows = _rows(c)
    assert "C0" in set(rows["client_code"]), "synthetic contract fell into the arrears exclusion"
    g = IF.build_i2_features(AS_OF, c, rows).loc["C0"]
    assert (g["i2_proj_open_age"] == 6 + g["i2_days_to_due"]).all()      # age the open installment would have at each due date


def test_lag_rate_uses_only_pairs_inside_the_history():
    dpd = np.array([10.0, 0.0, 0.0, 9.0, 0.0, 0.0])      # a late one is followed 3 steps later by a late one, never 1 or 2 steps
    r1 = IF._cond_rate(dpd, 1, True)
    r3 = IF._cond_rate(dpd, 3, True)
    assert r1 < IF.PRIOR_RATE < r3
    assert IF._cond_rate(np.array([5.0]), 2, True) == IF.PRIOR_RATE   # not enough history: the prior


def test_pre_due_features_do_not_see_days_on_or_after_the_due_date_nor_beyond_the_extra_week():
    cuotas = make_cuotas()
    gps = make_gps(UNITS, end="2026-11-08")
    rows = _rows(cuotas)
    units, base = _units(cuotas), _base(cuotas)
    ref = IF.build_pd_features(AS_OF, rows, gps, units, base)
    junk = gps.copy()
    far = junk["date"] > CAP
    for col in junk.columns.difference(["unit_code", "date", "has_signal"]):
        junk.loc[far, col] = 1e6
    junk.loc[far, "has_signal"] = True
    pd.testing.assert_frame_equal(ref, IF.build_pd_features(AS_OF, rows, junk, units, base))
    # per installment: junk on/after its own due date must not move its own features
    due_min = rows["due_date"].min()
    junk2 = gps.copy()
    junk2.loc[junk2["date"] >= due_min, "km"] = 999.0
    out = IF.build_pd_features(AS_OF, rows, junk2, units, base)
    sel = (rows["due_date"] == due_min).to_numpy()
    pd.testing.assert_frame_equal(ref[sel], out[sel])


def test_no_signal_flag_needs_three_observed_silent_days():
    cuotas = make_cuotas(1)
    gps = make_gps(["unit0"], end="2026-11-08")
    rows = _rows(cuotas)
    rows = rows[rows["due_date"] == rows["due_date"].max()]
    due = rows["due_date"].iloc[0]
    end = min(due - pd.Timedelta(days=1), CAP)
    silent = gps["date"].between(end - pd.Timedelta(days=2), end)
    gps.loc[silent, ["has_signal", "km"]] = [False, np.nan]
    out = IF.build_pd_features(AS_OF, rows, gps, _units(cuotas), _base(cuotas))
    assert out["pd_nosig_flag"].iloc[0] == 1.0
    assert out["pd_unobs_days"].iloc[0] == (due - pd.Timedelta(days=1) - end).days


def test_calendar_proxy_uses_only_the_due_date():
    assert IF._last_payday_gap(pd.Timestamp("2026-11-15")) == 0.0
    assert IF._last_payday_gap(pd.Timestamp("2026-11-02")) == 2.0          # last payday: 2026-10-31
    assert IF._last_payday_gap(pd.Timestamp("2026-11-09")) == 9.0
