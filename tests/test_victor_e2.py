"""Entregable 2 (per installment): label, arrears-exclusion and leakage guards. Synthetic data only,
plus one optional check against the real template that is skipped when no data folder is configured."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval import config
from models.victor import installment as inst
from test_victor_leakage import _row, make_cuotas, make_gps, perturb_future

AS_OF = pd.Timestamp("2026-10-18")
FINAL = pd.Timestamp(config.FINAL_CUTOFF)
UNITS = [f"unit{i}" for i in range(6)]


def _gps_to(end: str) -> pd.DataFrame:
    return make_gps(UNITS, end=end)


def _rows(cuotas, as_of=AS_OF):
    lab = inst.installment_labels(cuotas, as_of)
    return lab[~lab["client_code"].isin(inst.arrears_contracts(cuotas, as_of))]


def test_e2_rule_values_match_the_announcement():
    assert FINAL + pd.Timedelta(days=config.UNPAID_BY_DAYS) == pd.Timestamp("2026-11-30")
    assert FINAL - pd.Timedelta(days=config.ARREARS_LAG_DAYS) == pd.Timestamp("2026-10-25")
    assert FINAL + pd.Timedelta(days=config.GPS_EXTRA_DAYS) == pd.Timestamp("2026-11-08")


def test_arrears_exclusion_follows_the_official_definition():
    rows = [
        _row("2026-10-25", client_code="A", installment_no=1),                                  # open, due <= 25 oct
        _row("2026-10-26", client_code="B", installment_no=1),                                  # open but due 26 oct
        _row("2026-10-20", client_code="C", installment_no=1, is_refinanced=True),              # Refinanciada counts
        _row("2026-10-25", client_code="D", installment_no=1, completed_date=pd.Timestamp("2026-10-30"),
             first_payment_date=pd.Timestamp("2026-10-30"), days_late=5.0),                     # completed by 1 nov
        _row("2026-10-25", client_code="E", installment_no=1, completed_date=pd.Timestamp("2026-11-03"),
             days_late=9.0),                                                                    # completed after the cutoff
    ]
    got = inst.arrears_contracts(pd.DataFrame(rows), FINAL)
    assert got == {"A", "C", "E"}


def test_labels_unpaid_and_late_are_positive_and_unobservable_rows_are_dropped():
    as_of = FINAL - pd.Timedelta(days=14)
    d = lambda k: as_of + pd.Timedelta(days=k)  # noqa: E731
    rows = [
        _row(d(1), client_code="P1", completed_date=d(9), days_late=8.0),                       # late >= 7
        _row(d(1), client_code="N1", completed_date=d(3), days_late=2.0),                       # late < 7
        _row(d(1), client_code="U1"),                                                           # open, due + 7 <= data end
        _row(d(13), client_code="X1"),                                                          # open, still can be paid in time
        _row(d(2), client_code="R1", is_refinanced=True),                                       # unpaid Refinanciada
    ]
    lab = inst.installment_labels(pd.DataFrame(rows), as_of).set_index("client_code")["label"]
    assert lab["P1"] == 1 and lab["N1"] == 0 and lab["U1"] == 1 and lab["R1"] == 1
    assert np.isnan(lab["X1"])


def test_fold_excludes_arrears_contracts_at_as_of():
    cuotas = make_cuotas()
    arrears = inst.arrears_contracts(cuotas, AS_OF)
    X, y = inst.build_fold(AS_OF, cuotas, _gps_to("2026-11-08"))
    assert set(X.index.get_level_values(0)).isdisjoint(arrears)
    assert len(X) == len(y) and y.notna().all()


def test_payments_after_as_of_are_never_used():
    cuotas, gps = make_cuotas(), _gps_to("2026-10-31")
    rows = _rows(cuotas)
    base = inst.build_e2_features(AS_OF, cuotas, gps, rows)
    other = inst.build_e2_features(AS_OF, perturb_future(cuotas, AS_OF), gps, rows)
    pd.testing.assert_frame_equal(base, other)


def test_gps_beyond_the_extra_week_is_never_used():
    cuotas, gps = make_cuotas(), _gps_to("2026-11-08")
    rows = _rows(cuotas)
    cap = AS_OF + pd.Timedelta(days=config.GPS_EXTRA_DAYS)
    base = inst.build_e2_features(AS_OF, cuotas, gps, rows)
    junk = gps.copy()
    far = junk["date"] > cap
    for col in junk.columns.difference(["unit_code", "date", "has_signal"]):
        junk.loc[far, col] = 1e6
    junk.loc[far, "has_signal"] = True
    pd.testing.assert_frame_equal(base, inst.build_e2_features(AS_OF, cuotas, junk, rows))


def test_extra_week_only_feeds_gpsx_columns_and_never_payment_or_pre_asof_columns():
    cuotas, gps = make_cuotas(), _gps_to("2026-10-31")
    rows = _rows(cuotas)
    base = inst.build_e2_features(AS_OF, cuotas, gps, rows)
    cap = AS_OF + pd.Timedelta(days=config.GPS_EXTRA_DAYS)
    junk = gps.copy()
    extra = (junk["date"] >= AS_OF) & (junk["date"] <= cap)
    for col in junk.columns.difference(["unit_code", "date", "has_signal"]):
        junk.loc[extra, col] = 777.0
    junk.loc[extra, "has_signal"] = True
    other = inst.build_e2_features(AS_OF, cuotas, junk, rows)
    frozen = [c for c in base.columns if not c.startswith(inst.GPSX_PREFIX)]
    pd.testing.assert_frame_equal(base[frozen], other[frozen])           # payments, inst_ and gps_ unchanged
    assert not base.filter(like=inst.GPSX_PREFIX).equals(other.filter(like=inst.GPSX_PREFIX))


def test_pre_due_features_only_see_days_before_the_due_date():
    cuotas, gps = make_cuotas(), _gps_to("2026-10-31")
    rows = _rows(cuotas)
    base = inst.build_e2_features(AS_OF, cuotas, gps, rows)
    junk = gps.copy()
    # make every day on/after the earliest due date of the window junk; pre-due stats must not move
    due_min = rows["due_date"].min()
    late_days = junk["date"] >= due_min + pd.Timedelta(days=1)
    junk.loc[late_days & (junk["date"] > AS_OF), "km"] = 999.0
    other = inst.build_e2_features(AS_OF, cuotas, junk, rows)
    first = rows["due_date"] == due_min
    idx = pd.MultiIndex.from_arrays([rows.loc[first, "client_code"], rows.loc[first, "installment_no"]])
    cols = [c for c in base.columns if c.startswith(f"{inst.GPSX_PREFIX}pre_")]
    pd.testing.assert_frame_equal(base.loc[idx, cols], other.loc[idx, cols])


def test_validate_e2_rejects_wrong_shapes_and_values():
    t = pd.DataFrame({"codigo_cliente": ["A", "A"], "n_cuota": [1, 2],
                      "fecha_esperada": ["2026-11-04", "2026-11-11"], "probabilidad": [np.nan, np.nan]})
    ok = t.assign(probabilidad=[0.2, 0.3])
    with pytest.raises(AssertionError):           # row count is fixed at 702 for the official template
        inst.validate_e2(ok, t)
    big = pd.DataFrame({"codigo_cliente": [f"C{i}" for i in range(inst.N_TEMPLATE_ROWS)], "n_cuota": 1,
                        "fecha_esperada": "2026-11-04", "probabilidad": np.nan})
    inst.validate_e2(big.assign(probabilidad=0.5), big)
    with pytest.raises(AssertionError):
        inst.validate_e2(big.assign(probabilidad=1.5), big)
    with pytest.raises(AssertionError):
        inst.validate_e2(big.assign(probabilidad=np.nan), big)


@pytest.mark.skipif(not (os.environ.get("DATA_DIR") and
                         (Path(os.environ.get("DATA_DIR", "")) / "plantilla_predicciones_cuota.csv").exists()),
                    reason="needs the confidential data folder")
def test_exclusion_reproduces_the_official_template_contracts():
    from models.victor import labels, paths
    cuotas = labels.load_cuotas()
    template = pd.read_csv(paths.template_cuota_path(), dtype={"fecha_esperada": str})
    keep = set(cuotas["client_code"]) - inst.arrears_contracts(cuotas, FINAL)
    assert keep == set(template["codigo_cliente"])
    rows = inst.template_rows(cuotas, template, FINAL)
    assert len(rows) == inst.N_TEMPLATE_ROWS
