"""Leakage and eligibility guards for the per-installment model (synthetic data only)."""
import numpy as np
import pandas as pd

from models.andres import cuota as m

T = pd.Timestamp("2026-10-04")


def _rows(client, specs):
    out = []
    for n, (due, done) in enumerate(specs, 1):
        due = pd.Timestamp(due)
        done = pd.Timestamp(done) if done else pd.NaT
        late = float((done - due).days) if done is not pd.NaT else np.nan
        out.append(dict(client_code=client, installment_no=n, due_date=due, first_payment_date=done,
                        completed_date=done, days_late=late, days_to_first_payment=late, n_payments=1,
                        is_installment_plan=False, is_refinanced=False))
    return out


def _data(future_done="2026-10-12"):
    return pd.DataFrame(
        _rows("A", [("2026-09-20", "2026-09-20"), ("2026-09-27", "2026-09-28"), ("2026-10-11", future_done)])
        + _rows("B", [("2026-09-20", None), ("2026-09-27", "2026-09-27"), ("2026-10-11", None)]))


def test_delinquent_contract_is_excluded():
    assert m.eligible_clients(_data(), T) == {"A"}


def test_features_ignore_payments_after_cutoff():
    a, b = _data("2026-10-12"), _data(None)
    fa = m.features(a, T, m.window(a, T, {"A"}))
    fb = m.features(b, T, m.window(b, T, {"A"}))
    pd.testing.assert_frame_equal(fa, fb)


def test_labels_use_only_what_is_known():
    rows = m.window(_data(None), T, {"A"})
    assert np.isnan(m.labels(rows, pd.Timestamp("2026-10-17"))).all()
    assert (m.labels(rows, pd.Timestamp("2026-10-18")) == 1).all()
