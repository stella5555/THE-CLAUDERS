"""Rule-change robustness: config patching, rule switches and fold adaptation (synthetic data)."""
import pandas as pd
import pytest

from eval import config
from models.victor import backtest, labels, settings, stress_test
from tests.test_victor_leakage import make_cuotas

AS_OF = pd.Timestamp("2026-10-18")


@pytest.fixture
def cuotas():
    c = make_cuotas(n_clients=20, seed=3)
    c["installment_plan_ongoing"] = False
    # one open installment inside the window with a plan in progress
    win = c[(c["due_date"] > AS_OF) & (c["due_date"] <= AS_OF + pd.Timedelta(days=14))
            & c["completed_date"].isna() & ~c["is_refinanced"]]
    c.loc[win.index[:3], "installment_plan_ongoing"] = True
    return c


def test_patched_rules_applies_and_restores():
    before = (config.DELAY_DAYS, config.HORIZON_DAYS, config.TOP_FRAC, settings.TEST_FOLDS)
    with stress_test.patched_rules({"DELAY_DAYS": 10, "HORIZON_DAYS": 21, "TOP_FRAC": 0.3}):
        assert (config.DELAY_DAYS, config.HORIZON_DAYS, config.TOP_FRAC) == (10, 21, 0.3)
        assert settings.purge_horizon_days() == 31
    assert (config.DELAY_DAYS, config.HORIZON_DAYS, config.TOP_FRAC, settings.TEST_FOLDS) == before


def test_patched_rules_restores_after_exception():
    with pytest.raises(RuntimeError):
        with stress_test.patched_rules({"DELAY_DAYS": 3}):
            raise RuntimeError("boom")
    assert config.DELAY_DAYS == 7


def test_unknown_key_is_rejected():
    with pytest.raises(KeyError):
        with stress_test.patched_rules({"DELAY_DAY": 3}):
            pass


def test_cutoff_shift_moves_every_fold_and_restores():
    ref = settings.ALL_FOLDS
    with stress_test.patched_rules({stress_test.SHIFT_KEY: -7}):
        assert settings.ALL_FOLDS == tuple(d - pd.Timedelta(days=7).to_pytimedelta() for d in ref)
    assert settings.ALL_FOLDS == ref


def test_reference_folds_unchanged_by_rebuild():
    assert [d.isoformat() for d in settings.ALL_FOLDS] == [
        "2026-09-20", "2026-09-27", "2026-10-04", "2026-10-11", "2026-10-18"]


def test_refinanced_as_unpaid_changes_labels(cuotas):
    base = labels.installment_labels(cuotas, AS_OF)
    refin = base[base["is_refinanced"]]
    assert (refin["label"] == 0).all()
    with stress_test.patched_rules({"REFINANCED_AS_UNPAID": True}):
        flipped = labels.installment_labels(cuotas, AS_OF)
    flipped = flipped.loc[refin.index]
    assert not (flipped["label"] == 0).any()          # now positive or unknown, never a forced 0


def test_partial_as_late_makes_ongoing_plans_positive(cuotas):
    with stress_test.patched_rules({"PARTIAL_AS_LATE": True}):
        w = labels.installment_labels(cuotas, AS_OF)
    assert (w.loc[w["installment_plan_ongoing"], "label"] == 1).all()


def test_min_history_excludes_short_histories(cuotas):
    y0 = labels.contract_labels(cuotas, pd.Timestamp("2026-09-13"))
    with stress_test.patched_rules({"MIN_HISTORY_INSTALLMENTS": 4}):
        y4 = labels.contract_labels(cuotas, pd.Timestamp("2026-09-13"))   # only 3 installments due
    assert len(y0) > 0 and len(y4) == 0


def test_unobservable_fold_detection():
    pos = pd.Series([1.0] * 30 + [0.0] * 30)
    tables = {a: (pd.DataFrame(index=pos.index), pos) for a in settings.ALL_FOLDS}
    tables[settings.TEST_FOLDS[-1]] = (pd.DataFrame(index=pos.index[:30]), pos.iloc[30:])   # no positives
    assert backtest.unobservable_test_folds(tables) == [settings.TEST_FOLDS[-1]]


def test_parse_set():
    name, spec = stress_test.parse_set("mine:DELAY_DAYS=10,PARTIAL_AS_LATE=true,TOP_FRAC=0.3")
    assert name == "mine" and spec["overrides"] == {"DELAY_DAYS": 10, "PARTIAL_AS_LATE": True, "TOP_FRAC": 0.3}


def test_builtin_scenarios_use_allowed_keys():
    allowed = {*stress_test.CONFIG_KEYS, stress_test.SHIFT_KEY}
    for spec in stress_test.SCENARIOS.values():
        assert set(spec["overrides"]) <= allowed
