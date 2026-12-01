"""v015: "new delinquencies only" label, evaluation variants and learned-parameter guards. Synthetic data only."""
import numpy as np
import pandas as pd

from eval import config
from models.victor import features, labels
from models.victor.experiments import new_delinq as ND
from models.victor.experiments import run_v015 as R
from test_victor_leakage import _row, make_cuotas, make_gps, perturb_future

AS_OF = pd.Timestamp("2026-10-18")
LAG = pd.Timedelta(days=config.ARREARS_LAG_DAYS)


def test_arrears_flag_boundary_and_late_completion_count_as_arrears():
    rows = [
        _row(AS_OF - LAG, client_code="A", installment_no=1),                                    # due exactly as_of-7, open
        _row(AS_OF - LAG + pd.Timedelta(days=1), client_code="B", installment_no=1),             # due as_of-6, open: not yet
        _row(AS_OF - LAG, client_code="C", installment_no=1, is_refinanced=True),                # Refinanciada counts
        _row(AS_OF - LAG, client_code="D", installment_no=1, completed_date=AS_OF,
             first_payment_date=AS_OF, days_late=7.0),                                           # completed on as_of: not arrears
        _row(AS_OF - LAG, client_code="E", installment_no=1, completed_date=AS_OF + pd.Timedelta(days=2),
             first_payment_date=AS_OF + pd.Timedelta(days=2), days_late=9.0),                    # paid after as_of: arrears at as_of
    ]
    flags = ND.arrears_flags(pd.DataFrame(rows), AS_OF, list("ABCDE"))
    assert flags.tolist() == [True, False, True, False, True]


def test_arrears_flag_ignores_everything_after_as_of():
    cuotas = make_cuotas(n_clients=30, seed=3)
    clients = sorted(cuotas["client_code"].unique())
    for as_of in (pd.Timestamp("2026-10-04"), AS_OF):
        base = ND.arrears_flags(cuotas, as_of, clients)
        other = ND.arrears_flags(perturb_future(cuotas, as_of), as_of, clients)
        assert (base == other).all()


def test_new_label_only_drops_arrears_positives():
    y = np.array([1, 1, 0, 0, 1])
    arr = np.array([True, False, True, False, False])
    assert ND.new_delinquency_labels(y, arr).tolist() == [0, 1, 0, 0, 1]
    assert ND.new_delinquency_labels(y, np.zeros(5, bool)).tolist() == y.tolist()   # no arrears -> identical to ALL


def test_new_label_does_not_use_arrears_that_start_inside_the_window():
    """A contract that falls into arrears only after the as-of date is still a NEW delinquency."""
    final = pd.Timestamp(config.FINAL_CUTOFF)
    as_of = final - pd.Timedelta(days=21)
    d = lambda k: as_of + pd.Timedelta(days=k)  # noqa: E731
    # in-window installment paid 9 days late (known positive); it is overdue 7+ days only AFTER as_of
    rows = [_row(d(2), client_code="N", completed_date=d(11), first_payment_date=d(11), days_late=9.0),
            # contract already in arrears at as_of with the same window behaviour
            _row(as_of - pd.Timedelta(days=10), client_code="O", installment_no=1),
            _row(d(2), client_code="O", installment_no=2, completed_date=d(11), first_payment_date=d(11), days_late=9.0)]
    cuotas = pd.DataFrame(rows)
    y_all = labels.contract_labels(cuotas, as_of)
    arr = ND.arrears_flags(cuotas, as_of, list(y_all.index))
    y_new = ND.new_delinquency_labels(y_all.to_numpy().astype(int), arr)
    got = dict(zip(y_all.index, zip(y_all.astype(int), arr, y_new)))
    assert got["N"] == (1, False, 1)
    assert got["O"] == (1, True, 0)


def _preds():
    return pd.DataFrame({"client_code": list("abcdef"), "fold": pd.Timestamp("2026-10-04"),
                         "y": [1, 1, 1, 0, 0, 0], "arrears": [True, True, False, True, False, False],
                         "M0": [.9, .8, .7, .6, .2, .1]})


def test_evaluation_variants_keep_or_drop_arrears_rows():
    p = _preds()
    a, na, nb = (ND.evaluation_frame(p, v) for v in ND.VARIANTS)
    assert len(a) == 6 and a["y"].sum() == 3
    assert len(na) == 6 and na["y"].sum() == 1                      # arrears rows stay in the list as negatives
    assert len(nb) == 3 and nb["y"].sum() == 1 and not nb["arrears"].any()
    assert na["y"].sum() == nb["y"].sum()                            # same positives, different population
    assert not na["had_open_delay"].any() and not nb["had_open_delay"].any()
    assert p["y"].sum() == 3                                         # the input is never modified


def test_penalty_strict_puts_every_arrears_contract_below_the_rest():
    rng = np.random.default_rng(0)
    s = rng.random(200)
    arr = rng.random(200) < 0.3
    out = R.penalise(R.rank_pct(s), arr, 2.0)
    assert out[arr].max() < out[~arr].min()
    # zero penalty keeps the base ranking
    assert (np.argsort(R.penalise(R.rank_pct(s), arr, 0.0)) == np.argsort(s)).all()
    # blend with w=0 / w=1 reproduces each ranking
    t = rng.random(200)
    assert (np.argsort(R.blend(s, t, 0.0)) == np.argsort(s)).all()
    assert (np.argsort(R.blend(s, t, 1.0)) == np.argsort(t)).all()


def test_learned_parameters_use_only_training_folds():
    """score_models must give the same scores when every fact after the test as-of date is scrambled
    (the labels of the test fold are never an input of the fit, only features and arrears at as_of)."""
    cuotas = make_cuotas(n_clients=60, seed=11)
    gps = make_gps([f"unit{i}" for i in range(60)])

    def fold(c, a):
        y = labels.contract_labels(c, a)
        X = features.build_features(a, c, gps, clients=list(y.index)).loc[y.index]
        return {"X": X, "y": y.to_numpy().astype(int), "arr": ND.arrears_flags(c, a, list(y.index))}

    folds_dates = [pd.Timestamp(x) for x in ("2026-09-27", "2026-10-04", "2026-10-11")]
    parts = [fold(cuotas, a) for a in folds_dates]
    test_as_of = pd.Timestamp("2026-10-18")
    clients = sorted(cuotas["client_code"].unique())
    Xte = features.build_features(test_as_of, cuotas, gps, clients=clients).loc[clients]
    arr = ND.arrears_flags(cuotas, test_as_of, clients)
    base, info = R.score_models(parts, Xte, arr, ((0,), (0, 1)))
    assert set(base) == set(R.MODELS)
    pert = perturb_future(cuotas, test_as_of)
    Xte2 = features.build_features(test_as_of, pert, gps, clients=clients).loc[clients]
    arr2 = ND.arrears_flags(pert, test_as_of, clients)
    assert (arr == arr2).all()
    other, _ = R.score_models(parts, Xte2, arr2, ((0,), (0, 1)))
    for m in R.MODELS:
        np.testing.assert_allclose(base[m], other[m], err_msg=m)
    assert base["M2_strict"][arr].max() < base["M2_strict"][~arr].min() if arr.any() and (~arr).any() else True
    assert info["delta_learn"] in R.DELTAS and info["M3"]["w"] in R.WEIGHTS
