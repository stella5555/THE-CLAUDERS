"""Leakage and correctness guards for the v012 experiments (Markov roll-rate features, discrete-time hazard,
ordinal buckets). Synthetic data only."""
import numpy as np
import pandas as pd

from eval import config
from models.victor import features
from models.victor import installment as inst
from models.victor import markov_features as MK
from models.victor.experiments import hazard as HZ
from test_victor_leakage import make_cuotas, perturb_future  # noqa: F401

AS_OF = pd.Timestamp("2026-10-18")


def _rows(cuotas, as_of=AS_OF):
    lab = inst.installment_labels(cuotas, as_of)
    lab = lab[~lab["client_code"].isin(inst.arrears_contracts(cuotas, as_of))]
    return lab[lab["label"].notna()].reset_index(drop=True)


# ------------------------------------------------------------------------------ Markov
def test_markov_features_ignore_every_payment_fact_after_as_of():
    cuotas = make_cuotas(8)
    rows = _rows(cuotas)
    base = MK.build_mk_features(AS_OF, cuotas, rows)
    other = MK.build_mk_features(AS_OF, perturb_future(cuotas, AS_OF), rows)
    pd.testing.assert_frame_equal(base, other)


def test_lateness_states_follow_the_buckets():
    assert [MK.lateness_state(v) for v in (-3, 0, 0.5, 1, 3, 4, 6, 7, 30)] == [0, 0, 0, 1, 1, 2, 2, 3, 3]
    assert MK.lateness_state(float("nan")) == -1


def test_transitions_count_only_pairs_with_final_states():
    states = np.array([0, 3, 1, 0])
    final = np.array([True, True, False, True])        # the third installment is still open and young
    t = MK._transitions(states, final)
    assert t.sum() == 1.0 and t[0, 3] == 1.0


def test_contract_matrix_is_row_stochastic_and_shrinks_to_the_population():
    pop = np.full((4, 4), 0.25)
    assert np.allclose(MK.contract_matrix(np.zeros((4, 4)), pop), pop)
    own = np.zeros((4, 4))
    own[0, 3] = 50.0
    m = MK.contract_matrix(own, pop)
    assert np.allclose(m.sum(axis=1), 1.0)
    assert m[0, 3] > 0.9 and np.allclose(m[1], pop[1])


def test_open_young_installment_is_not_used_as_a_transition_endpoint():
    c = make_cuotas(1)
    due = pd.Timestamp("2026-10-12")                    # open, 6 days old at the as-of date: provisional state
    i = c.index[c["due_date"] == due]
    c.loc[i, ["completed_date", "first_payment_date"]] = pd.NaT
    c.loc[i, ["days_late", "days_to_first_payment"]] = np.nan
    c.loc[i, "is_refinanced"] = False
    hist = features.censor_history(c, AS_OF).sort_values("due_date")
    states, final = MK._chain(hist)
    assert hist["due_date"].iloc[-1] == due and not final[-1] and states[-1] == 2     # age 6 -> bucket 4-6 days


def test_chain_steps_follow_the_installment_number():
    cuotas = make_cuotas(3)
    rows = _rows(cuotas)
    f = MK.build_mk_features(AS_OF, cuotas, rows)
    last = cuotas[cuotas["due_date"] <= AS_OF].groupby("client_code")["installment_no"].max()
    expected = f.index.get_level_values(1) - last.reindex(f.index.get_level_values(0)).to_numpy()
    assert (f["mk_steps"].to_numpy() == expected).all() and set(f["mk_steps"]) == {1.0, 2.0}
    assert ((f["mk_p7"] >= 0) & (f["mk_p7"] <= 1)).all()


# ------------------------------------------------------------------------------ hazard / ordinal
def _fold_table(cuotas):
    rows = _rows(cuotas)
    Z = rows[["client_code", "installment_no", "due_date"]].copy()
    Z["inst_days_to_due"] = (Z["due_date"] - AS_OF).dt.days.astype(float)
    return Z, rows["label"].to_numpy().astype(int)


def test_person_period_expansion_marks_only_the_payment_day():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0], "due_date": pd.to_datetime(["2026-10-20"] * 3),
                      "inst_days_to_due": [2.0, 2.0, 2.0]})
    ev = np.array([2.0, np.nan, 0.0])
    Xe, t, pos = HZ.expand(X, ev)
    assert list(pos) == [0, 0, 0] + [1] * HZ.K_DAYS + [2]
    assert list(t[pos == 0]) == [0, 0, 1] and t[pos == 1].sum() == 0 and list(t[pos == 2]) == [1]
    assert list(Xe[HZ.HZ_K][pos == 1]) == list(range(HZ.K_DAYS))
    assert list(Xe[HZ.HZ_LEAD][pos == 1]) == [2.0 + k for k in range(HZ.K_DAYS)]
    Xs, none, spos = HZ.expand(X, None)             # scoring: every row gets all K_DAYS days, no target
    assert none is None and len(Xs) == 3 * HZ.K_DAYS and (np.bincount(spos) == HZ.K_DAYS).all()


def test_outcomes_are_consistent_with_the_baseline_label_and_use_the_known_payment_day():
    cuotas = make_cuotas(10, seed=3)
    Z, y = _fold_table(cuotas)
    o = HZ.outcomes(Z, y, cuotas)
    assert ((o["bucket"] == 3) == (y == 1)).all()
    paid_in_window = o["event_day"].notna()
    assert (o.loc[paid_in_window, "event_day"] < config.DELAY_DAYS).all()
    assert (o.loc[~paid_in_window, "bucket"] == 3).all()
    assert (o["dl14"] <= 14).all() and (o["dl14"] >= 0).all()


def test_bucket_boundaries():
    assert list(HZ.bucket_of(np.array([-2.0, 0.0, 1.0, 3.0, 4.0, 6.0, 7.0, 40.0]))) == [0, 0, 1, 1, 2, 2, 3, 3]


def test_hazard_survival_is_a_probability_and_ranks_the_risky_group_higher():
    rng = np.random.default_rng(0)
    n = 400
    risk = rng.random(n)
    pays_in_window = rng.random(n) > 0.15 + 0.6 * risk          # risky rows rarely pay inside the window
    event = np.where(pays_in_window, rng.integers(0, HZ.K_DAYS, n), np.nan)
    y = (~pays_in_window).astype(int)
    X = pd.DataFrame({"f_risk": risk, "due_date": pd.Timestamp("2026-10-20"), "inst_days_to_due": 2.0})
    s = HZ.fit_hazard(X.iloc[:300], y[:300], event[:300], X.iloc[300:], ["f_risk"], 0, ((0,), (0,)))
    assert ((s > 0) & (s <= 1)).all()
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y[300:], s) > 0.65
