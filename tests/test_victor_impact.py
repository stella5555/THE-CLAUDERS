"""Tests of the v013 business-impact calculator: formulas, no NaN, numbers match the RESULTS.md aggregates,
and no money figure appears without user assumptions."""
import itertools
import math
import re
from pathlib import Path

import pytest

from models.victor.app import impact

REPO = Path(__file__).resolve().parents[1]
RESULTS = (REPO / "models" / "victor" / "RESULTS.md").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- numbers match RESULTS.md
def test_conservative_headline_matches_results_per_fold_table():
    # 0.595 vs 0.401 at the top 20% = folds 10-04 + 10-11 of the per-fold table of RESULTS.md
    for needle in ("0.585 (83/142)", "0.605 (89/147)", "0.415 (59/142)", "0.388 (57/147)"):
        assert needle in RESULTS
    assert impact.E1_CONS_MODEL == (172, 289) and impact.E1_CONS_RULE == (116, 289)
    assert round(impact.E1_CONS_MODEL[0] / impact.E1_CONS_MODEL[1], 3) == 0.595
    assert round(impact.E1_CONS_RULE[0] / impact.E1_CONS_RULE[1], 3) == 0.401
    # contract-folds: 498 labelled contracts in each of the two folds (RESULTS.md validation table)
    assert re.search(r"2026-10-04 \| prueba \| 498 \| 142", RESULTS) and re.search(r"2026-10-11 \| prueba \| 498 \| 147", RESULTS)
    assert impact.E1_CONS_CONTRACT_FOLDS == 996


def test_pooled_knots_match_the_robustness_table_of_results():
    for cap, (model, rule) in impact.E1_POOLED_KNOTS.items():
        row = next(line for line in RESULTS.splitlines() if line.startswith(f"| top_{cap:.2f} |"))
        assert f"({model}/{impact.E1_POOLED_POSITIVES})" in row and f"({rule}/{impact.E1_POOLED_POSITIVES})" in row
    assert "0.607 (252/415)" in RESULTS and "0.390 (162/415)" in RESULTS


def test_e2_conservative_figures_match_results():
    assert re.search(r"\(a\) score de contrato \(E1\) replicado a ambas cuotas \| 161 / 229 \| 0\.703", RESULTS)
    assert re.search(r"\(c\) cuota, pagos \+ GPS hasta el corte \| 166 / 229 \| 0\.725", RESULTS)
    assert impact.E2_CONS_MODEL == (166, 229) and impact.E2_CONS_REFERENCE == (161, 229)
    assert round(impact.E2_CONS_MODEL[0] / impact.E2_CONS_MODEL[1], 3) == 0.725
    assert round(impact.E2_CONS_REFERENCE[0] / impact.E2_CONS_REFERENCE[1], 3) == 0.703
    assert impact.E2_CONS_INSTALLMENTS == 1526 and 778 + 748 == 1526     # base rows of folds 10-04 and 10-11


def test_default_reach_reproduces_the_backtest_at_top_20():
    r = impact.weekly_reach(498, 0.20, impact.e1_base_rate())
    assert r.contacts == 100                                   # 20% of 498 = 99.6 -> 100, as in the backtest
    assert r.reached["modelo"] == pytest.approx(86.0, abs=0.01)   # 172/289 of 144.5 delinquencies = 86 per fold
    assert r.reached["referencia"] == pytest.approx(58.0, abs=0.01)
    assert r.reached["azar"] == pytest.approx(28.9, abs=0.01)
    assert r.precision["modelo"] == pytest.approx(0.86, abs=0.001)    # 172 / 200 (VERSIONS.md v004 interpretation)
    assert round(r.capture["modelo"].rate, 3) == 0.595 and round(r.capture["referencia"].rate, 3) == 0.401
    assert r.extra_vs_reference == pytest.approx(28.0, abs=0.01)


# ----------------------------------------------------------------------------- formulas
def test_formulas_by_hand():
    r = impact.weekly_reach(1000, 0.25, 0.30)
    pos = 1000 * 0.30
    assert r.contacts == 250 and r.expected_delinquencies == pytest.approx(pos)
    assert r.reached["modelo"] == pytest.approx(300 / 415 * pos)          # real knot at 25%
    assert r.reached["referencia"] == pytest.approx(213 / 415 * pos)
    assert r.reached["azar"] == pytest.approx(0.25 * pos)
    assert r.precision["modelo"] == pytest.approx(r.reached["modelo"] / 250)
    assert r.ceiling_reached == pytest.approx(min(250, pos))


def test_contacts_for_does_not_trip_on_float_noise():
    assert impact.contacts_for(500, 0.2) == 100          # 0.2 * 500 = 100.00000000000001
    assert impact.contacts_for(498, 0.2) == 100
    assert impact.contacts_for(702, 0.2) == 141
    with pytest.raises(ValueError):
        impact.contacts_for(0, 0.2)


def test_capture_curve_is_monotone_and_beats_the_rule_and_random():
    prev_m = prev_r = -1.0
    for pct in range(10, 31):
        c = impact.e1_capture(pct / 100)
        assert c["modelo"].rate >= prev_m and c["referencia"].rate >= prev_r
        assert c["modelo"].rate > c["referencia"].rate > c["azar"].rate
        prev_m, prev_r = c["modelo"].rate, c["referencia"].rate


def test_sources_are_labelled_and_no_extrapolation():
    assert "conservadora" in impact.e1_capture(0.20)["modelo"].source
    assert "pooled" in impact.e1_capture(0.25)["modelo"].source
    assert "interpolación" in impact.e1_capture(0.22)["modelo"].source
    for bad in (0.05, 0.31, 0.5):
        with pytest.raises(ValueError):
            impact.e1_capture(bad)


def test_contacts_needed_inverts_the_curve_and_ranks_model_first():
    need = impact.contacts_needed(498, 0.595)
    assert need["modelo"] == 100                         # the model reaches 59.5% at exactly 20% of 498 (99.6 -> 100)
    assert need["referencia"] > need["modelo"]
    assert need["azar"] == math.ceil(0.595 * 498)
    hi = impact.contacts_needed(498, 0.70)
    assert hi["modelo"] is not None and hi["referencia"] is None      # rule never reaches 70% within 30% of contracts
    top = impact.contacts_needed(498, 0.90)
    assert top["modelo"] is None and top["referencia"] is None and top["azar"] == math.ceil(0.9 * 498)
    # round trip: capture at the capacity needed returns the target
    cap = impact.capacity_for(0.5, "modelo")
    assert impact.e1_capture(cap)["modelo"].rate == pytest.approx(0.5, abs=1e-6)


# ----------------------------------------------------------------------------- money only with assumptions
def test_no_assumptions_means_no_money():
    r = impact.weekly_reach(498, 0.2, impact.e1_base_rate())
    m = impact.money(r, None, None, None)
    assert m == impact.Money(None, None, None, None, None, None)
    m0 = impact.money(r, 0.0, 0.0, 0.0)                  # the widgets' defaults
    assert m0 == impact.Money(None, None, None, None, None, None)


def test_money_formulas_by_hand():
    r = impact.weekly_reach(498, 0.2, impact.e1_base_rate())
    m = impact.money(r, 5.0, 0.10, 200.0)
    assert m.contact_cost == pytest.approx(100 * 5.0)
    assert m.prevented["modelo"] == pytest.approx(86.0 * 0.10)
    assert m.avoided_loss["modelo"] == pytest.approx(86.0 * 0.10 * 200.0)
    assert m.net["modelo"] == pytest.approx(86.0 * 0.10 * 200.0 - 500.0)
    assert m.incremental_vs_reference == pytest.approx((86.0 - 58.0) * 0.10 * 200.0)
    assert m.break_even_pct["modelo"] == pytest.approx(5.0 / (0.86 * 200.0))
    # at the break-even prevention the net is exactly zero
    be = m.break_even_pct["modelo"]
    m2 = impact.money(r, 5.0, be, 200.0)
    assert m2.net["modelo"] == pytest.approx(0.0, abs=1e-9)


def test_partial_assumptions_show_only_what_they_support():
    r = impact.weekly_reach(498, 0.2, impact.e1_base_rate())
    only_cost = impact.money(r, 5.0, None, None)
    assert only_cost.contact_cost == 500 and only_cost.prevented is None and only_cost.net is None and only_cost.break_even_pct is None
    cost_loss = impact.money(r, 5.0, None, 200.0)               # break-even needs no effect assumption
    assert cost_loss.break_even_pct is not None and cost_loss.avoided_loss is None and cost_loss.net is None
    pct_only = impact.money(r, None, 0.2, None)
    assert pct_only.prevented is not None and pct_only.avoided_loss is None and pct_only.net is None


def test_invalid_inputs_are_rejected():
    r = impact.weekly_reach(498, 0.2, 0.29)
    for args in ((-1, 0.1, 10), (1, -0.1, 10), (1, 0.1, -10), (1, 1.5, 10), (float("nan"), 0.1, 10)):
        with pytest.raises(ValueError):
            impact.money(r, *args)
    with pytest.raises(ValueError):
        impact.weekly_reach(498, 0.2, 0.0)
    with pytest.raises(ValueError):
        impact.weekly_reach(498, 0.2, 0.29, "e3")


def test_e2_is_fixed_at_20_percent_and_matches_results():
    r = impact.weekly_reach(702, 0.30, impact.e2_base_rate(), "e2")     # the capacity argument is ignored for E2
    assert r.capacity == 0.20 and r.contacts == 141
    assert round(r.capture["modelo"].rate, 3) == 0.725 and round(r.capture["referencia"].rate, 3) == 0.703
    assert r.reached["modelo"] > r.reached["referencia"] > r.reached["azar"]
    assert 0.5 < r.precision["modelo"] < 0.6      # 166 captured over ~306 contacted installments in the backtest = 0.54


# ----------------------------------------------------------------------------- no NaN / inf anywhere
def test_no_nan_or_inf_across_the_input_grid():
    def finite(x):
        return x is None or (isinstance(x, (int, float)) and math.isfinite(x))

    for units, pct, base, deliv in itertools.product((10, 498, 702, 5000), range(10, 31, 5), (0.05, 0.29, 0.9), ("e1", "e2")):
        r = impact.weekly_reach(units, pct / 100, base, deliv)
        vals = list(r.reached.values()) + list(r.precision.values()) + [r.expected_delinquencies, r.extra_vs_reference, r.ceiling_reached]
        assert all(finite(v) for v in vals) and r.contacts >= 1
        for cost, prev, loss in itertools.product((0.0, 3.5), (0.0, 0.25, 1.0), (0.0, 150.0)):
            m = impact.money(r, cost, prev, loss)
            nums = [m.contact_cost, m.incremental_vs_reference]
            for d in (m.prevented, m.avoided_loss, m.net, m.break_even_pct):
                nums += list(d.values()) if d else []
            assert all(finite(v) for v in nums)
    for target in (0.05, 0.2, 0.595, 0.7, 0.795, 0.9, 1.0):
        for v in impact.contacts_needed(498, target).values():
            assert v is None or v >= 1


# ----------------------------------------------------------------------------- page wiring and hygiene
def test_page_is_registered_last_and_importable():
    import models.victor.app.app as app
    from models.victor.app import pages_v013

    assert app.PAGES[-1] == pages_v013.PAGE_IMPACT == "10. Impacto en cobranza" and callable(pages_v013.page_impacto)


def test_page_sources_have_no_real_identifiers():
    real_client, real_unit = re.compile(r"CLI\d{5}"), re.compile(r"[A-Z]{6}\d{4}")
    for name in ("impact.py", "pages_v013.py"):
        text = (REPO / "models" / "victor" / "app" / name).read_text(encoding="utf-8")
        assert not real_client.search(text) and not real_unit.search(text)


def test_formulas_text_lists_every_money_formula():
    names = {n for n, _ in impact.FORMULAS}
    assert {"Costo de contactar", "Atrasos evitados", "Pérdida evitada", "Resultado neto", "Punto de equilibrio"} <= names
