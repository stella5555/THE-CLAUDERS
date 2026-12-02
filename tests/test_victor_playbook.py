"""Tests of the v005 playbook pages: formulas, ladder, templates, watchlist, fairness, pilot sizing."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.victor import explain
from models.victor.app import fake_data, playbook, scoring

REPO = Path(__file__).resolve().parents[1]
REAL_CLIENT = re.compile(r"CLI\d{5}")
REAL_UNIT = re.compile(r"[A-Z]{6}\d{4}")


@pytest.fixture(scope="module")
def portfolio():
    cuotas, gps = fake_data.generate_demo(n=60, seed=11)
    return scoring.score(cuotas, gps, scoring.train_synthetic_bundle())


# ----------------------------------------------------------------------------- imports
def test_new_pages_import_and_are_registered():
    import models.victor.app.app as app
    from models.victor.app import pages_v005

    assert callable(pages_v005.page_playbook) and callable(pages_v005.page_simulador)
    assert callable(pages_v005.page_riesgo_en_aumento) and callable(pages_v005.page_piloto_equidad)
    assert app.PAGES[5:9] == pages_v005.PAGES_V005 and len(app.PAGES) == 10  # page 10 is v013 (test_victor_impact)


# ----------------------------------------------------------------------------- A. ladder + capacity
def test_stage_boundaries():
    got = {d: playbook.stage_key(d) for d in (-2, 0, 1, 3, 3.0, 4, 6, 7, 30, np.nan)}
    assert got == {-2: "al_dia", 0: "al_dia", 1: "auto", 3: "auto", 3.0: "auto", 4: "humano", 6: "humano",
                   7: "reestructura", 30: "reestructura", np.nan: "al_dia"}


def test_stickiness_comes_from_results_numbers():
    assert [playbook.stickiness(s) for s in playbook.LADDER] == [7.3, 29.1, 68.3]
    text = (REPO / "models" / "victor" / "RESULTS.md").read_text(encoding="utf-8")
    for v in ("3.9%", "7.3%", "29.1%", "68.3%"):
        assert v in text


def test_ladder_is_ordered_by_stage_then_probability(portfolio):
    lad = playbook.ladder_frame(portfolio)
    assert set(lad["etapa"]) <= {"auto", "humano", "reestructura"}
    order = {s.key: i for i, s in enumerate(playbook.LADDER)}
    assert lad["etapa"].map(order).is_monotonic_increasing
    for _, g in lad.groupby("etapa"):
        assert g["probabilidad"].is_monotonic_decreasing
    # same contracts and probabilities as the portfolio: nothing is re-scored here
    a = portfolio.alerts.set_index("codigo_cliente")["probabilidad"]
    assert np.allclose(lad["probabilidad"], a.reindex(lad["codigo_cliente"]).to_numpy())


def test_expected_captured_handles_ties_and_limits():
    s = np.array([3, 2, 2, 2, 1, 1], dtype=float)
    y = np.array([1, 1, 0, 0, 0, 1])
    got = playbook.expected_captured(s, y, [0, 1, 2, 3, 4, 5, 6])
    assert np.allclose(got, [0, 1, 1 + 1 / 3, 1 + 2 / 3, 2, 2.5, 3])
    assert (np.diff(got) >= 0).all()


def test_capture_curve_endpoints_and_random_line(portfolio):
    cc = playbook.capture_curve(portfolio)
    c = cc.curve
    assert c["n"].iloc[0] == 0 and c["n"].iloc[-1] == cc.n_contracts
    for col in ("modelo", "regla", "azar"):
        assert c[col].iloc[0] == 0 and c[col].iloc[-1] == pytest.approx(cc.n_positive)
        assert (np.diff(c[col]) >= -1e-9).all()
    assert cc.n_positive > 0
    k = round(0.2 * cc.n_contracts)
    assert c["modelo"].iloc[k] >= c["azar"].iloc[k]            # the model ranks better than chance


def test_real_top20_matches_results_md():
    ref = playbook.real_top20()
    assert ref["modelo"] == (252, 415, 0.607) and ref["regla"] == (162, 415, 0.390)
    text = (REPO / "models" / "victor" / "RESULTS.md").read_text(encoding="utf-8")
    assert "0.607 (252/415)" in text and "0.390 (162/415)" in text


def test_conservative_top20_uses_folds_oct4_oct11():
    ref = playbook.conservative_top20()
    assert ref["modelo"] == (172, 289, 0.595) and ref["regla"] == (116, 289, 0.401)


def test_contact_list_is_top_n_by_model(portfolio):
    cl = playbook.contact_list(portfolio, 7)
    assert list(cl["Contrato"]) == list(portfolio.alerts["codigo_cliente"].head(7))


# ----------------------------------------------------------------------------- B. reasons -> actions
def test_every_reason_family_has_a_playbook_entry():
    assert set(playbook.FAMILY_PLAY) == set(explain.ACTIONS) == set(explain.FAMILY_ES)


def test_reason_actions_follow_the_contract_reasons(portfolio):
    for code in portfolio.alerts["codigo_cliente"].head(15):
        plan = playbook.reason_actions(portfolio, code)
        al = portfolio.alert(code)
        raw = [al[k] for k in ("motivo_1", "motivo_2", "motivo_3") if str(al[k]).strip()]
        if raw == [explain.NO_RISK_TEXT]:
            assert plan.empty
            continue
        assert list(plan["Motivo"]) == [r.replace("Contexto GPS: ", "") for r in raw]
        assert list(plan["Origen"].str.startswith("Contexto GPS")) == [r.startswith("Contexto GPS") for r in raw]


def test_unobserved_causes_are_questions_not_model_signals():
    assert len(playbook.UNOBSERVED_CAUSES) >= 4
    for c in playbook.UNOBSERVED_CAUSES:
        assert c["preguntar"].startswith("¿") and c["si_se_confirma"] and c["precedente"]
    families = " ".join(playbook.FAMILY_PLAY) + " ".join(explain.ACTIONS)
    assert not re.search(r"accident|siniestro|desactiv", families, re.IGNORECASE)
    assert "no observa" in playbook.UNOBSERVED_NOTE


# ----------------------------------------------------------------------------- C. break-even
def test_break_even_formula():
    be = playbook.break_even(weekly_fee=350, discount_pct=10, weeks=2, delay_cost=600, p=0.45)
    assert be.offer_cost == pytest.approx(70.0)                  # S * d * w
    assert be.delta_pp == pytest.approx(70 / 600)                # C / L
    assert be.relative == pytest.approx((70 / 600) / 0.45) and be.feasible
    # the offer pays for itself exactly at delta*: gain = delta * L == cost
    assert be.delta_pp * 600 == pytest.approx(be.offer_cost)


def test_break_even_edges():
    assert playbook.break_even(350, 0, 3, 600, 0.3).delta_pp == 0
    assert playbook.break_even(350, 30, 8, 100, 0.3).feasible is False     # costs more than the whole risk
    assert playbook.break_even(350, 10, 2, 600, 0.0).relative is None
    for bad in ((350, 101, 2, 600, 0.3), (350, 10, 2, 0, 0.3), (350, 10, 2, 600, 1.5), (-1, 10, 2, 600, 0.3)):
        with pytest.raises(ValueError):
            playbook.break_even(*bad)


def test_break_even_is_linear_in_discount_and_weeks():
    a = playbook.break_even(300, 10, 2, 500, 0.5).delta_pp
    assert playbook.break_even(300, 20, 2, 500, 0.5).delta_pp == pytest.approx(2 * a)
    assert playbook.break_even(300, 10, 4, 500, 0.5).delta_pp == pytest.approx(2 * a)


def test_break_even_by_tier_covers_all_contracts(portfolio):
    t = playbook.break_even_by_tier(portfolio, 350, 10, 2, 600)
    assert t["Contratos"].sum() == len(portfolio.alerts)
    assert (t["Pueden cubrir la oferta"] <= t["Contratos"]).all()


# ----------------------------------------------------------------------------- D. templates
def test_templates_are_empathetic_safe_and_complete():
    for key in playbook.TEMPLATE_KEYS:
        text = playbook.render_template(key, playbook.TemplateContext(contrato="DEMO0001", dias_atraso=4))
        low = text.lower()
        assert len(text) <= 600
        assert "pagar" in low and "pausar" in low and "asesor" in low        # three clear options
        assert "ley 29733" in low
        assert re.search(r"le escribe|soy ", low)                            # identifiable sender
        assert "[nombre de la financiera]" in low
        for bad in playbook.FORBIDDEN_WORDS:
            assert bad not in low, (key, bad)
        assert not REAL_CLIENT.search(text) and not REAL_UNIT.search(text)


def test_template_selection_rule_matches_ladder():
    assert [playbook.template_key_for(d) for d in (0, 1, 3, 4, 6, 7, 12)] == [
        None, "dia_1_3", "dia_1_3", "dia_4", "dia_4", "oferta", "oferta"]


def test_template_fill_uses_only_fictitious_contract_data(portfolio):
    code = portfolio.alerts["codigo_cliente"].iloc[0]
    ctx = playbook.context_for_contract(portfolio, code, oferta_pct=10, oferta_semanas=2)
    assert ctx.contrato == code and code.startswith("DEMO")
    text = playbook.render_template("oferta", ctx)
    assert code in text and "10% menor durante 2 semanas" in text
    assert "sujeta a aprobación" in text


# ----------------------------------------------------------------------------- E. watchlist
def test_predict_matches_the_portfolio_scores(portfolio):
    _, prob = scoring.predict(portfolio.cuotas, portfolio.gps, portfolio.bundle)
    pd.testing.assert_series_equal(prob, portfolio.prob)


def test_watchlist_compares_with_the_week_before(portfolio):
    prev_X, prev_prob = playbook.previous_week(portfolio)
    _, direct = scoring.predict(portfolio.cuotas, portfolio.gps, portfolio.bundle,
                                portfolio.cutoff - pd.Timedelta(days=7))
    pd.testing.assert_series_equal(prev_prob, direct)
    wl = playbook.watchlist_frame(portfolio, prev_X, prev_prob)
    assert len(wl) == len(portfolio.alerts) and wl["Cambio (pp)"].is_monotonic_decreasing
    now = portfolio.prob.reindex(wl["Contrato"]).to_numpy() * 100
    before = prev_prob.reindex(wl["Contrato"]).to_numpy() * 100
    assert np.allclose(wl["Cambio (pp)"], np.round(now, 1) - np.round(before, 1), atol=0.11)
    rank = {"bajo": 0, "medio": 1, "alto": 2}
    assert (wl["Sube de nivel"] == (wl["Nivel antes"].map(rank) < wl["Nivel ahora"].map(rank))).all()


# ----------------------------------------------------------------------------- F. fairness
def test_no_protected_or_proxy_features_in_the_pipeline(portfolio):
    audit = playbook.fairness_audit(list(portfolio.X.columns), portfolio.keep)
    assert audit.flagged == [] and audit.n_features == audit.n_payment + audit.n_gps
    assert all(f.startswith("pay_") for f in audit.shipped)          # shipped model is payment-only


def test_fairness_audit_detects_protected_names_without_false_positives():
    hits = playbook.protected_hits(["pay_dpd_mean", "nacionalidad", "gps_lat_mean", "pay_n_late_last4",
                                    "gps_w14_longest_nosig_run", "pay_max_open_age", "pais_origen", "pay_dni_hash"])
    assert hits == ["nacionalidad", "gps_lat_mean", "pais_origen", "pay_dni_hash"]


def test_segment_placeholder_holds_no_numbers():
    ph = playbook.SEGMENT_PLACEHOLDER
    assert (ph.drop(columns=ph.columns[0]) == "pendiente").all().all()


# ----------------------------------------------------------------------------- G. pilot
def test_sample_size_matches_textbook_value():
    s = playbook.sample_size_two_proportions(0.5, 0.1, alpha=0.05, power=0.8)       # 50% -> 40%
    assert 385 <= s.n_per_arm <= 392 and s.n_total == 2 * s.n_per_arm
    smaller = playbook.sample_size_two_proportions(0.5, 0.2)
    assert smaller.n_per_arm < s.n_per_arm                                          # bigger effect, fewer contracts
    assert playbook.sample_size_two_proportions(0.5, 0.1, power=0.9).n_per_arm > s.n_per_arm
    with pytest.raises(ValueError):
        playbook.sample_size_two_proportions(0.05, 0.1)


def test_pilot_card_states_design():
    card = playbook.PILOT_CARD
    assert "8 semanas" in card["Duración"] and "7+" in card["Métrica principal"]
    assert "aleatoriz" in card["Unidad y asignación"] and "día 4" in card["Pregunta"]


# ----------------------------------------------------------------------------- app boot
def test_new_pages_boot_and_show_no_real_codes():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO / "models" / "victor" / "app" / "app.py"), default_timeout=300).run()
    assert not at.exception
    blob = ""
    for page in ("6. Playbook día 1-7", "7. Simulador de cuota flexible", "8. Riesgo en aumento", "9. Piloto y equidad",
                 "3. Agente de cobranza"):
        at.session_state["page"] = page
        at.run()
        assert not at.exception, page
        blob += " ".join(str(getattr(e, "value", "")) for e in [*at.markdown, *at.text_area, *at.caption, *at.warning])
    assert not REAL_CLIENT.search(blob) and not REAL_UNIT.search(blob)
    assert "DEMO" in blob and "Ley 29733" in blob and "supuesto" in blob.lower()
