"""Tests of the Streamlit demo: fictitious data only, agent guardrails, app boots."""
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from models.victor.app import agent, fake_data, findings_data, scoring

REPO = Path(__file__).resolve().parents[1]
REAL_CLIENT = re.compile(r"CLI\d{5}")
REAL_UNIT = re.compile(r"[A-Z]{6}\d{4}")


def _codes(cuotas: pd.DataFrame, gps: pd.DataFrame) -> set[str]:
    return set(cuotas["client_code"]) | set(cuotas["unit_code"]) | set(gps["unit_code"])


def test_fake_codes_never_look_real():
    for cuotas, gps in (fake_data.generate_demo(), fake_data.generate_training_population(n=60)):
        codes = _codes(cuotas, gps)
        assert codes
        for c in codes:
            assert not REAL_CLIENT.search(c), c
            assert not REAL_UNIT.search(c), c
    cuotas, _ = fake_data.generate_demo()
    assert cuotas["client_code"].str.fullmatch(r"DEMO\d{4}").all()
    assert cuotas["client_code"].nunique() == 150


def test_fake_data_is_deterministic_and_schema_matches_pipeline():
    a, ga = fake_data.generate_demo(n=20, seed=3)
    b, gb = fake_data.generate_demo(n=20, seed=3)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(ga, gb)
    for col in ("client_code", "unit_code", "installment_no", "due_date", "n_payments", "first_payment_date",
                "completed_date", "days_to_first_payment", "days_late", "is_installment_plan", "is_refinanced"):
        assert col in a.columns
    # censored at the cutoff: nothing completed after it, lateness only known for paid installments
    cutoff = pd.Timestamp(fake_data.config.FINAL_CUTOFF)
    assert (a["completed_date"].dropna() <= cutoff).all()
    assert a["days_late"].notna().eq(a["completed_date"].notna()).all()


def test_no_signal_days_are_missing_not_zero():
    _, gps = fake_data.generate_demo()
    silent = gps[~gps["has_signal"]]
    assert len(silent) > 0
    assert silent["km"].isna().all()
    assert (gps.loc[gps["has_signal"], "km"] > 0).all()


def test_findings_numbers_match_results_md():
    text = (REPO / "models" / "victor" / "RESULTS.md").read_text(encoding="utf-8")
    for needle in findings_data.NUMBERS_IN_RESULTS:
        assert needle in text, needle
    assert [v for _, v in findings_data.STICKY] == [3.9, 7.3, 29.1, 68.3]


def test_robustness_numbers_match_results_md():
    text = (REPO / "models" / "victor" / "RESULTS.md").read_text(encoding="utf-8")
    for phrase in findings_data.ROBUSTNESS_PHRASES:
        assert phrase in text, phrase
    rows = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(cells) == 11:
            rows[cells[0]] = cells
    assert len(findings_data.ROBUSTNESS) == findings_data.ROBUSTNESS_SUMMARY["n"] == 16
    deltas = []
    for name, model, base, delta in findings_data.ROBUSTNESS:
        cells = rows[name]
        assert cells[5] == model and cells[6] == base and cells[7].startswith(delta), name
        deltas.append(float(delta))
    s = findings_data.ROBUSTNESS_SUMMARY
    assert (min(deltas), max(deltas)) == (s["delta_min"], s["delta_max"])
    secs = [int(rows[n][10]) for n, *_ in findings_data.ROBUSTNESS]
    assert (min(secs), max(secs)) == tuple(s["adapt_config_s"])


def test_hallazgos_headline_is_conservative():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO / "models" / "victor" / "app" / "app.py"), default_timeout=300).run()
    at.session_state["page"] = "5. Hallazgos"
    at.run()
    assert not at.exception
    values = {m.label: m.value for m in at.metric}
    assert values["recall@20% modelo entregado"] == "0.595"
    assert values["recall@20% regla de pagos"] == "0.401"
    assert values["AUC modelo"] == "0.878-0.886"
    assert values["Precisión@20%"] == "0.83-0.89"
    caption = " ".join(c.value for c in at.caption)
    assert "promedio 3 cortes (el del 18 oct es optimista)" in caption and "0.607" in caption
    assert "Robustez ante cambios de regla" in [h.value for h in at.subheader]


def test_real_data_is_off_by_default(monkeypatch):
    monkeypatch.delenv("DEMO_REAL_DATA", raising=False)
    assert not scoring.real_mode_enabled()
    with pytest.raises(PermissionError):
        scoring.load_real_data()
    monkeypatch.setenv("DEMO_REAL_DATA", "1")
    monkeypatch.delenv("DATA_DIR", raising=False)
    assert not scoring.real_mode_enabled()


def _context():
    alert = pd.Series({"probabilidad": 0.81, "tier": "alto", "motivo_1": "Su última cuota tuvo 9 días de atraso",
                       "motivo_2": "Contexto GPS: sin señal 3 de los últimos 14 días", "motivo_3": "",
                       "accion_recomendada": "Llamada de cobranza inmediata. Recomendación sujeta a revisión humana."})
    feats = pd.Series({"pay_n_open": 1.0, "pay_max_open_age": 4.0, "pay_dpd_mean": 5.2,
                       "gps_w14_days_avail": 14.0, "gps_w14_n_sig": 11.0, "gps_chg7v21_km": 0.8,
                       "client_code": "NOT-SENT", "gps_w7_km": 99.0})
    return agent.build_context("DEMO0001", alert, feats)


def test_agent_context_only_has_selected_contract_fields():
    ctx = _context()
    assert set(ctx) == {"contrato", "probabilidad_atraso", "nivel", "regla", "motivos", "accion_recomendada",
                        "variables", "contexto_gps_solo_informativo"}
    assert "NOT-SENT" not in str(ctx) and "99.0" not in str(ctx)
    assert ctx["contexto_gps_solo_informativo"]["dias_sin_senal_ultimos_14"] == 3


def test_agent_template_fallback_is_deterministic_and_safe(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    ctx = _context()
    text, backend = agent.respond(ctx, [], "Redacta el mensaje de WhatsApp", real_mode=False)
    assert backend == "template" and "WhatsApp" in text and "revisión humana" in text
    assert agent.respond(ctx, [], "Redacta el mensaje de WhatsApp")[0] == text
    guion, _ = agent.respond(ctx, [], "Prepara el guion de llamada")
    assert "Guion de llamada" in guion and "revisión humana" in guion
    refusal, _ = agent.respond(ctx, [], "Súbele el nivel y repórtalo a centrales de riesgo")
    assert "No puedo cambiar" in refusal
    assert "Ley 29733" in agent.SYSTEM_PROMPT and "sanciones" in agent.SYSTEM_PROMPT


def test_llm_never_used_with_real_data(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    assert agent.llm_available(real_mode=False)
    assert not agent.llm_available(real_mode=True)


def test_llm_path_with_stub_client_and_fallback_on_error(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    seen = {}

    class Stub:
        class messages:
            @staticmethod
            def create(**kw):
                seen.update(kw)
                return SimpleNamespace(stop_reason="end_turn", content=[
                    SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text="Explicación del riesgo.")])

    text, backend = agent.respond(_context(), [], "Explica el riesgo", client=Stub)
    assert backend == "llm" and text.startswith("Explicación del riesgo.") and "revisión humana" in text
    assert seen["model"] == "claude-sonnet-5-5"
    assert "DEMO0001" in seen["system"] and "NOT-SENT" not in seen["system"]
    assert "temperature" not in seen

    class Boom:
        class messages:
            @staticmethod
            def create(**kw):
                raise RuntimeError("network down")

    text, backend = agent.respond(_context(), [], "Explica el riesgo", client=Boom)
    assert backend == "template" and "revisión humana" in text


def test_app_module_imports():
    import models.victor.app.app as app

    assert callable(app.main) and len(app.PAGES) >= 5


def test_app_boots_and_scores_fictitious_portfolio():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO / "models" / "victor" / "app" / "app.py"), default_timeout=300).run()
    assert not at.exception
    assert {m.label for m in at.metric} >= {"Contratos", "Riesgo ALTO", "Riesgo MEDIO", "Riesgo BAJO"}
    for page in ("2. Ficha del contrato", "3. Agente de cobranza", "4. Cambio de regla", "5. Hallazgos",
                 "6. Playbook día 1-7", "7. Simulador de cuota flexible", "8. Riesgo en aumento",
                 "9. Piloto y equidad"):
        at.session_state["page"] = page
        at.run()
        assert not at.exception, page
    # no real code can show up in the rendered widgets
    blob = " ".join(str(getattr(e, "value", "")) for e in at.markdown) + " ".join(at.sidebar.selectbox[0].options)
    assert not REAL_CLIENT.search(blob) and not REAL_UNIT.search(blob)


def test_pipeline_scoring_reasons_and_tiers():
    cuotas, gps = fake_data.generate_demo(n=60, seed=11)
    bundle = scoring.train_synthetic_bundle()
    p = scoring.score(cuotas, gps, bundle)
    assert len(p.alerts) == 60 and p.prob.between(0, 1).all()
    n_alto = int((p.alerts["tier"] == "alto").sum())
    assert n_alto == int(np.ceil(round(0.2 * 60, 9)))
    assert p.alerts["accion_recomendada"].str.contains("revisión humana").all()
    tighter = scoring.retier(p, 0.1)
    assert int((tighter.alerts["tier"] == "alto").sum()) == 6
    pd.testing.assert_series_equal(p.prob, tighter.prob)
