"""Alerts and agent guards on a fictitious portfolio. No network."""
import json
from types import SimpleNamespace as NS

import pytest

from models.andres import agente


@pytest.fixture
def desk(tmp_path):
    return agente.demo_desk(tmp_path)


def test_alerts_have_reason_and_action_inside_the_window(desk):
    a = desk.alerts
    assert len(a) > 0 and a["codigo_cliente"].str.startswith("DEMO").all()
    assert a[["motivos", "accion", "alerta"]].notna().all().all()
    assert (a["gestionar_desde"] >= "2026-11-02").all()
    assert (a["gestionar_desde"] <= a["fecha_esperada"]).all()


def test_rules_agent_proposes_pending_tasks_and_logs(desk):
    assert agente.run_rules(desk, 3) == 3
    assert {t["estado"] for t in desk.tasks().values()} == {"pendiente_de_aprobacion"}
    log = (desk.out / "registro.jsonl").read_text(encoding="utf-8").splitlines()
    assert sum(json.loads(x)["evento"] == "crear_tarea" for x in log) == 3


def test_agent_cannot_approve(desk):
    with pytest.raises(ValueError):
        desk.call("decide", {"task_id": "x", "approve": True, "person": "bot"}, "bot")


def test_only_a_named_person_decides_once(desk):
    agente.run_rules(desk, 1)
    task = next(iter(desk.tasks()))
    with pytest.raises(ValueError):
        desk.decide(task, True, "  ")
    desk.decide(task, True, "Gestora")
    assert desk.tasks()[task]["estado"] == "aprobada"
    with pytest.raises(ValueError):
        desk.decide(task, False, "Gestora")


def test_llm_loop_runs_tools_and_reports_errors(desk):
    first = desk.lista_prioridad(1)[0]["alerta_id"]
    turns = [
        NS(stop_reason="tool_use", content=[
            NS(type="tool_use", id="1", name="crear_tarea", input={"alerta_id": first, "mensaje": "Hola"}),
            NS(type="tool_use", id="2", name="ver_alerta", input={"alerta_id": "no-existe"})]),
        NS(stop_reason="end_turn", content=[NS(type="text", text="Listo")]),
    ]
    sent = []

    def create(**kw):
        sent.append(list(kw["messages"]))
        return turns.pop(0)

    client = NS(beta=NS(messages=NS(create=create)))
    assert agente.run_llm(desk, "prioriza", client=client) == "Listo"
    results = sent[1][-1]["content"]
    assert [r.get("is_error", False) for r in results] == [False, True]
    assert desk.tasks()[first]["estado"] == "pendiente_de_aprobacion"
