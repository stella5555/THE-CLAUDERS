"""Collections agent with tools, an audit log and human approval.

The agent reads alerts and PROPOSES tasks. It cannot change a score, approve a task or send
anything: approval is a separate command run by a person, and it is not exposed as a tool.

Two ways to drive the same tools:

* ``reglas`` (default): deterministic, local, works with real data. Nothing leaves the machine.
* ``llm``: Claude chooses the tool calls. Runs ONLY on a fictitious portfolio generated here;
  there is no option to point it at real data. Needs Anthropic credentials.

    uv run python -m models.andres.agente reglas --top 20
    uv run python -m models.andres.agente reglas --demo
    uv run python -m models.andres.agente llm "Prepara las 3 gestiones más urgentes"
    uv run python -m models.andres.agente pendientes [--demo]
    uv run python -m models.andres.agente aprobar <tarea_id> --por "Nombre" [--demo]
    uv run python -m models.andres.agente rechazar <tarea_id> --por "Nombre" [--demo]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import alertas, cuota

MODEL = "claude-opus-5-5"
MAX_TURNS = 20
DEMO_OUT = cuota.DATA / "outputs" / "andres_demo"


class Desk:
    """The tools. Every call is appended to ``registro.jsonl``; tasks live in ``tareas.json``."""

    def __init__(self, alerts: pd.DataFrame, cuotas: pd.DataFrame, out: Path, policy: dict | None = None):
        self.alerts = alerts.set_index("alerta_id", drop=False)
        self.cuotas = cuotas
        self.policy = policy or alertas.load_policy()
        self.out = out
        out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ storage
    def _log(self, actor: str, event: str, detail: dict) -> None:
        line = {"hora": datetime.now(timezone.utc).isoformat(timespec="seconds"), "actor": actor,
                "evento": event, **detail}
        with open(self.out / "registro.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    def tasks(self) -> dict:
        path = self.out / "tareas.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def _save(self, tasks: dict) -> None:
        (self.out / "tareas.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=2),
                                              encoding="utf-8")

    # ------------------------------------------------------------------ tools
    def lista_prioridad(self, limite: int) -> list[dict]:
        pending = self.alerts[~self.alerts["alerta_id"].isin(self.tasks())]
        cols = ["alerta_id", "prioridad", "fecha_esperada", "probabilidad", "motivo_principal"]
        return pending.sort_values("prioridad").head(limite)[cols].to_dict("records")

    def ver_alerta(self, alerta_id: str) -> dict:
        return self.alerts.loc[alerta_id].to_dict()

    def historial_pagos(self, alerta_id: str) -> list[dict]:
        client = self.alerts.loc[alerta_id, "codigo_cliente"]
        c = self.cuotas[(self.cuotas[cuota.KEY] == client) & (self.cuotas["due_date"] <= cuota.FINAL)]
        out = []
        for r in c.sort_values("due_date").tail(6).itertuples():
            done = pd.notna(r.completed_date) and r.completed_date <= cuota.FINAL
            out.append({"n_cuota": int(r.installment_no), "vencia": r.due_date.date().isoformat(),
                        "completada": bool(done),
                        "dias_atraso": int(r.days_late) if done else None})
        return out

    def leer_politica(self) -> dict:
        return self.policy

    def crear_tarea(self, alerta_id: str, mensaje: str) -> dict:
        """Channel, action and date come from the policy-built alert, never from the caller."""
        alert = self.alerts.loc[alerta_id]
        tasks = self.tasks()
        if alerta_id in tasks:
            raise ValueError("ya existe una tarea para esta alerta")
        tasks[alerta_id] = {
            "tarea_id": alerta_id, "estado": "pendiente_de_aprobacion",
            "canal": alert["canal"], "gestionar_desde": alert["gestionar_desde"],
            "accion": alert["accion"], "motivos": alert["motivos"], "borrador": mensaje}
        self._save(tasks)
        return {"tarea_id": alerta_id, "estado": "pendiente_de_aprobacion"}

    def call(self, name: str, args: dict, actor: str):
        if name not in TOOL_NAMES:
            raise ValueError(f"herramienta no permitida: {name}")
        try:
            result = getattr(self, name)(**args)
        except Exception as exc:
            self._log(actor, name, {"entrada": args, "error": f"{type(exc).__name__}: {exc}"})
            raise
        self._log(actor, name, {"entrada": args})
        return result

    # ------------------------------------------------------------------ human only
    def decide(self, task_id: str, approve: bool, person: str) -> None:
        if not person.strip():
            raise ValueError("se necesita el nombre de quien decide")
        tasks = self.tasks()
        task = tasks[task_id]
        if task["estado"] != "pendiente_de_aprobacion":
            raise ValueError(f"la tarea ya está {task['estado']}")
        task["estado"] = "aprobada" if approve else "rechazada"
        task["decidido_por"] = person
        self._save(tasks)
        self._log(person, task["estado"], {"tarea_id": task_id})


def _tool(name: str, description: str, **props) -> dict:
    return {"name": name, "description": description, "strict": True,
            "input_schema": {"type": "object", "properties": props, "required": list(props),
                             "additionalProperties": False}}


_ID = {"type": "string", "description": "alerta_id devuelto por lista_prioridad"}
TOOLS = [
    _tool("lista_prioridad", "Alertas sin tarea, de mayor a menor prioridad.",
          limite={"type": "integer", "description": "cuántas devolver"}),
    _tool("ver_alerta", "Motivos, canal, acción y fecha de una alerta.", alerta_id=_ID),
    _tool("historial_pagos", "Últimas 6 cuotas del contrato de una alerta.", alerta_id=_ID),
    _tool("leer_politica", "Política de cobranza vigente."),
    _tool("crear_tarea", "Propone una gestión. Queda pendiente hasta que una persona la apruebe.",
          alerta_id=_ID, mensaje={"type": "string", "description": "borrador para el cliente"}),
]
TOOL_NAMES = {t["name"] for t in TOOLS}

SYSTEM = """Eres un asistente de cobranza de una financiera de vehículos en el Perú. Los datos son \
ficticios. Usa las herramientas para revisar las alertas y proponer gestiones.
Antes de crear una tarea, revisa la alerta, su historial y la política.
Redacta borradores breves y respetuosos, tratando de "usted", sin amenazas ni sanciones, y sin \
mencionar al cliente el puntaje ni los motivos del modelo.
No puedes cambiar probabilidades ni aprobar o enviar tareas: eso lo decide una persona.
Al terminar, resume en español qué tareas propusiste."""


# ---------------------------------------------------------------------- drivers
def draft(alert: dict) -> str:
    due = pd.Timestamp(alert["fecha_esperada"]).strftime("%d/%m")
    body = (f"Hola, le saludamos de su financiera. Su cuota N.° {alert['n_cuota']} vence el {due}. ")
    if alert["motivo_principal"] in ("cuota_abierta", "pago_parcial"):
        body += "Queremos conversar sobre un saldo pendiente y ver opciones que le acomoden."
    else:
        body += "Si necesita ajustar la fecha o pagar por partes, cuéntenos y lo vemos juntos."
    return body


def run_rules(desk: Desk, top: int) -> int:
    desk.call("leer_politica", {}, "agente-reglas")
    created = 0
    for item in desk.call("lista_prioridad", {"limite": top}, "agente-reglas"):
        key = {"alerta_id": item["alerta_id"]}
        alert = desk.call("ver_alerta", key, "agente-reglas")
        desk.call("crear_tarea", {**key, "mensaje": draft(alert)}, "agente-reglas")
        created += 1
    return created


def run_llm(desk: Desk, request: str, client=None) -> str:
    """Manual tool-use loop. ``desk`` must hold fictitious data (see ``main``)."""
    import anthropic

    client = client or anthropic.Anthropic()
    messages = [{"role": "user", "content": request}]
    for _ in range(MAX_TURNS):
        response = client.beta.messages.create(
            model=MODEL, max_tokens=16000, system=SYSTEM, tools=TOOLS, messages=messages,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        if response.stop_reason in ("refusal", "max_tokens"):
            raise RuntimeError(f"el modelo se detuvo: {response.stop_reason}")
        messages.append({"role": "assistant", "content": response.content})
        calls = [b for b in response.content if b.type == "tool_use"]
        if not calls:
            return "".join(b.text for b in response.content if b.type == "text")
        results = []
        for block in calls:
            try:
                value = desk.call(block.name, dict(block.input), MODEL)
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": json.dumps(value, ensure_ascii=False, default=str)})
            except Exception as exc:
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": f"{type(exc).__name__}: {exc}", "is_error": True})
        messages.append({"role": "user", "content": results})
    raise RuntimeError("el agente superó el máximo de turnos")


# ---------------------------------------------------------------------- data
def fake_portfolio(n: int = 120, seed: int = 7) -> pd.DataFrame:
    """Weekly installments for fictitious contracts (``DEMO0001``...), cut off like the real file."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        risk = rng.beta(1, 3)
        start = pd.Timestamp("2026-08-31") + pd.Timedelta(days=int(rng.integers(0, 7)))
        for week in range(11):
            due = start + pd.Timedelta(weeks=week)
            late = int(rng.integers(7, 15)) if rng.random() < risk * 0.5 else int(rng.integers(0, 2 + 6 * risk))
            done = due + pd.Timedelta(days=late)
            paid = done <= cuota.FINAL
            rows.append({cuota.KEY: f"DEMO{i + 1:04d}", "installment_no": week + 1, "due_date": due,
                         "first_payment_date": done if paid else pd.NaT,
                         "completed_date": done if paid else pd.NaT,
                         "days_late": float(late) if paid else np.nan,
                         "days_to_first_payment": float(late) if paid else np.nan,
                         "n_payments": int(paid), "is_installment_plan": False, "is_refinanced": False})
    return pd.DataFrame(rows)


def demo_desk(out: Path = DEMO_OUT) -> Desk:
    path = out / "alertas.csv"
    cuotas = fake_portfolio()
    if path.exists():
        return Desk(pd.read_csv(path), cuotas, out)
    rows = cuota.window(cuotas, cuota.FINAL, cuota.eligible_clients(cuotas, cuota.FINAL))
    alerts = alertas.build_alerts(cuotas, cuota.FINAL, rows)
    out.mkdir(parents=True, exist_ok=True)
    alerts.to_csv(path, index=False)
    return Desk(alerts, cuotas, out)


def real_desk() -> Desk:
    alerts = pd.read_csv(cuota.OUT / "alertas_cuota.csv", encoding="utf-8-sig")
    return Desk(alerts, cuota.load_cuotas(), cuota.OUT)


def main() -> None:
    ap = argparse.ArgumentParser(description="Agente de cobranza")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("reglas")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--demo", action="store_true")
    p = sub.add_parser("llm")                       # no real-data option on purpose
    p.add_argument("pedido")
    p = sub.add_parser("pendientes")
    p.add_argument("--demo", action="store_true")
    for name in ("aprobar", "rechazar"):
        p = sub.add_parser(name)
        p.add_argument("tarea_id")
        p.add_argument("--por", required=True)
        p.add_argument("--demo", action="store_true")
    args = ap.parse_args()

    if args.cmd == "llm":
        print(run_llm(demo_desk(), args.pedido))
        return
    desk = demo_desk() if args.demo else real_desk()
    if args.cmd == "reglas":
        print(f"{run_rules(desk, args.top)} tareas propuestas, pendientes de aprobación. "
              f"Carpeta: {desk.out}")
    elif args.cmd == "pendientes":
        for t in desk.tasks().values():
            if t["estado"] == "pendiente_de_aprobacion":
                print(f"{t['tarea_id']} | {t['canal']} desde {t['gestionar_desde']} | {t['motivos']}")
    else:
        desk.decide(args.tarea_id, args.cmd == "aprobar", args.por)
        print("Decisión registrada.")


if __name__ == "__main__":
    main()
