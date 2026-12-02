"""Agente IA v2: Grok (xAI) en linea, con Ollama local como respaldo.

Mejoras sobre la v1:
- Proveedor en la nube (Grok, API compatible con OpenAI) -> respuestas en segundos, sirve para el jurado.
- Seudonimizacion: el proveedor externo NUNCA ve los codigos reales de contrato (CLI#####) sino alias
  estables (C-001...). La app traduce de vuelta al mostrar la respuesta.
- Mas herramientas: plan de cobranza por capacidad, contratos que empeoran, comparar reglas.
- Limite de preguntas por sesion (protege el costo de la API) y registro de herramientas usadas.
"""
import json
import os
import random
import re
from pathlib import Path
import numpy as np
import pandas as pd
from agente import Agente, HERRAMIENTAS as HERR_V1, SISTEMA as SISTEMA_V1, _r

CLAVE_GROK = Path.home() / ".millennium" / "grok_key"
MODELO_GROK = os.environ.get("GROK_MODEL", "grok-4.7")
URL_GROK = "https://api.x.ai/v1"
MAX_PREGUNTAS_SESION = 40
PATRON = re.compile(r"\bCLI\d{5}\b", re.I)

SISTEMA = SISTEMA_V1 + """
- Los contratos aparecen con alias como C-017: usalos tal cual, no son codigos reales.
- Herramientas extra: plan_cobranza (agenda por capacidad del equipo), contratos_empeorando (alerta temprana)
  y simular_regla (cambio de regla de negocio). Antes de proponer un plan, usa plan_cobranza.
- No tienes acceso a ubicaciones, nombres ni datos personales; si te los piden, explica que no se usan por privacidad."""

HERRAMIENTAS = HERR_V1 + [
    {"type": "function", "function": {
        "name": "plan_cobranza",
        "description": "Agenda de contactos segun la capacidad del equipo: a quien llamar y que dia (antes de su vencimiento), con el impacto esperado.",
        "parameters": {"type": "object", "properties": {
            "gestores": {"type": "integer", "description": "Numero de gestores de cobranza (por defecto 2)."},
            "llamadas_dia": {"type": "integer", "description": "Llamadas por gestor por dia (por defecto 15)."},
            "dias": {"type": "integer", "description": "Dias de gestion (por defecto 6)."}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "contratos_empeorando",
        "description": "Contratos cuyo riesgo subio mucho en la ultima semana (alerta temprana).",
        "parameters": {"type": "object", "properties": {
            "n": {"type": "integer", "description": "Cuantos devolver (por defecto 5)."}}, "required": []}}},
]


class Seudonimos:
    """Alias estables por proceso: CLI##### <-> C-###. Semilla local, nunca sale de la laptop."""
    def __init__(self, codigos, semilla=None):
        cods = sorted(codigos)
        rnd = random.Random(semilla if semilla is not None else _semilla())
        alias = [f"C-{i:03d}" for i in range(1, len(cods) + 1)]
        rnd.shuffle(alias)
        self.a = dict(zip(cods, alias))
        self.b = {v: k for k, v in self.a.items()}

    def ocultar(self, x):
        if isinstance(x, str):
            return PATRON.sub(lambda m: self.a.get(m.group(0).upper(), "C-???"), x)
        if isinstance(x, dict):
            return {self.ocultar(k): self.ocultar(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [self.ocultar(v) for v in x]
        return x

    def revelar(self, texto):
        return re.sub(r"\bC-\d{3}\b", lambda m: self.b.get(m.group(0), m.group(0)), texto or "")


def _semilla():
    f = Path.home() / ".millennium" / "seudonimo_semilla"
    try:
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(str(random.SystemRandom().randint(1, 10**9)))
        return int(f.read_text())
    except Exception:
        return 12345


def grok_disponible():
    return CLAVE_GROK.exists() and CLAVE_GROK.read_text().strip() != ""


class AgenteV2(Agente):
    def __init__(self, M, pred, entrenar=None, gps_diario=None, proveedor=None):
        super().__init__(M, pred, entrenar=entrenar, gps_diario=gps_diario)
        self.proveedor = proveedor or ("grok" if grok_disponible() else "ollama")
        self.seud = Seudonimos(M.d.cli.unique())  # mismos alias en todas las vistas

    # ---------- herramientas nuevas ----------
    def plan_cobranza(self, gestores=2, llamadas_dia=15, dias=6):
        from negocio import plan_por_capacidad, impacto
        g, l, dd = int(gestores or 2), int(llamadas_dia or 15), int(dias or 6)
        A = plan_por_capacidad(self.pred, self.M, g, l, dd)
        im = impacto(self.pred, A, self.M.curva_ganancia() if hasattr(self.M, "curva_ganancia") else None)
        por_dia = A.groupby(A.dia_contacto.dt.strftime("%a %d/%m")).size().to_dict()
        return {"resumen": (f"Con {g} gestores x {l} llamadas/dia x {dd} dias se contactan {len(A)} contratos "
                            f"({100 * im['frac_cartera']:.0f}% de la cartera), que concentran el {100 * im['cobertura_modelo']:.0f}% "
                            f"de los atrasos esperados (al azar seria {100 * im['cobertura_azar']:.0f}%). "
                            f"El {100 * im['a_tiempo']:.0f}% se contacta antes de su vencimiento."),
                "contactos_por_dia": por_dia,
                "primeros_10": [{"codigo": c, "dia": f"{x.dia_contacto:%a %d/%m}", "riesgo_pct": _r(100 * x.probabilidad, 0),
                                 "accion": x.accion} for c, x in A.head(10).iterrows()]}

    def contratos_empeorando(self, n=5):
        from negocio import empeorando
        e = empeorando(self.pred).head(int(n or 5))
        return {"total": int((self.pred.cambio_pts >= 15).sum()),
                "contratos": [{"codigo": c, "riesgo_hoy_pct": _r(100 * x.probabilidad, 0),
                               "riesgo_semana_pasada_pct": _r(100 * x.prob_semana_ant, 0),
                               "subio_pts": _r(x.cambio_pts, 0), "motivos": x.motivos} for c, x in e.iterrows()]}

    def _ejecutar(self, nombre, args):
        args = dict(args or {})
        if "codigo" in args:  # el modelo externo habla en alias: traducir al codigo real
            args["codigo"] = self.seud.revelar(str(args["codigo"]))
        extra = {"plan_cobranza": self.plan_cobranza, "contratos_empeorando": self.contratos_empeorando}
        if nombre in extra:
            try:
                return extra[nombre](**args)
            except TypeError as e:
                return {"error": f"argumentos invalidos: {e}"}
        return super()._ejecutar(nombre, args)

    # ---------- proveedores ----------
    def _chat_grok(self, mensajes):
        from openai import OpenAI
        cli = OpenAI(api_key=CLAVE_GROK.read_text().strip(), base_url=URL_GROK, timeout=60)
        r = cli.chat.completions.create(model=MODELO_GROK, messages=mensajes, tools=HERRAMIENTAS, temperature=0.2)
        return r.choices[0].message

    def responder(self, historial):
        if self.proveedor != "grok":
            return super().responder(historial)  # Ollama local (v1)
        msgs = [{"role": "system", "content": SISTEMA}] + [
            {"role": m["role"], "content": self.seud.ocultar(m["content"])} for m in historial[-8:]]
        self.registro = []
        for _ in range(5):
            m = self._chat_grok(msgs)
            if not m.tool_calls:
                return self.seud.revelar((m.content or "").strip())
            msgs.append({"role": "assistant", "content": m.content or "",
                         "tool_calls": [{"id": t.id, "type": "function",
                                         "function": {"name": t.function.name, "arguments": t.function.arguments}}
                                        for t in m.tool_calls]})
            for t in m.tool_calls:
                try:
                    args = json.loads(t.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                res = self._ejecutar(t.function.name, args)
                self.registro.append({"herramienta": t.function.name, "argumentos": self.seud.revelar(json.dumps(args, ensure_ascii=False))})
                msgs.append({"role": "tool", "tool_call_id": t.id,
                             "content": json.dumps(self.seud.ocultar(res), ensure_ascii=False, default=str)})
        return "No logré completar la respuesta. Intenta con una pregunta más concreta."
