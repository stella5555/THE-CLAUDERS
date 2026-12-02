"""Asistente v3: herramientas POR CUOTA (Entregable 2). Motor local (Ollama); Grok queda listo para el final.
Mismo esquema de privacidad que la v2: el motor ve alias C-### en vez de codigos reales."""
import json
import time
import pandas as pd
from agente import _r, OLLAMA_URL, MODELO_LOCAL
from agente_v2 import Seudonimos, grok_disponible, URL_GROK, MODELO_GROK, CLAVE_GROK

SISTEMA = """Eres el asistente de cobranza de Millennium (leasing de vehiculos para conductores en Peru).
Trabajas POR CUOTA: cada cliente al dia tiene 2 cuotas que vencen del 2 al 15 de noviembre, y el modelo estima la
probabilidad de que cada cuota se pague con 7 o mas dias de atraso o siga impaga al 30-nov.
Responde SIEMPRE en espanol, breve. Para cualquier numero o codigo USA LAS HERRAMIENTAS; nunca inventes datos.
Los contratos aparecen como alias (C-017): usalos tal cual. No hay datos personales ni ubicaciones.
Si una herramienta trae un campo "resumen", usalo tal cual. Si piden un mensaje para el conductor: amable, maximo 4
lineas, ofreciendo ayuda, sin mencionar el modelo, el riesgo, el GPS ni recorridos."""

HERRAMIENTAS = [
    {"type": "function", "function": {"name": "resumen_cuotas", "description": "Resumen de las 702 cuotas: por segmento, por semana y atrasos esperados.",
                                      "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "lista_cuotas", "description": "Cuotas con mayor riesgo, en orden, con su vencimiento, accion y motivos.",
                                      "parameters": {"type": "object", "properties": {
                                          "n": {"type": "integer", "description": "Cuantas (1-20, por defecto 5)."},
                                          "semana": {"type": "integer", "enum": [1, 2], "description": "1 = vencen del 2 al 8 de nov, 2 = del 9 al 15 (opcional)."}},
                                          "required": []}}},
    {"type": "function", "function": {"name": "detalle_cliente", "description": "Las 2 cuotas de un cliente con su riesgo, motivos e historial reciente.",
                                      "parameters": {"type": "object", "properties": {"codigo": {"type": "string", "description": "Alias o codigo del cliente."}},
                                                     "required": ["codigo"]}}},
    {"type": "function", "function": {"name": "plan_cuotas", "description": "Agenda de contactos por capacidad: a que cuotas llamar y que dia (2 dias antes del vencimiento).",
                                      "parameters": {"type": "object", "properties": {
                                          "gestores": {"type": "integer"}, "llamadas_dia": {"type": "integer"}}, "required": []}}},
]


class AgenteCuota:
    def __init__(self, M3, proveedor=None):
        self.M, self.p = M3, M3.pred
        self.proveedor = proveedor or ("grok" if grok_disponible() else "ollama")
        self.seud = Seudonimos(self.M.d.cli.unique())
        self.registro = []

    # ---------- herramientas ----------
    def resumen_cuotas(self):
        p = self.p
        sem = p.assign(s=(p.fexp <= "2026-11-08").map({True: "2-8 nov", False: "9-15 nov"}))
        es = sem.groupby("s").probabilidad.sum()
        seg = p.segmento.value_counts()
        return {"resumen": (f"Se evaluan {len(p)} cuotas de {p.cli.nunique()} clientes al dia. Se esperan unos "
                            f"{p.probabilidad.sum():.0f} atrasos: {es.get('2-8 nov', 0):.0f} en las cuotas que vencen del 2 al 8 de nov "
                            f"y {es.get('9-15 nov', 0):.0f} en las del 9 al 15. Hay {seg.iloc[0] if len(seg) else 0} cuotas en riesgo bajo, "
                            f"{(p.segmento.str.startswith('Medio')).sum()} en medio y {(p.segmento.str.startswith('Alto')).sum()} en alto "
                            f"(actuar antes del vencimiento). En validacion, el modelo captura el {100 * self.M.validacion.recall20.mean():.0f}% "
                            f"de los atrasos dentro del 20% mas riesgoso."),
                "cuotas": len(p), "clientes": p.cli.nunique(), "atrasos_esperados": _r(p.probabilidad.sum(), 0),
                "por_segmento": p.segmento.value_counts().to_dict(),
                "atrasos_esperados_por_semana": sem.groupby("s").probabilidad.sum().round(0).to_dict(),
                "recall20_validado_pct": _r(100 * self.M.validacion.recall20.mean(), 1)}

    def lista_cuotas(self, n=5, semana=None):
        p = self.p
        if semana in (1, 2, "1", "2"):
            p = p[(p.fexp <= "2026-11-08")] if int(semana) == 1 else p[(p.fexp > "2026-11-08")]
        n = int(min(max(int(n or 5), 1), 20))
        return {"total": len(p), "cuotas": [{"cliente": x.cli, "cuota": int(x.n), "vence": f"{x.fexp:%d/%m}",
                                             "riesgo_pct": _r(100 * x.probabilidad, 0), "accion": x.accion, "motivos": x.motivos}
                                            for _, x in p.head(n).iterrows()]}

    def detalle_cliente(self, codigo):
        c = str(codigo).strip().upper()
        q = self.p[self.p.cli == c]
        if q.empty:
            return {"error": f"{c} no esta entre los clientes evaluados (los que estaban en mora al corte se excluyen)."}
        h = self.M.d[(self.M.d.cli == c) & (self.M.d.fexp <= "2026-11-01")].tail(6)
        hist = [{"cuota": int(r.n), "vencio": f"{r.fexp:%d/%m}",
                 "atraso_dias": int(((r.fcomp if pd.notna(r.fcomp) else pd.Timestamp('2026-11-01')) - r.fexp).days)} for _, r in h.iterrows()]
        return {"cliente": c, "cuotas_por_vencer": [{"cuota": int(x.n), "vence": f"{x.fexp:%d/%m}", "riesgo_pct": _r(100 * x.probabilidad, 0),
                                                     "prioridad": int(x["rank"]), "accion": x.accion, "motivos": x.motivos} for _, x in q.iterrows()],
                "ultimas_cuotas_pagadas": hist}

    def plan_cuotas(self, gestores=2, llamadas_dia=15):
        from vista_cuota import plan_cuotas
        A, im = plan_cuotas(self.p, int(gestores or 2), int(llamadas_dia or 15))
        return {"resumen": (f"Con {gestores} gestores x {llamadas_dia} llamadas/dia se contactan {len(A)} cuotas "
                            f"({100 * im['frac']:.0f}% del total), que concentran el {100 * im['cobertura']:.0f}% de los atrasos esperados; "
                            f"el {100 * im['a_tiempo']:.0f}% se contacta antes de su vencimiento."),
                "por_dia": A.groupby(A.dia.dt.strftime('%a %d/%m')).size().to_dict(),
                "primeras": [{"cliente": x.cli, "cuota": int(x.n), "dia": f"{x.dia:%a %d/%m}", "riesgo_pct": _r(100 * x.probabilidad, 0)}
                             for _, x in A.head(8).iterrows()]}

    def _ejecutar(self, nombre, args):
        args = dict(args or {})
        if "codigo" in args:
            args["codigo"] = self.seud.revelar(str(args["codigo"]))
        f = getattr(self, nombre, None) if nombre in {h["function"]["name"] for h in HERRAMIENTAS} else None
        if f is None:
            return {"error": f"herramienta desconocida: {nombre}"}
        try:
            return f(**args)
        except TypeError as e:
            return {"error": f"argumentos invalidos: {e}"}

    # ---------- motores ----------
    def _chat(self, msgs):
        if self.proveedor == "grok":
            from openai import OpenAI
            r = OpenAI(api_key=CLAVE_GROK.read_text().strip(), base_url=URL_GROK, timeout=60).chat.completions.create(
                model=MODELO_GROK, messages=msgs, tools=HERRAMIENTAS, temperature=0.2)
            m = r.choices[0].message
            return m.content, [(t.id, t.function.name, json.loads(t.function.arguments or "{}")) for t in (m.tool_calls or [])]
        import ollama
        m = ollama.Client(host=OLLAMA_URL).chat(model=MODELO_LOCAL, messages=msgs, tools=HERRAMIENTAS,
                                                options={"temperature": 0.1, "num_ctx": 4096}).message
        return m.content, [(None, t.function.name, dict(t.function.arguments or {})) for t in (m.tool_calls or [])]

    def responder(self, historial):
        msgs = [{"role": "system", "content": SISTEMA}] + [{"role": m["role"], "content": self.seud.ocultar(m["content"])} for m in historial[-8:]]
        self.registro = []
        for _ in range(4):
            texto, llamadas = self._chat(msgs)
            if not llamadas:
                return self.seud.revelar((texto or "").strip())
            if self.proveedor == "grok":
                msgs.append({"role": "assistant", "content": texto or "", "tool_calls": [
                    {"id": i, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for i, n, a in llamadas]})
            else:
                msgs.append({"role": "assistant", "content": texto or "", "tool_calls": [{"function": {"name": n, "arguments": a}} for _, n, a in llamadas]})
            for i, n, a in llamadas:
                t0 = time.time()
                res = self.seud.ocultar(self._ejecutar(n, a))
                self.registro.append({"herramienta": n, "seg": round(time.time() - t0, 1)})
                msg = {"role": "tool", "content": json.dumps(res, ensure_ascii=False, default=str)}
                msg.update({"tool_call_id": i} if self.proveedor == "grok" else {"tool_name": n})
                msgs.append(msg)
        return "No logré completar la respuesta. Intenta con una pregunta más concreta."
