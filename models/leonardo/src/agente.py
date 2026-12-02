"""Agente IA v1 (gratuito y local): asistente de cobranza que usa el modelo como herramienta.

Corre con Ollama en la propia laptop: los datos NUNCA salen de la maquina.
Para cambiar a Claude (si hay creditos), solo hay que implementar otro `_chat` (ver BACKENDS).
"""
import json
import time
import numpy as np
import pandas as pd

MODELO_LOCAL = "qwen2.5:3b"
OLLAMA_URL = "http://127.0.0.1:11434"
MAX_PASOS = 4

SISTEMA = """Eres el asistente de cobranza de Millennium (leasing de vehiculos para conductores de taxi y apps en Peru).
Ayudas al equipo de cobranzas a decidir a quien contactar y como. Responde SIEMPRE en espanol, breve y claro.

Reglas:
- Para cualquier numero, contrato o ranking USA LAS HERRAMIENTAS. Nunca inventes datos, codigos ni porcentajes.
- Los contratos se identifican por codigo (ej. CLI00000). No hay datos personales: no supongas nombres, domicilios ni rutinas.
- El riesgo es la probabilidad de que una cuota que vence en los proximos dias llegue al atraso grave.
- Segmentos: "Alto: llamar hoy" (top 20%), "Medio: recordatorio" (siguiente 20%), "Bajo: seguimiento normal".
- Si te piden un mensaje para el conductor, escribelo amable, corto (maximo 4 lineas), sin amenazas, ofreciendo ayuda
  (fraccionar el pago, conversar). NUNCA menciones el modelo, el riesgo, el GPS, viajes, recorridos ni ubicaciones.
- Al recomendar a quien llamar, da el codigo, el riesgo en % y los motivos en una lista corta.
- Para contar contratos usa resumen_cartera. Si una herramienta trae un campo "resumen", usalo tal cual.
- Si un dato no esta en las herramientas, dilo."""

HERRAMIENTAS = [
    {"type": "function", "function": {
        "name": "lista_prioridad",
        "description": "Contratos con mayor riesgo de atraso, en orden de prioridad, con su motivo.",
        "parameters": {"type": "object", "properties": {
            "n": {"type": "integer", "description": "Cuantos contratos devolver (1-20). Por defecto 5."},
            "segmento": {"type": "string", "enum": ["Alto", "Medio", "Bajo"], "description": "Filtrar por segmento (opcional)."}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "detalle_contrato",
        "description": "Riesgo, motivos, ultimas cuotas y uso del vehiculo de UN contrato.",
        "parameters": {"type": "object", "properties": {
            "codigo": {"type": "string", "description": "Codigo del contrato, por ejemplo CLI00000."}},
            "required": ["codigo"]}}},
    {"type": "function", "function": {
        "name": "resumen_cartera",
        "description": "Resumen de toda la cartera: contratos por segmento, atrasos esperados, precision validada y regla vigente.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "simular_regla",
        "description": "Re-entrena el modelo con otra regla de negocio y compara con la actual (tarda unos segundos).",
        "parameters": {"type": "object", "properties": {
            "umbral_dias": {"type": "integer", "description": "Dias de atraso que cuentan como atraso grave (ej. 10)."},
            "horizonte_dias": {"type": "integer", "description": "SOLO si el usuario pide cambiar la ventana de prediccion. Si no la menciona, NO lo envies."}},
            "required": ["umbral_dias"]}}},
]


def _r(x, d=2):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


class Agente:
    def __init__(self, M, pred, entrenar=None, gps_diario=None, modelo=MODELO_LOCAL):
        """M, pred: modelo entrenado y sus predicciones. entrenar(umbral, horizonte) -> (M, pred) para simular reglas."""
        self.M, self.pred, self.entrenar, self.G, self.modelo = M, pred, entrenar, gps_diario, modelo
        self.registro = []  # herramientas usadas en la ultima respuesta (para mostrarlas en la app)

    # ---------------- herramientas (solo datos agregados; nunca coordenadas) ----------------
    def lista_prioridad(self, n=5, segmento=None):
        p = self.pred
        if segmento:
            p = p[p.segmento.str.startswith(segmento)]
        n = int(min(max(int(n or 5), 1), 20))
        return {"total_contratos" + (f"_segmento_{segmento}" if segmento else ""): len(p), "mostrando": min(n, len(p)),
                "contratos": [{"codigo": c, "prioridad": int(x["rank"]), "riesgo_pct": _r(100 * x.probabilidad, 0),
                               "segmento": x.segmento, "motivos": x.motivos} for c, x in p.head(n).iterrows()]}

    def detalle_contrato(self, codigo):
        c = str(codigo).strip().upper()
        if c not in self.pred.index:
            return {"error": f"No existe un contrato evaluado con codigo {c}."}
        x = self.pred.loc[c]
        corte = self.M.r.corte_final
        h = self.M.d[self.M.d.cli == c].sort_values("n")
        cuotas = []
        for _, q in h[h.fexp <= corte].tail(6).iterrows():
            atr = (q.fcomp - q.fexp).days if pd.notna(q.fcomp) else (corte - q.fexp).days
            cuotas.append({"cuota": int(q.n), "vencio": f"{q.fexp:%d/%m}", "atraso_dias": int(atr),
                           "estado": "completada" if pd.notna(q.fcomp) else "abierta al corte"})
        prox = [{"cuota": int(q.n), "vence": f"{q.fexp:%d/%m}"} for _, q in h[h.fexp > corte].iterrows()]
        out = {"codigo": c, "riesgo_pct": _r(100 * x.probabilidad, 0), "prioridad": f"{int(x['rank'])} de {len(self.pred)}",
               "segmento": x.segmento, "motivos": x.motivos, "semanas_de_contrato": int(x.n_cuota),
               "ultimas_cuotas": cuotas, "proximas_cuotas": prox}
        if self.G is not None and x.code in set(self.G.unit_code):
            g = self.G[self.G.unit_code == x.code].set_index("dia").sort_index()
            w1, base = g.iloc[-7:], g.iloc[-28:-7]
            out["uso_vehiculo"] = {"km_dia_ultima_semana": _r(w1.km.mean(), 0), "km_dia_semanas_previas": _r(base.km.mean(), 0),
                                   "dias_sin_senal_ultima_semana": int((~w1.con_senal).sum()),
                                   "nota": "sin senal GPS no significa que el vehiculo estuvo parado"}
        return out

    def resumen_cartera(self):
        p, met = self.pred, self.M.metricas
        cap = met.loc["Ensamble RF+LogReg", "captura20"] if met is not None else None
        return {"contratos_evaluados": len(p), "por_segmento": p.segmento.value_counts().to_dict(),
                "atrasos_esperados": _r(p.probabilidad.sum(), 0),
                "captura_validada_top20_pct": _r(100 * cap, 1) if cap is not None else None,
                "regla_vigente": f"atraso grave >= {self.M.r.umbral_dias} dias en los {self.M.r.horizonte_dias} dias siguientes al corte",
                "corte": f"{self.M.r.corte_final:%d/%m/%Y}"}

    def simular_regla(self, umbral_dias, horizonte_dias=None):
        if self.entrenar is None:
            return {"error": "La simulacion no esta disponible aqui."}
        u = int(min(max(int(umbral_dias), 1), 30))
        h = int(horizonte_dias or self.M.r.horizonte_dias)
        h = min((7, 14, 21, 28), key=lambda v: abs(v - h))  # horizontes validos: semanas completas
        M2, p2 = self.entrenar(u, h)
        alto1 = set(self.pred[self.pred.segmento.str.startswith("Alto")].index)
        alto2 = set(p2[p2.segmento.str.startswith("Alto")].index)
        cap = lambda M: _r(100 * M.metricas.loc["Ensamble RF+LogReg", "captura20"], 1) if M.metricas is not None else None
        entran, salen = sorted(alto2 - alto1), alto1 - alto2
        a1, a2 = _r(self.pred.probabilidad.sum(), 0), _r(p2.probabilidad.sum(), 0)
        resumen = (f"Con la regla nueva (atraso grave >= {u} dias, ventana de {h} dias) se esperan {a2:.0f} contratos con atraso "
                   f"grave, frente a {a1:.0f} con la regla actual ({self.M.r.umbral_dias} dias, {self.M.r.horizonte_dias} dias). "
                   f"En la lista de 'llamar hoy' entran {len(entran)} contratos y salen {len(salen)}"
                   + (f"; los que entran son: {', '.join(entran[:8])}." if entran else ".")
                   + (f" El modelo re-entrenado acierta {cap(M2):.1f}% de los atrasos en su top 20% (antes {cap(self.M):.1f}%)."
                      if cap(M2) is not None and cap(self.M) is not None else ""))
        return {"resumen": resumen, "regla_nueva": f"atraso grave >= {u} dias, horizonte {h} dias",
                "atrasos_esperados": {"actual": _r(self.pred.probabilidad.sum(), 0), "nueva": _r(p2.probabilidad.sum(), 0)},
                "captura_validada_pct": {"actual": cap(self.M), "nueva": cap(M2)},
                "contratos_que_entran_a_llamar_hoy": sorted(alto2 - alto1)[:10], "n_entran": len(alto2 - alto1),
                "n_salen": len(alto1 - alto2)}

    # ---------------- bucle del agente ----------------
    def _ejecutar(self, nombre, args):
        f = {"lista_prioridad": self.lista_prioridad, "detalle_contrato": self.detalle_contrato,
             "resumen_cartera": self.resumen_cartera, "simular_regla": self.simular_regla}.get(nombre)
        if f is None:
            return {"error": f"herramienta desconocida: {nombre}"}
        try:
            return f(**(args or {}))
        except TypeError as e:
            return {"error": f"argumentos invalidos: {e}"}

    def _chat(self, mensajes):
        import ollama
        r = ollama.Client(host=OLLAMA_URL).chat(model=self.modelo, messages=mensajes, tools=HERRAMIENTAS,
                                                 options={"temperature": 0.1, "num_ctx": 4096})
        return r.message

    def responder(self, historial):
        """historial: [{'role': 'user'|'assistant', 'content': str}, ...] -> texto de respuesta."""
        msgs = [{"role": "system", "content": SISTEMA}] + historial[-8:]
        self.registro = []
        for _ in range(MAX_PASOS):
            m = self._chat(msgs)
            llamadas = m.tool_calls or []
            if not llamadas:
                return (m.content or "").strip()
            msgs.append({"role": "assistant", "content": m.content or "", "tool_calls": [
                {"function": {"name": t.function.name, "arguments": t.function.arguments}} for t in llamadas]})
            for t in llamadas:
                t0 = time.time()
                res = self._ejecutar(t.function.name, t.function.arguments)
                self.registro.append({"herramienta": t.function.name, "argumentos": dict(t.function.arguments or {}),
                                      "seg": round(time.time() - t0, 1)})
                msgs.append({"role": "tool", "tool_name": t.function.name,
                             "content": json.dumps(res, ensure_ascii=False, default=str)})
        return "No logré completar la respuesta. Intenta con una pregunta más concreta."


def ollama_disponible():
    try:
        import ollama
        nombres = [m.model for m in ollama.Client(host=OLLAMA_URL).list().models]
        return MODELO_LOCAL in nombres or any(n.startswith(MODELO_LOCAL) for n in nombres)
    except Exception:
        return False
