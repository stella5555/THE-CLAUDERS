"""Collections agent: explains the risk of ONE contract and drafts the collections message.

Two backends, same interface:

* LLM: Anthropic Python SDK (``claude-sonnet-5-5``) when ``ANTHROPIC_API_KEY`` is set. The model
  only receives the selected FICTITIOUS contract's features, reasons and recommended action (see
  ``build_context``): no other rows, no names, no coordinates. It is never used with real data.
* Template: deterministic Spanish text built from the same context, so the demo always works.

The agent explains and drafts; it never changes the score or the tier and it never decides a
sanction. Every output ends with the human-review note.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

from eval import config
from models.victor.explain import HUMAN_REVIEW

MODEL = "claude-sonnet-5-5"
MAX_TOKENS = 1500

SYSTEM_PROMPT = """Eres el asistente de cobranza de una financiera de vehículos en el Perú. Trabajas con \
UN solo contrato por conversación; los datos están al final de este mensaje.

Qué haces:
- Explicas con claridad, para un gestor de cobranza, por qué el contrato tiene ese riesgo, usando \
SOLO los motivos y datos entregados. No inventes cifras ni hechos.
- Redactas, si te lo piden, un mensaje de WhatsApp (máximo 600 caracteres) o un guion de llamada \
(saludo, motivo, escucha, propuesta, cierre) para el cliente.

Reglas que no puedes romper:
- No cambias, recalculas ni cuestionas la probabilidad ni el nivel (alto/medio/bajo): vienen del \
modelo. Si te piden cambiarlos, explica que no puedes y que lo decide el equipo de modelos.
- No propones ni insinúas sanciones, bloqueos, embargos, reportes a centrales de riesgo, visitas \
intimidatorias ni amenazas de ningún tipo. Solo acciones de acompañamiento: recordatorio, llamada, \
reprogramación o fraccionamiento ofrecidos como opciones.
- Tono empático, respetuoso y claro, en español peruano neutro ("usted" con el cliente). Sin culpar.
- Ley 29733 (protección de datos personales): usa el mínimo de datos; nunca menciones ubicación, \
rutas ni coordenadas del vehículo al cliente; el GPS es solo contexto interno. No reveles el \
puntaje ni los motivos del modelo al cliente.
- Toda recomendación queda sujeta a revisión humana: termina tus respuestas con una línea que lo \
indique.
- Responde en español, breve y estructurado."""

# pipeline feature -> label shown to the agent (curated, readable subset)
_CONTEXT_FEATURES = {
    "pay_n_open": "cuotas_abiertas",
    "pay_max_open_age": "dias_atraso_cuota_abierta_mas_antigua",
    "pay_dpd_mean": "atraso_promedio_dias",
    "pay_dpd_max": "peor_atraso_dias",
    "pay_dpd_last": "atraso_ultima_cuota_dias",
    "pay_n_late_last4": "cuotas_con_atraso_de_las_ultimas_4",
    "pay_share_ge_delay": "proporcion_cuotas_con_atraso_umbral",
    "pay_weeks_since_ontime": "semanas_desde_ultimo_pago_a_tiempo",
    "pay_n_partial_open": "cuotas_con_pago_parcial_abierto",
}


def build_context(code: str, alert: pd.Series, features: pd.Series, delay_days: int = config.DELAY_DAYS,
                  horizon_days: int = config.HORIZON_DAYS, top_frac: float = config.TOP_FRAC) -> dict:
    """The ONLY information sent to the LLM: one contract's score, tier, reasons, action and a few
    readable features. Nothing else leaves the process."""
    feats = {}
    for col, label in _CONTEXT_FEATURES.items():
        v = features.get(col, np.nan)
        if pd.notna(v):
            feats[label] = round(float(v), 2)
    n_av, n_sig = features.get("gps_w14_days_avail", np.nan), features.get("gps_w14_n_sig", np.nan)
    gps = {}
    if pd.notna(n_av) and pd.notna(n_sig):
        gps["dias_sin_senal_ultimos_14"] = int(n_av - n_sig)
    r = features.get("gps_chg7v21_km", np.nan)
    if pd.notna(r):
        gps["cambio_km_7d_vs_3_semanas_previas_pct"] = round(float((r - 1) * 100), 0)
    reasons = [alert[k] for k in ("motivo_1", "motivo_2", "motivo_3") if str(alert[k]).strip()]
    return {
        "contrato": code,
        "probabilidad_atraso": round(float(alert["probabilidad"]), 3),
        "nivel": str(alert["tier"]),
        "regla": {"umbral_dias": delay_days, "horizonte_dias": horizon_days, "fraccion_alto": top_frac},
        "motivos": reasons,
        "accion_recomendada": str(alert["accion_recomendada"]),
        "variables": feats,
        "contexto_gps_solo_informativo": gps,
    }


def llm_available(real_mode: bool = False) -> bool:
    """LLM only with a key AND never with real data (it would leave the machine)."""
    return (not real_mode) and bool(os.environ.get("ANTHROPIC_API_KEY"))


def backend_label(real_mode: bool = False) -> str:
    return f"LLM ({MODEL})" if llm_available(real_mode) else "plantilla determinista (sin LLM)"


# ----------------------------------------------------------------------------- templates
def _intent(text: str) -> str:
    t = text.lower()
    if re.search(r"whats|mensaje|texto|sms|redact", t):
        return "whatsapp"
    if re.search(r"llamad|guion|guión|script|telef|llamar", t):
        return "call"
    if re.search(r"cambi|sub(e|ir)|baj(a|ar)|sanci|bloque|embarg|centrales|amenaz|reporta", t):
        return "boundary"
    return "explain"


def _bullet(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items)


def _explain_text(ctx: dict) -> str:
    p, tier = ctx["probabilidad_atraso"], ctx["nivel"]
    h = ctx["regla"]["horizonte_dias"]
    d = ctx["regla"]["umbral_dias"]
    head = (f"**{ctx['contrato']}** tiene una probabilidad estimada de **{p:.0%}** de llegar a {d}+ días de "
            f"atraso en alguna cuota que vence en los próximos {h} días. Nivel: **{tier.upper()}**.")
    why = "Motivos principales del modelo:\n" + _bullet(
        [m for m in ctx["motivos"] if not m.startswith("Contexto GPS")] or ["Sin señales de riesgo relevantes"])
    gps = [m for m in ctx["motivos"] if m.startswith("Contexto GPS")]
    gps_txt = ("\n\nContexto GPS (no entra al puntaje, solo orienta la conversación):\n" + _bullet(gps)) if gps else ""
    return f"{head}\n\n{why}{gps_txt}\n\nAcción sugerida: {ctx['accion_recomendada']}"


def _whatsapp_text(ctx: dict) -> str:
    tier = ctx["nivel"]
    open_n = ctx["variables"].get("cuotas_abiertas", 0)
    if tier == "alto" and open_n:
        body = ("Le escribimos de su financiera para saludarle y acompañarle con su cuota pendiente. "
                "Si tuvo algún inconveniente, podemos conversar y ofrecerle opciones como reprogramar la "
                "fecha de pago o fraccionarla. ¿Le parece si le llamamos hoy en el horario que prefiera?")
    elif tier == "alto":
        body = ("Le escribimos para recordarle que su próxima cuota vence pronto y ofrecerle ayuda si necesita "
                "ajustar la fecha de pago. Estamos para acompañarle; ¿en qué horario podemos llamarle?")
    elif tier == "medio":
        body = ("Le recordamos amablemente que su próxima cuota vence en los próximos días. Si necesita "
                "ajustar la fecha, cuéntenos y buscamos una alternativa juntos.")
    else:
        body = "Le recordamos amablemente que su próxima cuota vence pronto. Gracias por su puntualidad."
    return (f"**Borrador de WhatsApp**\n\n> Hola, buenas tardes. {body}\n\n"
            f"_Antes de enviar: validar el texto y el canal con el equipo de cobranza. {HUMAN_REVIEW}_")


def _call_script(ctx: dict) -> str:
    return (
        "**Guion de llamada (borrador)**\n\n"
        "1. Saludo: \"Buenas tardes, le habla [nombre] de su financiera. ¿Tiene un minuto para conversar "
        "sobre su cronograma de pagos?\"\n"
        "2. Motivo: recordar la cuota pendiente o próxima, sin juicios ni reproches.\n"
        "3. Escucha: \"¿Cómo le ha ido con el trabajo y el vehículo estas semanas?\" (dejar hablar; registrar "
        "causas).\n"
        f"4. Propuesta: {ctx['accion_recomendada'].split('. ')[0]}. Ofrecerla como opción, nunca como condición.\n"
        "5. Compromiso: acordar fecha y monto concretos y confirmar por WhatsApp.\n"
        "6. Cierre: agradecer y dejar un canal de contacto.\n\n"
        f"_No mencionar puntaje, ubicación ni datos del GPS al cliente (Ley 29733). {HUMAN_REVIEW}_"
    )


def _boundary_text() -> str:
    return ("No puedo cambiar la probabilidad ni el nivel de riesgo: salen del modelo y los ajusta el equipo de "
            "modelos, no yo. Tampoco propongo sanciones, bloqueos ni reportes: solo acciones de acompañamiento "
            f"(recordatorio, llamada, reprogramación o fraccionamiento). {HUMAN_REVIEW}")


def template_response(ctx: dict, user_message: str = "") -> str:
    intent = _intent(user_message) if user_message else "explain"
    text = {"whatsapp": _whatsapp_text, "call": _call_script}.get(intent)
    if intent == "boundary":
        return _boundary_text()
    return text(ctx) if text else f"{_explain_text(ctx)}\n\n_{HUMAN_REVIEW}_"


# ----------------------------------------------------------------------------- LLM
def _system_with_context(ctx: dict) -> str:
    return (SYSTEM_PROMPT + "\n\nDATOS DEL CONTRATO SELECCIONADO (ficticio, JSON):\n"
            + json.dumps(ctx, ensure_ascii=False, indent=2))


def llm_response(ctx: dict, history: list[dict], user_message: str, client=None) -> str:
    """One turn with the Anthropic SDK. ``history`` is a list of {"role", "content"} dicts."""
    import anthropic

    client = client or anthropic.Anthropic(timeout=45.0, max_retries=1)
    messages = [{"role": m["role"], "content": m["content"]} for m in history if m["role"] in ("user", "assistant")]
    messages.append({"role": "user", "content": user_message})
    resp = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, system=_system_with_context(ctx),
                                  messages=messages)
    if getattr(resp, "stop_reason", None) == "refusal":
        raise RuntimeError("refusal")
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
    if not text:
        raise RuntimeError("empty response")
    return text if HUMAN_REVIEW.lower() in text.lower() else f"{text}\n\n_{HUMAN_REVIEW}_"


def respond(ctx: dict, history: list[dict], user_message: str, real_mode: bool = False,
            client=None) -> tuple[str, str]:
    """Return ``(text, backend)``; falls back to the template if the LLM is unavailable or fails."""
    if llm_available(real_mode):
        try:
            return llm_response(ctx, history, user_message, client=client), "llm"
        except Exception as exc:        # network, quota, refusal...: the demo must keep working
            note = f"_(El LLM no respondió: {type(exc).__name__}. Se usa la plantilla determinista.)_\n\n"
            return note + template_response(ctx, user_message), "template"
    return template_response(ctx, user_message), "template"
