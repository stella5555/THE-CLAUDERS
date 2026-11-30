"""Collections playbook helpers for the demo (v005): pure logic, no Streamlit.

Everything here reuses the pipeline: scoring (``scoring.predict`` / ``Portfolio``), reason codes and
actions (``explain``), labels (``labels``), the payment rule baseline (``models.rule_score``) and the
aggregate findings (``findings_data``). Nothing is re-implemented.

Evidence discipline (see ``Mexico lecciones para Millennium.md``, "Qué NO decir"): the contact ladder,
the offers and the messages are PROPOSALS to validate in a pilot. No effect of contact or flexibility
on delinquency is measured or assumed anywhere in this module.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from statistics import NormalDist

import numpy as np
import pandas as pd

from eval import config
from models.victor import explain, labels
from models.victor.features import GPS_PREFIX, PAY_PREFIX
from models.victor.models import rule_score

from . import findings_data, scoring

# ============================================================================ A. day 1-7 ladder
STICKY_BY_BUCKET = {label: value for label, value in findings_data.STICKY}


@dataclass(frozen=True)
class Stage:
    key: str
    label: str
    min_days: int
    max_days: int | None
    action: str
    owner: str
    contact_cost: str            # qualitative on purpose: Millennium's real contact costs are unknown
    sticky_bucket: str           # row of the stickiness table that describes this stage


LADDER = (
    Stage("auto", "Día 1-3", 1, 3, "Mensaje amable automático por WhatsApp", "Automático", "bajo", "1-3 días"),
    Stage("humano", "Día 4-6", 4, 6, "Contacto humano con oferta (el día 4 es el punto de salto)", "Gestor de cobranza",
          "medio", "4-6 días"),
    Stage("reestructura", "Día 7+", 7, None, "Reestructuración formal del cronograma", "Asesor senior", "alto",
          "7+ días"),
)
STAGE_BY_KEY = {s.key: s for s in LADDER}
NO_STAGE = "al_dia"


def stage_key(days_late) -> str:
    """Ladder stage for the oldest open installment's days late (<1 or NaN = nothing overdue)."""
    d = 0 if pd.isna(days_late) else int(days_late)
    for s in LADDER:
        if d >= s.min_days and (s.max_days is None or d <= s.max_days):
            return s.key
    return NO_STAGE


def stickiness(stage: Stage) -> float:
    return STICKY_BY_BUCKET[stage.sticky_bucket]


def ladder_frame(p: scoring.Portfolio) -> pd.DataFrame:
    """One row per contract with an overdue open installment, ordered by stage and then by model
    probability (descending) inside each stage."""
    a = p.alerts.set_index("codigo_cliente")
    out = pd.DataFrame({"codigo_cliente": a.index, "dias_atraso": p.X["pay_max_open_age"].reindex(a.index).fillna(0).to_numpy(),
                        "probabilidad": a["probabilidad"].to_numpy(), "tier": a["tier"].to_numpy(),
                        "motivo_1": a["motivo_1"].to_numpy()})
    out["etapa"] = out["dias_atraso"].map(stage_key)
    order = {s.key: i for i, s in enumerate(LADDER)}
    out = out[out["etapa"] != NO_STAGE].copy()
    out["_o"] = out["etapa"].map(order)
    return out.sort_values(["_o", "probabilidad"], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)


def expected_captured(score: np.ndarray, y: np.ndarray, n: np.ndarray | int) -> np.ndarray:
    """Expected number of positives among the top ``n`` contracts ranked by ``score``.

    Ties are broken in expectation (a partly included tie group counts proportionally), so a rule
    with many equal scores is not helped or hurt by row order."""
    df = pd.DataFrame({"s": np.asarray(score, dtype=float), "y": np.asarray(y, dtype=float)})
    g = df.groupby("s").agg(size=("y", "size"), pos=("y", "sum")).sort_index(ascending=False)
    cum_size = np.concatenate([[0.0], g["size"].cumsum().to_numpy()])
    cum_pos = np.concatenate([[0.0], g["pos"].cumsum().to_numpy()])
    return np.interp(np.asarray(n, dtype=float), cum_size, cum_pos)


@dataclass
class CaptureCurve:
    curve: pd.DataFrame          # n, modelo, regla, azar (expected positives captured in the top n)
    as_of: pd.Timestamp
    n_contracts: int
    n_positive: int


def capture_curve(p: scoring.Portfolio, as_of=None) -> CaptureCurve:
    """Backtest on the portfolio itself (FICTITIOUS in the demo): re-score at a past date whose labels
    are fully known, then compare how many real delinquencies the top-N captures under the model
    ranking vs the payment-rule baseline vs random. The bundle was never fitted on these contracts."""
    b = p.bundle
    horizon = b.delay_days + b.horizon_days
    as_of = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp(config.FINAL_CUTOFF) - pd.Timedelta(days=horizon)
    with scoring.business_rules(b.delay_days, b.horizon_days):
        y = labels.contract_labels(p.cuotas, as_of)
        X, prob = scoring.predict(p.cuotas, p.gps, b, as_of)
    y = y.astype(int)
    X, prob = X.loc[y.index], prob.loc[y.index]
    n = np.arange(0, len(y) + 1)
    curve = pd.DataFrame({
        "n": n,
        "modelo": expected_captured(prob.to_numpy(), y.to_numpy(), n),
        "regla": expected_captured(rule_score(X), y.to_numpy(), n),
        "azar": n * (y.sum() / max(len(y), 1)),
    })
    return CaptureCurve(curve=curve, as_of=as_of, n_contracts=len(y), n_positive=int(y.sum()))


def real_top20() -> dict[str, tuple[int, int, float]]:
    """Real aggregate backtest (RESULTS.md) at the top 20%: (captured, positives, recall)."""
    rows = {name: (cap, pos, rec) for name, cap, pos, rec, *_ in findings_data.POOLED}
    return {"modelo": rows["Pagos, LightGBM (entregado)"], "regla": rows["Regla de pagos (eval/README)"]}


def conservative_top20() -> dict[str, tuple[int, int, float]]:
    """Headline backtest at the top 20%: folds 2026-10-04 and 2026-10-11 only (RESULTS.md per-fold table).

    Conservative on purpose: the 2026-10-18 fold is the most favourable one, so the pooled figure is secondary."""
    model, rule = (83 + 89, 142 + 147), (59 + 57, 142 + 147)
    return {"modelo": (model[0], model[1], round(model[0] / model[1], 3)),
            "regla": (rule[0], rule[1], round(rule[0] / rule[1], 3))}


def contact_list(p: scoring.Portfolio, n: int) -> pd.DataFrame:
    """Who to contact this week with capacity ``n``: top-n by model probability."""
    a = p.alerts.head(int(n))
    days = p.X["pay_max_open_age"].reindex(a["codigo_cliente"]).fillna(0).to_numpy()
    return pd.DataFrame({"Contrato": a["codigo_cliente"].to_numpy(), "Prob. (%)": (a["probabilidad"] * 100).round(1).to_numpy(),
                         "Nivel": a["tier"].to_numpy(), "Días de atraso": days.astype(int),
                         "Tramo": [STAGE_BY_KEY[k].label if k in STAGE_BY_KEY else "Al día" for k in map(stage_key, days)]})


# ============================================================================ B. reason -> action
# One entry per reason family of ``explain.ACTIONS`` (a test keeps the two in sync). Only the
# observable signal behind each family is used; causes the data cannot see live in UNOBSERVED_CAUSES.
FAMILY_PLAY = {
    "open_arrears": ("Gestor humano", "Pagar hoy o fijar fecha concreta; desde 7 días, reestructuración formal"),
    "chronic_delay": ("Asesor senior", "Reestructurar el cronograma (fecha de pago o fraccionamiento acordado)"),
    "worsening": ("Gestor humano", "Llamada preventiva antes del vencimiento; evaluar pausa corta si el cliente lo pide"),
    "split_partial": ("Gestor humano", "Cerrar el plan parcial vigente y formalizar el fraccionamiento"),
    "no_advance": ("Automático", "Recordatorio por WhatsApp unos días antes del vencimiento"),
    "timing": ("Automático", "Recordatorio por WhatsApp el día previo"),
    "history_short": ("Automático", "Mensaje de bienvenida al calendario de pagos"),
    "gps_usage": ("Gestor humano", "Contexto, no puntaje: conversar para entender la caída de uso; la caída es simultánea al atraso, no lo anticipa"),
    "gps_signal": ("Soporte técnico", "Contexto, no puntaje: confirmar primero el estado del equipo GPS; si el vehículo sigue sin reportar, escalar a revisión humana"),
    "gps_night": ("Gestor humano", "Contexto comercial, sin acción coercitiva"),
    "gps_style": ("Gestor humano", "Contexto comercial, sin acción coercitiva"),
    "gps_device": ("Soporte técnico", "Contexto, no puntaje: revisión técnica del equipo"),
    "gps_schedule": ("Gestor humano", "Contexto: llamada preventiva para conocer su disponibilidad de pago"),
    "other": ("Gestor humano", "Llamada preventiva"),
}

# Causes the data CANNOT observe: they are questions for the agent, never model outputs.
UNOBSERVED_CAUSES = (
    {"causa": "Semana floja de ingresos o de actividad",
     "preguntar": "¿Cómo le fue con el trabajo e ingresos estas semanas?",
     "si_se_confirma": "Evaluar pausa corta o cuota reducida",
     "precedente": "Moove MX: 4 semanas al año sin renta [V]; Galgo: 10-30% menos de cuota según actividad [V]"},
    {"causa": "Pérdida de la plataforma o desactivación",
     "preguntar": "¿Sigue trabajando con la plataforma? ¿Pudo ingresar esta semana?",
     "si_se_confirma": "Pasar a pago directo (efectivo con referencia o WhatsApp) y orientar a otra plataforma",
     "precedente": "Galgo, T&C cláusula 9: pago por canal alterno si hay desactivación [V]"},
    {"causa": "Siniestro o avería del vehículo (choque de costos)",
     "preguntar": "¿El vehículo tuvo algún problema o estuvo detenido?",
     "si_se_confirma": "Consultar con operaciones auto sustituto o plan de mantenimiento, si existe",
     "precedente": "Vemo Impulso: auto sustituto en siniestro/falla [V]"},
    {"causa": "Otro motivo o sin respuesta",
     "preguntar": "¿Hay algo más que le esté dificultando el pago?",
     "si_se_confirma": "Registrar la respuesta y derivar a asesor senior para reestructurar",
     "precedente": "Práctica estándar: atraso crónico o sin respuesta pasa a reestructura"},
)
UNOBSERVED_NOTE = ("El modelo no observa estas causas y no las infiere. Se preguntan en el contacto y se "
                   "registran: hoy no existe ese dato.")


def reason_actions(p: scoring.Portfolio, code: str) -> pd.DataFrame:
    """Reason -> action table for one contract, from the contract's own reason codes."""
    al = p.alert(code)
    texts = [al[k] for k in ("motivo_1", "motivo_2", "motivo_3") if str(al[k]).strip()]
    fams = list(p.long.loc[p.long["codigo_cliente"] == code, "familia"])      # same order as the reasons
    rows = []
    for text, fam in zip(texts, fams):
        who, nxt = FAMILY_PLAY[fam]
        gps = text.startswith("Contexto GPS")
        rows.append({"Motivo": text.replace("Contexto GPS: ", ""),
                     "Origen": "Contexto GPS (fuera del puntaje)" if gps else "Puntaje (historial de pagos)",
                     "Familia": explain.FAMILY_ES.get(fam, fam), "Acción base": explain.ACTIONS[fam],
                     "Siguiente paso": nxt, "Responsable": who})
    return pd.DataFrame(rows, columns=["Motivo", "Origen", "Familia", "Acción base", "Siguiente paso", "Responsable"])


# ============================================================================ C. flexible-offer break-even
@dataclass(frozen=True)
class BreakEven:
    offer_cost: float            # S * d * w
    delta_pp: float              # absolute probability reduction needed (fraction, 0.117 = 11.7 pp)
    relative: float | None       # delta / p (None when p == 0)
    feasible: bool               # delta <= p: even removing all the risk must cover the offer


def break_even(weekly_fee: float, discount_pct: float, weeks: int, delay_cost: float, p: float) -> BreakEven:
    """Break-even reduction in the probability of delinquency for the offer to pay for itself.

    The offer gives ``discount_pct`` off the weekly fee for ``weeks`` weeks, so it costs
    ``C = S * d * w``. A delinquency costs ``L``. Without the offer the expected loss is ``p * L``; with
    it, ``(p - delta) * L``. It pays for itself when ``delta * L >= C``  =>  ``delta* = C / L``.
    No effect size is assumed: whether the offer achieves ``delta*`` is what the pilot must measure."""
    if weekly_fee < 0 or weeks < 0 or not 0 <= discount_pct <= 100:
        raise ValueError("weekly_fee, weeks must be >= 0 and discount_pct in [0, 100]")
    if delay_cost <= 0:
        raise ValueError("delay_cost must be > 0")
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    cost = weekly_fee * (discount_pct / 100.0) * weeks
    delta = cost / delay_cost
    return BreakEven(offer_cost=cost, delta_pp=delta, relative=(delta / p) if p > 0 else None, feasible=delta <= p)


def break_even_by_tier(p: scoring.Portfolio, weekly_fee: float, discount_pct: float, weeks: int,
                       delay_cost: float) -> pd.DataFrame:
    """Per tier: how many contracts could cover the offer at all, and the median relative reduction needed."""
    rows = []
    for tier in ("alto", "medio", "bajo"):
        probs = p.alerts.loc[p.alerts["tier"] == tier, "probabilidad"]
        res = [break_even(weekly_fee, discount_pct, weeks, delay_cost, float(x)) for x in probs]
        rel = [r.relative for r in res if r.relative is not None and r.feasible]
        rows.append({"Nivel": tier, "Contratos": len(probs),
                     "Prob. mediana (%)": round(float(probs.median()) * 100, 1) if len(probs) else np.nan,
                     "Pueden cubrir la oferta": sum(r.feasible for r in res),
                     "Reducción relativa mediana necesaria (%)": round(float(np.median(rel)) * 100, 0) if rel else np.nan})
    return pd.DataFrame(rows)


# ============================================================================ D. WhatsApp templates
@dataclass(frozen=True)
class TemplateContext:
    nombre: str = "[Nombre]"
    asesor: str = "[Nombre del asesor]"
    financiera: str = "[Nombre de la financiera]"
    contrato: str = "[contrato]"
    dias_atraso: int | None = None
    vencimiento: date | None = None
    oferta_pct: float | None = None
    oferta_semanas: int | None = None
    canal: str = "[canal de contacto]"


LEY_NOTE = "Tratamos sus datos según la Ley 29733; puede ejercer sus derechos en {canal}."
TEMPLATE_KEYS = ("dia_1_3", "dia_4", "oferta")
TEMPLATE_TITLES = {"dia_1_3": "Día 1-3: recordatorio automático", "dia_4": "Día 4: contacto humano",
                   "oferta": "Oferta de ayuda (con aprobación)"}
TEMPLATE_RULE = {"dia_1_3": "1-3 días de atraso en la cuota abierta más antigua",
                 "dia_4": "4-6 días de atraso en la cuota abierta más antigua",
                 "oferta": "7+ días de atraso, o cuando el gestor ya tiene una oferta aprobada"}
# words a message must never contain: threats, sanctions, credit-bureau reports, repossession, GPS
FORBIDDEN_WORDS = ("sanci", "embarg", "bloque", "central", "demand", "judicial", "multa", "penal", "deuda",
                   "recuper", "legal", "inmediatamente", "último aviso", "ubicaci", "gps")


def template_key_for(days_late) -> str | None:
    """Selection rule (same buckets as the ladder). None = nothing overdue, no message needed."""
    s = stage_key(days_late)
    return {"auto": "dia_1_3", "humano": "dia_4", "reestructura": "oferta"}.get(s)


def _offer_text(c: TemplateContext) -> str:
    if c.oferta_pct and c.oferta_semanas:
        return f"una cuota {c.oferta_pct:g}% menor durante {c.oferta_semanas} semanas"
    return "[oferta aprobada: pausa corta o cuota ajustada]"


def render_template(key: str, c: TemplateContext | None = None) -> str:
    c = c or TemplateContext()
    venc = f" (venció el {c.vencimiento:%d/%m})" if c.vencimiento else ""
    dias = f"{c.dias_atraso} días" if c.dias_atraso else "unos días"
    options = ("1) Pagar ahora\n2) Pausar o ajustar la fecha de pago\n3) Hablar con un asesor")
    ley = LEY_NOTE.format(canal=c.canal)
    if key == "dia_1_3":
        body = (f"Hola {c.nombre}, le escribe {c.financiera} (mensaje automático). Su cuota del contrato "
                f"{c.contrato}{venc} aún no aparece pagada. Si ya pagó, gracias, ignore este mensaje.\n"
                f"¿Qué prefiere?\n{options}\nResponda con el número.")
    elif key == "dia_4":
        body = (f"Hola {c.nombre}, soy {c.asesor} de {c.financiera}. Quería saber cómo está y ayudarle con la cuota "
                f"del contrato {c.contrato}, pendiente hace {dias}. A veces hay semanas difíciles y podemos "
                f"buscar una salida juntos.\n{options}\n¿Cuál le acomoda?")
    elif key == "oferta":
        body = (f"Hola {c.nombre}, soy {c.asesor} de {c.financiera}. Para el contrato {c.contrato} podemos ofrecerle "
                f"{_offer_text(c)}, sujeta a aprobación del equipo y sin letra chica.\n"
                f"Usted decide:\n{options}")
    else:
        raise KeyError(key)
    return f"{body}\n{ley}"


def context_for_contract(p: scoring.Portfolio, code: str, oferta_pct: float | None = None,
                         oferta_semanas: int | None = None) -> TemplateContext:
    """Fill the template with what is known about one contract: code, days late, due date of its oldest
    open installment. Names and amounts are not in the data, so they stay as placeholders."""
    days = p.X.loc[code, "pay_max_open_age"] if code in p.X.index else np.nan
    c = p.cuotas[p.cuotas["client_code"] == code]
    open_ = c[(c["due_date"] <= p.cutoff) & ~(c["completed_date"].notna() & (c["completed_date"] <= p.cutoff))]
    venc = open_["due_date"].min().date() if len(open_) else None
    return TemplateContext(contrato=code, dias_atraso=None if pd.isna(days) else int(days), vencimiento=venc,
                           oferta_pct=oferta_pct, oferta_semanas=oferta_semanas)


# ============================================================================ E. rising-risk watchlist
def previous_week(p: scoring.Portfolio, days: int = 7) -> tuple[pd.DataFrame, pd.Series]:
    """Re-score the same contracts ``days`` earlier through the same pipeline and model."""
    return scoring.predict(p.cuotas, p.gps, p.bundle, p.cutoff - pd.Timedelta(days=days))


def watchlist_frame(p: scoring.Portfolio, prev_X: pd.DataFrame, prev_prob: pd.Series) -> pd.DataFrame:
    """Contracts ordered by how much their probability rose versus the previous week."""
    prev_tier = explain.tiers(prev_prob, p.top_frac)
    now = p.alerts.set_index("codigo_cliente")
    codes = now.index
    d_prev = prev_X["pay_max_open_age"].reindex(codes).fillna(0)
    d_now = p.X["pay_max_open_age"].reindex(codes).fillna(0)
    out = pd.DataFrame({
        "Contrato": codes,
        "Prob. antes (%)": (prev_prob.reindex(codes) * 100).round(1).to_numpy(),
        "Prob. ahora (%)": (now["probabilidad"] * 100).round(1).to_numpy(),
        "Cambio (pp)": ((now["probabilidad"] - prev_prob.reindex(codes)) * 100).round(1).to_numpy(),
        "Nivel antes": prev_tier.reindex(codes).to_numpy(), "Nivel ahora": now["tier"].to_numpy(),
        "Tramo antes": [STAGE_BY_KEY[k].label if k in STAGE_BY_KEY else "Al día" for k in d_prev.map(stage_key)],
        "Tramo ahora": [STAGE_BY_KEY[k].label if k in STAGE_BY_KEY else "Al día" for k in d_now.map(stage_key)],
        "Motivo 1": now["motivo_1"].to_numpy(),
    })
    out["Sube de nivel"] = out["Nivel antes"].map({"bajo": 0, "medio": 1, "alto": 2}) < out["Nivel ahora"].map(
        {"bajo": 0, "medio": 1, "alto": 2})
    return out.sort_values("Cambio (pp)", ascending=False).reset_index(drop=True)


# ============================================================================ F. fairness guardrail
# feature-name tokens (split on "_") that would reveal a protected attribute or a direct proxy of one.
# Token match, not substring: "late" or "longest" must not trip "lat" or "lon". ("age" is deliberately
# absent: ``pay_max_open_age`` is the age of an open installment, not of a person.)
PROTECTED_TOKENS = frozenset({
    "nacionalidad", "nationality", "country", "pais", "país", "migrante", "migrant", "origen", "origin",
    "birth", "nacimiento", "dob", "edad", "sexo", "sex", "gender", "genero", "género", "nombre", "name",
    "dni", "passport", "pasaporte", "document", "address", "direccion", "dirección", "distrito", "district",
    "zona", "ciudad", "city", "lat", "lon", "lng", "latitude", "longitude", "coord", "coords"})


def protected_hits(columns: list[str]) -> list[str]:
    return [c for c in columns if PROTECTED_TOKENS & set(c.lower().split("_"))]


@dataclass
class FairnessAudit:
    n_features: int
    n_payment: int
    n_gps: int
    flagged: list[str]
    shipped: list[str]


def fairness_audit(columns: list[str], shipped: list[str] | None = None) -> FairnessAudit:
    cols = list(columns)
    return FairnessAudit(n_features=len(cols), n_payment=sum(c.startswith(PAY_PREFIX) for c in cols),
                         n_gps=sum(c.startswith(GPS_PREFIX) for c in cols),
                         flagged=protected_hits(cols),
                         shipped=list(shipped if shipped is not None else cols))


SEGMENT_PLACEHOLDER = pd.DataFrame({
    "Segmento (solo para auditar, fuera del modelo)": ["Nacionalidad", "Ciudad / zona", "Antigüedad del contrato"],
    "Contratos": ["pendiente"] * 3, "% marcados ALTO": ["pendiente"] * 3, "recall@20%": ["pendiente"] * 3,
    "Falsos positivos (%)": ["pendiente"] * 3, "IC 95%": ["pendiente"] * 3})


# ============================================================================ G. pilot design
@dataclass(frozen=True)
class PilotSize:
    n_per_arm: int
    n_total: int
    p_control: float
    p_treatment: float


def sample_size_two_proportions(p_control: float, mde_pp: float, alpha: float = 0.05, power: float = 0.80) -> PilotSize:
    """Contracts per arm to detect a drop of ``mde_pp`` (fraction) from ``p_control`` with a two-sided test."""
    p1, p2 = p_control, p_control - mde_pp
    if not (0 < p2 < p1 < 1):
        raise ValueError("need 0 < p_control - mde < p_control < 1")
    z_a, z_b = NormalDist().inv_cdf(1 - alpha / 2), NormalDist().inv_cdf(power)
    pbar = (p1 + p2) / 2
    n = (z_a * math.sqrt(2 * pbar * (1 - pbar)) + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p1 - p2) ** 2
    n = math.ceil(n)
    return PilotSize(n_per_arm=n, n_total=2 * n, p_control=p1, p_treatment=p2)


PILOT_CARD = {
    "Pregunta": "¿Un contacto humano con oferta el día 4 reduce la mora de 7+ días frente a solo el mensaje automático?",
    "Unidad y asignación": "Contrato que llega al día 4 de atraso; aleatorización 50/50, estratificada por nivel de riesgo.",
    "Grupo de contacto": "Contacto humano con oferta el día 4 (más el mensaje automático).",
    "Grupo de control": "Solo el mensaje automático del día 1-3. Nadie queda sin ayuda: quien pida un asesor lo recibe.",
    "Duración": "8 semanas.",
    "Métrica principal": "Tasa de mora de 7+ días: proporción de contratos cuya cuota siguiente llega a 7+ días de atraso.",
    "Métricas secundarias": "Cuotas cobradas, aceptación de la oferta, costo de contacto por contrato, reclamos.",
    "Registro necesario": "Hoy no hay contactos registrados: sin ese registro no se puede medir impacto.",
}
