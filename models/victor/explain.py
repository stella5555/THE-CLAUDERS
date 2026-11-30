"""SHAP drivers -> plain-Spanish reason codes -> recommended collections action.

Reasons are generated from the model's own top positive SHAP contributions (TreeExplainer),
deduplicated by reason family so three variants of the same signal do not fill the list.
Actions are recommendations only: no sanction is applied without human review.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from eval import config

DOW_ES = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
HUMAN_REVIEW = "Recomendación sujeta a revisión humana."


# ------------------------------------------------------------------------- SHAP
def mean_shap(models, X: pd.DataFrame) -> np.ndarray:
    """Average TreeExplainer SHAP values (log-odds) of the seed ensemble, shape (n, p)."""
    import shap

    vals = []
    for m in models:
        sv = shap.TreeExplainer(m).shap_values(X)
        if isinstance(sv, list):          # older shap: one array per class
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:                  # (n, p, classes)
            sv = sv[:, :, 1]
        vals.append(sv)
    return np.mean(vals, axis=0)


# ------------------------------------------------------------------------- reasons
def _n(v, nd=0):
    return f"{v:.{nd}f}"


def _days(v) -> str:
    """'1 día' / 'N días' (Spanish plural)."""
    n = int(round(float(v)))
    return f"{n} día" if n == 1 else f"{n} días"


def _family_and_text(feat: str, v: float, row: pd.Series) -> tuple[str, str]:
    """Return (family, Spanish text) for a feature value of one contract."""
    d = config.DELAY_DAYS
    f = re.sub(r"^(pay_|gps_)", "", feat)
    w = re.match(r"w(\d+)_(.*)", f)
    win, base = (int(w.group(1)), w.group(2)) if w else (None, f)
    nan = pd.isna(v)

    # ---- payments
    if f in ("max_open_age", "sum_open_age", "n_open_late", "n_open"):
        n_open = int(row.get("pay_n_open", 0) or 0)
        age = row.get("pay_max_open_age", 0) or 0
        if n_open >= 2:
            return "open_arrears", f"Arrastra {n_open} cuotas abiertas (la más antigua con {_days(age)} de atraso)"
        return "open_arrears", f"Tiene una cuota abierta con {_days(age)} de atraso"
    if f == "n_open_ge_delay":
        return "open_arrears", f"{_n(v)} cuota(s) abiertas con {d}+ días de atraso"
    if f == "n_settled":
        return "open_arrears", f"Solo {_n(v)} de {_n(row.get('pay_n_hist', np.nan))} cuotas del historial están pagadas"
    if f in ("n_ge_delay_last4",):
        return "chronic_delay", f"{_n(v)} de sus últimas 4 cuotas con atraso de {d}+ días"
    if f == "share_ge_delay":
        return "chronic_delay", f"{v:.0%} de sus cuotas llegaron a {d}+ días de atraso"
    if f in ("share_ge1", "n_late_last4"):
        if f == "n_late_last4":
            return "chronic_delay", f"{_n(v)} de sus últimas 4 cuotas se pagaron con atraso"
        return "chronic_delay", f"{v:.0%} de sus cuotas se pagan con atraso"
    if f == "settled_ontime_share":
        return "chronic_delay", f"Solo {v:.0%} de sus cuotas se pagaron a tiempo"
    if f == "weeks_since_ontime":
        if nan:
            return "chronic_delay", "Ninguna cuota pagada a tiempo en su historial"
        return "chronic_delay", f"Hace {_n(v, 1)} semanas que no paga una cuota a tiempo"
    if f in ("dpd_mean", "settled_late_mean", "dpd_mean_last3"):
        return "chronic_delay", f"Atraso promedio de {_n(v, 1)} días en sus cuotas"
    if f in ("d2fp_mean", "d2fp_max", "d2fp_last"):
        return "chronic_delay", f"Suele iniciar el pago {_days(v)} después del vencimiento"
    if f in ("dpd_max", "settled_late_max"):
        return "chronic_delay", f"Su peor atraso fue de {_days(v)}"
    if f == "dpd_std":
        return "chronic_delay", f"Pagos muy irregulares (variación de {_n(v, 1)} días entre cuotas)"
    if f in ("dpd_last", "settled_late_last"):
        return "worsening", f"Su última cuota tuvo {_days(v)} de atraso"
    if f in ("dpd_diff_last2", "dpd_last_minus_mean"):
        return "worsening", f"Su atraso reciente empeoró ({v:+.1f} días frente a su patrón)"
    if f in ("n_partial_open",):
        return "split_partial", f"{_n(v)} cuota(s) con pago parcial sin completar"
    if f == "n_split_done":
        return "split_partial", f"Pagó {_n(v)} cuota(s) en partes (fraccionadas)"
    if f == "n_refin_asof":
        return "split_partial", "Tuvo una cuota refinanciada recientemente"
    if f in ("adv_started", "adv_done"):
        return "no_advance", "No ha adelantado el pago de las próximas cuotas"
    if f == "due_dow":
        dow = DOW_ES[int(v)] if not nan else "?"
        return "timing", f"Su vencimiento semanal cae en {dow}"
    if f in ("tenure_days", "n_hist"):
        return "history_short", "Historial de pagos corto"
    if f == "n_window_inst":
        return "timing", "Número de cuotas por vencer en el periodo"

    # ---- GPS
    if f.startswith("chg"):
        what = {"km": "recorrido (km)", "drive_h": "horas de conducción", "active_h": "horas activas",
                "trips": "viajes por día", "worked_share": "días trabajados", "idle_h": "horas en ralentí"}
        key = f.split("_", 1)[1]
        label = what.get(key, "uso")
        if f.startswith("chg3v28"):
            ref = "3 días vs sus últimos 28"
        elif f.startswith("chg14v14"):
            ref = "14 días vs los 14 previos"
        else:
            ref = "7 días vs las 3 semanas previas"
        if nan:
            return "gps_usage", f"Cambio en {label} no medible"
        pct = (v - 1) * 100
        if pct <= -5:
            return "gps_usage", f"Uso del vehículo cayó {abs(pct):.0f}% ({label}, últimos {ref})"
        return "gps_usage", f"Cambio de {pct:+.0f}% en {label} (últimos {ref})"
    if base in ("nosig_share", "n_sig", "days_avail") or f in (
            "longest_nosig_run", "days_since_signal", "avail_any", "gaps_30m"):
        win = win or 14
        n_av = row.get(f"gps_w{win}_days_avail", np.nan)
        n_sig = row.get(f"gps_w{win}_n_sig", np.nan)
        if not pd.isna(n_av) and not pd.isna(n_sig):
            return "gps_signal", f"Sin señal GPS {_n(n_av - n_sig)} de los últimos {_n(n_av)} días"
        return "gps_signal", "Cobertura GPS irregular"
    if base == "night_share":
        return "gps_night", f"{v:.0%} de su conducción es nocturna (22:00-05:00)"
    if base in ("km", "drive_h", "active_h", "trips", "days_worked", "worked_share", "idle_h", "km_cv"):
        nm = {"km": f"Recorre {_n(v)} km por día", "drive_h": f"Conduce {_n(v, 1)} h por día",
              "active_h": f"Está activo {_n(v, 1)} h distintas por día", "trips": f"Hace {_n(v, 1)} viajes por día",
              "days_worked": f"Trabajó {_n(v)} de los últimos {win} días",
              "worked_share": f"Trabajó el {v:.0%} de los días con señal",
              "idle_h": f"Pasa {_n(v, 1)} h por día en ralentí",
              "km_cv": "Uso diario muy variable"}[base]
        return "gps_usage", nm + (f" (ventana de {win} días)" if win else "")
    if base in ("harsh_per_100km", "harsh_per_day", "max_speed", "mean_speed") or f == "ev14_overspeed_per_day":
        return "gps_style", f"Conducción brusca/rápida: {_n(row.get(f'gps_w{win or 14}_harsh_per_100km', np.nan), 0)} eventos por 100 km"
    if base in ("batt_min", "signal_pct", "gnss_valid") or f.startswith("ev14_"):
        return "gps_device", "Posible problema del equipo GPS o de su energía (batería, manipulación o cobertura)"
    if base in ("first_move_h", "last_move_h"):
        return "gps_schedule", "Cambio en su horario de actividad"
    return "other", f"Señal del modelo: {feat.replace('_', ' ')}"


# family -> (collections action, why)
ACTIONS = {
    "open_arrears": "Llamada de cobranza inmediata con recordatorio por WhatsApp y propuesta de fecha de pago",
    "chronic_delay": "Ofrecer reprogramación de fecha de pago o fraccionamiento (acuerdo de pago)",
    "worsening": "Llamada preventiva antes del vencimiento para entender el cambio reciente",
    "split_partial": "Dar seguimiento al plan de pagos vigente y ofrecer fraccionamiento formal",
    "no_advance": "Recordatorio por WhatsApp unos días antes del vencimiento",
    "timing": "Recordatorio por WhatsApp el día previo al vencimiento",
    "history_short": "Recordatorio por WhatsApp y llamada de bienvenida al calendario de pagos",
    "gps_usage": "Llamada para entender la caída de uso (posible falla del vehículo o menores ingresos) y evaluar reprogramación",
    "gps_signal": "Revisar estado del vehículo/GPS con soporte técnico antes de gestionar la cobranza",
    "gps_night": "Conversación comercial sobre la carga de trabajo del vehículo; sin acción coercitiva",
    "gps_style": "Conversación comercial sobre uso y cuidado del vehículo; sin acción coercitiva",
    "gps_device": "Revisar el equipo GPS (posible desconexión o falla) con soporte técnico",
    "gps_schedule": "Llamada preventiva para conocer su disponibilidad de pago",
    "other": "Llamada preventiva",
}

FAMILY_ES = {
    "open_arrears": "cuotas abiertas / atraso vigente", "chronic_delay": "historial de atrasos y demora al pagar",
    "worsening": "empeoramiento reciente", "split_partial": "pagos parciales o fraccionados",
    "no_advance": "sin pagos adelantados", "timing": "día de vencimiento", "history_short": "historial corto",
    "gps_usage": "uso del vehículo (GPS)", "gps_signal": "cobertura GPS", "gps_device": "equipo GPS",
    "gps_night": "conducción nocturna (GPS)", "gps_style": "estilo de conducción (GPS)",
    "gps_schedule": "horario de actividad (GPS)", "other": "otros",
}

TIER_RULES = {
    "alto": "Contactar en 24-48 h (cola prioritaria de cobranzas)",
    "medio": "Contactar antes del vencimiento (cola regular)",
    "bajo": "Recordatorio automático por WhatsApp",
}


def rule_table() -> pd.DataFrame:
    rows = [{"familia_motivo": k, "accion_recomendada": v} for k, v in ACTIONS.items()]
    return pd.DataFrame(rows)


def tiers(prob: pd.Series, top_frac: float, medium_frac: float = 0.5) -> pd.Series:
    """alto = top ``top_frac`` of contracts by probability, medio = up to ``medium_frac``."""
    n = len(prob)
    rank = prob.rank(method="first", ascending=False)
    k_hi = int(np.ceil(round(top_frac * n, 9)))
    k_mid = int(np.ceil(round(medium_frac * n, 9)))
    return pd.Series(np.where(rank <= k_hi, "alto", np.where(rank <= k_mid, "medio", "bajo")),
                     index=prob.index)


ACTION_PRIORITY = ["open_arrears", "split_partial", "chronic_delay", "gps_signal", "gps_device",
                   "gps_usage", "worsening", "gps_style", "gps_night", "gps_schedule", "no_advance",
                   "timing", "history_short", "other"]
NON_COERCIVE = {"gps_signal", "gps_device"}   # technical follow-ups are kept even for low tiers
MIN_SHAP = 0.05          # a driver must add at least this much log-odds to be quoted
GPS_DROP_RATIO = 0.6     # contextual flag: last-7-day km <= 60% of the previous 3 weeks
GPS_NOSIG_DAYS = 2       # contextual flag: >= 2 no-signal days in the last 14
NO_RISK_TEXT = "Sin señales de riesgo relevantes"


def gps_context(row: pd.Series) -> list[tuple[str, str]]:
    """Operational GPS flags shown as context (they are NOT score drivers unless the model
    itself uses GPS features)."""
    out = []
    n_av, n_sig = row.get("gps_w14_days_avail", np.nan), row.get("gps_w14_n_sig", np.nan)
    if not pd.isna(n_av) and not pd.isna(n_sig) and (n_av - n_sig) >= GPS_NOSIG_DAYS:
        out.append(("gps_signal", f"Contexto GPS: sin señal {_n(n_av - n_sig)} de los últimos {_n(n_av)} días"))
    r = row.get("gps_chg7v21_km", np.nan)
    if not pd.isna(r) and r <= GPS_DROP_RATIO:
        out.append(("gps_usage", f"Contexto GPS: uso del vehículo cayó {abs((r - 1) * 100):.0f}% vs su promedio de las 3 semanas previas"))
    return out


def build_alerts(X: pd.DataFrame, shap_vals: np.ndarray, features: list[str], prob: pd.Series,
                 top_frac: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (alertas, long-form reason table used for aggregate statistics)."""
    tier = tiers(prob, top_frac)
    out_rows, long_rows = [], []
    for i, client in enumerate(X.index):
        row = X.iloc[i]
        order = np.argsort(-shap_vals[i])
        seen, motivos, fams, ctx = set(), [], [], []
        for j in order:
            if shap_vals[i, j] < MIN_SHAP or len(motivos) == 3:
                break
            fam, text = _family_and_text(features[j], row[features[j]], row)
            if fam in seen:
                continue
            seen.add(fam)
            motivos.append(text)
            fams.append(fam)
        for fam, text in gps_context(row):          # fill free slots with GPS context
            if len(motivos) < 3 and fam not in seen:
                seen.add(fam)
                motivos.append(text)
                ctx.append(fam)
        if not motivos:
            motivos = [NO_RISK_TEXT]
        while len(motivos) < 3:
            motivos.append("")
        t = tier.loc[client]
        pool = fams + ctx
        main = next((f for f in ACTION_PRIORITY if f in pool), None)
        if t == "bajo" and (main is None or main not in NON_COERCIVE):
            action = "Recordatorio automático por WhatsApp"
        else:
            action = ACTIONS[main] if main else "Recordatorio automático por WhatsApp"
        plazo = "" if action.startswith("Recordatorio automático") else f" {TIER_RULES[t]}."
        out_rows.append({
            "codigo_cliente": client, "probabilidad": float(prob.loc[client]), "tier": t,
            "motivo_1": motivos[0], "motivo_2": motivos[1], "motivo_3": motivos[2],
            "accion_recomendada": f"{action}.{plazo} {HUMAN_REVIEW}",
        })
        for rank, fam in enumerate(fams, 1):
            long_rows.append({"codigo_cliente": client, "tier": t, "rank": rank, "familia": fam, "origen": "score"})
        for fam in ctx:
            long_rows.append({"codigo_cliente": client, "tier": t, "rank": 0, "familia": fam, "origen": "contexto_gps"})
    alerts = pd.DataFrame(out_rows).sort_values("probabilidad", ascending=False).reset_index(drop=True)
    return alerts, pd.DataFrame(long_rows)
