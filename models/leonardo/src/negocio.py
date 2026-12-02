"""Capa de negocio v2: del puntaje a un plan de cobranza ejecutable.

- plan_por_capacidad: con N gestores y M llamadas/dia, a quien contactar y QUE DIA
  (antes del vencimiento de su proxima cuota, que es cuando una llamada aun puede evitar el atraso).
- impacto: atrasos cubiertos vs. contactar al azar o con la regla simple; atrasos evitables con un
  supuesto de efectividad (explicito y editable, no es un dato).
- empeorando: alerta temprana de contratos cuyo riesgo subio en la ultima semana.
"""
import numpy as np
import pandas as pd


def dias_habiles(desde, n, sabado=True):
    """n dias de gestion desde 'desde' (lun-sab por defecto)."""
    dias, d = [], pd.Timestamp(desde)
    while len(dias) < n:
        if d.dayofweek < (6 if sabado else 5):
            dias.append(d)
        d += pd.Timedelta(days=1)
    return dias


def plan_por_capacidad(pred, M, gestores=2, llamadas_dia=25, dias=6, antelacion=2):
    """Agenda de contactos: los de mayor riesgo, cada uno ANTES de su proximo vencimiento."""
    corte = M.r.corte_final
    agenda_dias = dias_habiles(corte + pd.Timedelta(days=1), dias)
    cap_dia = gestores * llamadas_dia
    K = min(cap_dia * len(agenda_dias), len(pred))
    sel = pred.head(K).copy()  # pred viene ordenado por riesgo
    prox = M.d[M.d.fexp > corte].groupby("cli").fexp.min()
    sel["vence"] = prox.reindex(sel.index)
    sel["ideal"] = (sel.vence - pd.Timedelta(days=antelacion)).clip(lower=agenda_dias[0])
    carga = {d: 0 for d in agenda_dias}
    asignado = []
    for cli, x in sel.sort_values(["ideal", "probabilidad"], ascending=[True, False]).iterrows():
        # el dia habil mas cercano a su dia ideal, sin pasarse del vencimiento si se puede
        candidatos = sorted(agenda_dias, key=lambda d: (d > x.vence, abs((d - x.ideal).days), d))
        dia = next((d for d in candidatos if carga[d] < cap_dia), None)
        if dia is None:
            continue
        carga[dia] += 1
        asignado.append((cli, dia))
    A = sel.loc[[c for c, _ in asignado]].copy()
    A["dia_contacto"] = [d for _, d in asignado]
    A["antes_del_venc"] = A.dia_contacto <= A.vence
    return A.sort_values(["dia_contacto", "probabilidad"], ascending=[True, False])


def impacto(pred, agenda, curva=None, efectividad=0.30):
    """Cobertura del plan y atrasos evitables (supuesto de efectividad explicito)."""
    total = pred.probabilidad.sum()
    cubiertos = agenda.probabilidad.sum()
    frac = len(agenda) / len(pred)
    out = {"contactos": len(agenda), "frac_cartera": frac,
           "atrasos_esperados_total": total, "atrasos_esperados_cubiertos": cubiertos,
           "cobertura_modelo": cubiertos / total if total else np.nan,
           "cobertura_azar": frac,
           "atrasos_evitables": efectividad * cubiertos,
           "a_tiempo": float(agenda.antes_del_venc.mean()) if len(agenda) else np.nan}
    if curva is not None:
        c = curva[curva.metodo == "Regla simple"].sort_values("contactados")
        out["cobertura_regla_validada"] = float(np.interp(frac, c.contactados, c.capturados))
        c = curva[curva.metodo == "Modelo v2"].sort_values("contactados")
        out["cobertura_modelo_validada"] = float(np.interp(frac, c.contactados, c.capturados))
    return out


def empeorando(pred, umbral_pts=15):
    """Contratos cuyo riesgo subio >= umbral_pts en una semana (alerta temprana)."""
    e = pred[pred.cambio_pts >= umbral_pts].copy()
    return e.sort_values("cambio_pts", ascending=False)


def comparar_reglas(M_a, M_b):
    """Que cambia en la lista de cobranza entre dos reglas de negocio."""
    a, b = M_a.pred, M_b.pred
    alto_a = set(a[a.segmento.str.startswith("Alto")].index)
    alto_b = set(b[b.segmento.str.startswith("Alto")].index)
    ca = M_a.metricas.loc["Ensamble RF+LogReg", "captura20"] if M_a.metricas is not None else np.nan
    cb = M_b.metricas.loc["Ensamble RF+LogReg", "captura20"] if M_b.metricas is not None else np.nan
    return {"prevalencia_a": M_a.P.y.mean(), "prevalencia_b": M_b.P.y.mean(),
            "atrasos_esperados_a": a.probabilidad.sum(), "atrasos_esperados_b": b.probabilidad.sum(),
            "captura_a": ca, "captura_b": cb,
            "entran": sorted(alto_b - alto_a), "salen": sorted(alto_a - alto_b),
            "se_mantienen": len(alto_a & alto_b)}
