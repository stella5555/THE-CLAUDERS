"""Carga del Excel, etiqueta parametrizada y features de pagos SIN fuga temporal.

Toda feature calculada en una fecha de corte C usa solo hechos ocurridos <= C.
Inspirado en Home Credit (installments_payments: DPD, pago parcial) y
AMEX (agregados por cliente: ultimo, media, max, tendencia).
"""
import numpy as np
import pandas as pd
from config import Rules, EXCEL

COLS = ["cli", "code", "n", "fexp", "npag", "f1", "fcomp", "d1", "atraso", "com"]


def cargar(path=EXCEL):
    d = pd.read_excel(path, sheet_name="Cuotas y pagos")
    d.columns = COLS
    d["f1"] = pd.to_datetime(d["f1"], errors="coerce")
    d["fcomp"] = pd.to_datetime(d["fcomp"], errors="coerce")
    d["com"] = d["com"].fillna("")
    return d.sort_values(["cli", "n"]).reset_index(drop=True)


def etiqueta(d, corte, r: Rules):
    """1 si alguna cuota que vence en (corte, corte+horizonte] llega a >= umbral dias de atraso."""
    v = d[(d.fexp > corte) & (d.fexp <= corte + pd.Timedelta(days=r.horizonte_dias))].copy()
    obs = r.fecha_datos
    atraso_final = (v.fcomp - v.fexp).dt.days
    abierta = v.fcomp.isna()
    if not r.refinanciada_es_impaga:
        abierta &= v.com != "Refinanciada"
    dias_abierta = (obs - v.fexp).dt.days
    v["y"] = (atraso_final >= r.umbral_dias) | (abierta & (dias_abierta >= r.umbral_dias))
    return v.groupby("cli").y.max().astype(int)


def features_pagos(d, corte):
    """Features por contrato a la fecha de corte (solo informacion <= corte)."""
    h = d[d.fexp <= corte].copy()
    comp = h.fcomp.notna() & (h.fcomp <= corte)
    # atraso "visto" en el corte: si se completo antes del corte, su atraso; si no, dias abiertos (censurado)
    h["atr_visto"] = np.where(comp, (h.fcomp - h.fexp).dt.days, (corte - h.fexp).dt.days)
    h["abierta"] = (~comp).astype(int)
    h["parcial"] = ((h.f1.notna()) & (h.f1 <= corte) & ~comp).astype(int)
    h["grave"] = (h.atr_visto >= 7).astype(int)
    h["d1_visto"] = np.where(h.f1.notna() & (h.f1 <= corte), (h.f1 - h.fexp).dt.days, np.nan)

    g = h.groupby("cli")
    f = pd.DataFrame({
        "n_cuota": g.n.max(),                         # antiguedad del contrato (semanas)
        "atr_ult": g.atr_visto.last(),                # DPD de la ultima cuota vencida
        "atr_penult": g.atr_visto.apply(lambda s: s.iloc[-2] if len(s) > 1 else np.nan),
        "atr_media": g.atr_visto.mean(),
        "atr_max": g.atr_visto.max(),
        "atr_std": g.atr_visto.std(),
        "n_graves": g.grave.sum(),
        "frac_graves": g.grave.mean(),
        "abiertas": g.abierta.sum(),                  # cuotas vencidas sin cubrir al corte
        "parciales": g.parcial.sum(),                 # pago parcial (fraccionamiento de hecho)
        "d1_media": g.d1_visto.mean(),
        "n_hist": g.size(),
    })
    # ventanas recientes (KKBox: 1 vs 6 meses) -> ultimas 2 vs ultimas 4 cuotas
    for k in (2, 4):
        t = h.groupby("cli").tail(k).groupby("cli")
        f[f"atr_media_u{k}"] = t.atr_visto.mean()
        f[f"graves_u{k}"] = t.grave.sum()
    f["tendencia_atr"] = f["atr_media_u2"] - f["atr_media"]   # AMEX: ultimo vs promedio
    # racha actual de cuotas con atraso grave
    def racha(s):
        c = 0
        for v in s.values[::-1]:
            if v: c += 1
            else: break
        return c
    f["racha_grave"] = g.grave.apply(racha)
    # pagos adelantados de cuotas futuras (permitido: ocurrieron antes del corte)
    fut = d[(d.fexp > corte) & d.f1.notna() & (d.f1 <= corte)]
    f["pago_adelantado"] = fut.groupby("cli").size().reindex(f.index).fillna(0)
    # dia de la semana del vencimiento
    f["dow_venc"] = d.groupby("cli").fexp.first().dt.dayofweek.reindex(f.index)
    return f


def panel(d, r: Rules, cortes=None, extra=None):
    """Una fila por (contrato, corte). extra(corte) -> DataFrame de features adicionales (GPS)."""
    filas = []
    for c in (cortes or r.cortes_entrenables()):
        X = features_pagos(d, c)
        if extra is not None:
            X = X.join(extra(c), how="left")
        y = etiqueta(d, c, r)
        X = X.join(y, how="inner")  # solo contratos con cuotas en el horizonte
        X["corte"] = c
        filas.append(X)
    return pd.concat(filas).reset_index().rename(columns={"index": "cli"})
