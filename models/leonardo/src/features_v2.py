"""Variables de pago v2: comportamiento fino, SIN fuga temporal.

Regla: en un corte T solo se usan hechos con fecha <= T. Por eso NO se usan
"N.o de pagos" ni "Comentario" tal cual (estan medidos al 1 nov): solo se usan
cuando la cuota ya estaba completada en T (entonces todos sus pagos ocurrieron antes).
Ideas: AMEX (ultimo vs. promedio, tendencias), Home Credit (pagos parciales, DPD),
KKBox (recencia de la ultima actividad).
"""
import numpy as np
import pandas as pd


def _pendiente(s):
    s = s.dropna().values[-4:]
    if len(s) < 3:
        return np.nan
    x = np.arange(len(s))
    return np.polyfit(x, s, 1)[0]


def _desde_ultimo(flags):
    """Cuotas transcurridas desde la ultima marcada (len si nunca)."""
    v = flags.values
    idx = np.where(v)[0]
    return len(v) - 1 - idx[-1] if len(idx) else len(v)


def features_extra(d, corte):
    h = d[d.fexp <= corte].copy()
    comp = h.fcomp.notna() & (h.fcomp <= corte)
    h["atr_visto"] = np.where(comp, (h.fcomp - h.fexp).dt.days, (corte - h.fexp).dt.days)
    h["grave"] = h.atr_visto >= 7
    pago1 = h.f1.notna() & (h.f1 <= corte)
    h["adelantado"] = pago1 & (h.f1 < h.fexp)
    h["a_tiempo"] = comp & (h.atr_visto <= 0)
    h["multi_pago"] = comp & (h.npag >= 2)                      # se pago en varias partes (todas antes de T)
    h["fracc_ok"] = comp & h.com.str.startswith("Fraccionada")   # acuerdo de pago ya cumplido en T
    h["d1_visto"] = np.where(pago1, (h.f1 - h.fexp).dt.days, np.nan)
    g = h.groupby("cli")
    f = pd.DataFrame({
        "atr_ewm": g.atr_visto.apply(lambda s: s.ewm(halflife=2).mean().iloc[-1]),
        "pendiente_atr4": g.atr_visto.apply(_pendiente),
        "frac_adelantado": g.adelantado.mean(),
        "frac_a_tiempo": g.a_tiempo.mean(),
        "a_tiempo_ult": g.a_tiempo.last().astype(float),
        "frac_multi_pago": g.multi_pago.mean(),
        "fracc_cumplidos": g.fracc_ok.sum(),
        "d1_std": g.d1_visto.std(),
        "cuotas_desde_grave": g.grave.apply(_desde_ultimo),
        "graves_u8": g.grave.apply(lambda s: s.values[-8:].sum()),
    })
    # recencia: dias desde el ultimo pago registrado (primer pago o completado) <= T
    ev = pd.concat([d.loc[d.f1.notna() & (d.f1 <= corte), ["cli", "f1"]].rename(columns={"f1": "f"}),
                    d.loc[d.fcomp.notna() & (d.fcomp <= corte), ["cli", "fcomp"]].rename(columns={"fcomp": "f"})])
    f["dias_desde_pago"] = (corte - ev.groupby("cli").f.max()).dt.days.reindex(f.index)
    # proxima cuota: cuantos dias faltan para su vencimiento
    prox = d[d.fexp > corte].groupby("cli").fexp.min()
    f["dias_a_prox_venc"] = (prox - corte).dt.days.reindex(f.index)
    return f


class ExtraV2:
    """Callable para data.panel(extra=...): variables v2 + (opcional) GPS."""
    def __init__(self, d, gps=None):
        self.d, self.gps = d, gps

    def __call__(self, corte):
        X = features_extra(self.d, corte)
        if self.gps is not None:
            X = X.join(self.gps(corte), how="left")
        return X
