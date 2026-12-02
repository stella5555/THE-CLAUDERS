"""Los dos diferenciales de la app (verificados con los datos):

3. Conductor en apuros: usó su vehículo al <= 60% de lo habitual la última semana.
   En la historia, sus cuotas se atrasan casi el doble (27.8% vs. 14.7%).
4. Fecha de pago inteligente: clientes que pagan siempre el mismo día de la semana, 1-6 días después
   de su vencimiento. Con el vencimiento en su día habitual, sus cuotas a tiempo pasan de 13% a 75%.
   La mayoría maneja más el fin de semana y paga el lunes.
"""
import numpy as np
import pandas as pd

CORTE = pd.Timestamp("2026-11-01")
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
UMBRAL_APUROS = 0.60


def apuros(ratio):
    """Serie de textos (o None) a partir del uso del vehículo de la última semana vs. su promedio."""
    def t(r):
        if pd.isna(r) or r > UMBRAL_APUROS:
            return None
        if r < 0.05:
            return "🚕 Casi no usó su vehículo esta semana"
        return f"🚕 Usó su vehículo {100 * (1 - r):.0f}% menos esta semana"
    return ratio.map(t)


def uso_ultima_semana(gps_diario, cli_code, fin):
    """km/día de los 7 días hasta 'fin' frente a las 3 semanas previas (solo días con señal), por cliente."""
    G = gps_diario[gps_diario.con_senal]
    post = G[(G.dia > fin - pd.Timedelta(days=7)) & (G.dia <= fin)].groupby("unit_code").km.mean()
    base = G[(G.dia > fin - pd.Timedelta(days=28)) & (G.dia <= fin - pd.Timedelta(days=7))].groupby("unit_code").km.mean()
    r = (post / base.where(base > 1)).rename("ratio")
    return cli_code.map(r)


def fechas_sugeridas(d, gps_diario, cli_code, ultimas=10):
    """Una fila por cliente con fecha de pago sugerida (solo si su patrón es claro)."""
    h = d[(d.fexp <= CORTE) & d.f1.notna() & (d.f1 <= CORTE)].copy()
    h["dow_venc"], h["dow_pago"] = h.fexp.dt.dayofweek, h.f1.dt.dayofweek
    h["retraso"] = (h.f1 - h.fexp).dt.days
    g = h.groupby("cli")
    f = pd.DataFrame({"n": g.size(), "dow_venc": g.dow_venc.agg(lambda s: s.mode().iloc[0]),
                      "dow_pago": g.dow_pago.agg(lambda s: s.mode().iloc[0]),
                      "consistencia": g.dow_pago.agg(lambda s: s.value_counts(normalize=True).iloc[0]),
                      "retraso_med": g.retraso.median()})
    f = f[(f.n >= 6) & (f.dow_pago != f.dow_venc) & (f.consistencia >= 0.5) & f.retraso_med.between(1, 6)].copy()
    # cuotas a tiempo en sus últimas N cuotas: hoy vs. con el vencimiento movido a su día habitual
    x = d[(d.fexp <= CORTE - pd.Timedelta(days=7)) & d.cli.isin(f.index)].copy()
    x["mover"] = x.cli.map((f.dow_pago - f.dow_venc) % 7)
    x["fin"] = x.fcomp.fillna(CORTE)
    x = x.sort_values("fexp").groupby("cli").tail(ultimas)
    x["hoy"] = (x.fin <= x.fexp)
    x["nuevo"] = (x.fin <= x.fexp + pd.to_timedelta(x.mover, "D"))
    a = x.groupby("cli").agg(total=("hoy", "size"), a_tiempo_hoy=("hoy", "sum"), a_tiempo_nuevo=("nuevo", "sum"))
    f = f.join(a)
    # días de más trabajo según el GPS (promedio de km por día de la semana, solo días con señal)
    G = gps_diario[gps_diario.con_senal & (gps_diario.dia <= CORTE)].copy()
    G["dow"] = G.dia.dt.dayofweek
    km = G.groupby(["unit_code", "dow"]).km.mean().unstack()
    top2 = km.apply(lambda r: list(r.sort_values(ascending=False).index[:2]), axis=1)
    f["dias_trabajo"] = cli_code.reindex(f.index).map(top2)
    f["km_semana"] = cli_code.reindex(f.index).map(lambda c: km.loc[c].reindex(range(7)).fillna(0).tolist() if c in km.index else None)
    f["vence"] = f.dow_venc.map(lambda i: DIAS[i])
    f["sugerida"] = f.dow_pago.map(lambda i: DIAS[i])
    f["trabaja_mas"] = f.dias_trabajo.map(lambda l: " y ".join(DIAS[i] for i in l) if isinstance(l, list) else "—")
    f["mejora"] = f.apply(lambda r: f"{int(r.a_tiempo_hoy)} → {int(r.a_tiempo_nuevo)} de {int(r.total)} cuotas a tiempo", axis=1)
    f["texto"] = "📅 Mejor fecha de pago: " + f.sugerida
    return f.sort_values("a_tiempo_nuevo", ascending=False)
