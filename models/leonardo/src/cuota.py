"""Entregable 2 (regla del 30-nov): probabilidad de atraso POR CUOTA.

Definiciones (anuncio de Millennium, 30-nov):
- Cuota atrasada: se paga con >= 7 dias de atraso o sigue impaga al 30-nov (corte + 29 dias).
  Como una cuota impaga al 30-nov ya lleva >= 15 dias, en la historia equivale a: atraso >= 7 dias.
- Poblacion: se EXCLUYEN los contratos en mora al corte (alguna cuota con vencimiento <= corte - 7 dias
  sin completar al corte, incluidas las 'Refinanciada'). Hay que anticipar a quienes HOY pagan bien.
- Se predicen las 2 cuotas que vencen en (corte, corte + 14]. Se puede usar el GPS hasta corte + 7 dias.
- Metrica: recall@20% sobre todas las cuotas.

Entrenamiento: cortes semanales historicos con la MISMA poblacion y la misma etiqueta. Por ser por cuota,
una cuota es entrenable si su desenlace ya se conoce al 1-nov (vencimiento + 7 <= 1-nov).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from config import Rules
from data import cargar, features_pagos
from features_v2 import features_extra

RAIZ = Path(__file__).resolve().parent.parent
DATA = RAIZ / "data"
PLANTILLA_CUOTA = DATA / "millennium" / "plantilla_predicciones_cuota.csv"
FECHA_DATOS = pd.Timestamp("2026-11-01")
CORTE_E2 = pd.Timestamp("2026-11-01")
UMBRAL, HORIZONTE, DIAS_GPS_EXTRA = 7, 14, 7


def en_mora(d, T):
    """Contratos en mora al corte T: alguna cuota que vencio hasta T-7 y no estaba completa en T."""
    v = d[(d.fexp <= T - pd.Timedelta(days=7)) & ~(d.fcomp.notna() & (d.fcomp <= T))]
    return set(v.cli)


def filas_cuota(d, T, con_etiqueta=True):
    """Cuotas objetivo en (T, T+14] de contratos al dia en T, con su posicion y etiqueta si se conoce."""
    mora = en_mora(d, T)
    c = d[(d.fexp > T) & (d.fexp <= T + pd.Timedelta(days=HORIZONTE)) & ~d.cli.isin(mora)].copy()
    c["posicion"] = c.groupby("cli").fexp.rank(method="first").astype(int)
    c["dias_a_venc"] = (c.fexp - T).dt.days
    c["dow_cuota"] = c.fexp.dt.dayofweek
    c["adelantada"] = (c.f1.notna() & (c.f1 <= T)).astype(int)          # ya tenia un pago antes del corte
    c["completada_antes"] = (c.fcomp.notna() & (c.fcomp <= T)).astype(int)
    c["corte"] = T
    if con_etiqueta:
        conocida = (c.fexp + pd.Timedelta(days=UMBRAL) <= FECHA_DATOS)   # desenlace observable al 1-nov
        c = c[conocida].copy()
        atraso = np.where(c.fcomp.notna(), (c.fcomp - c.fexp).dt.days, (FECHA_DATOS - c.fexp).dt.days)
        c["y"] = (atraso >= UMBRAL).astype(int)
    return c


def cortes_cuota(ultimo=FECHA_DATOS - pd.Timedelta(days=14)):
    return list(pd.date_range("2026-09-06", ultimo, freq="7D"))


def panel_cuota(d, gps=None, gps_dias_extra=DIAS_GPS_EXTRA, cortes=None, con_etiqueta=True):
    """Una fila por (cuota, corte). gps(fecha) -> features GPS por contrato con datos hasta 'fecha'."""
    filas = []
    for T in (cortes or cortes_cuota()):
        c = filas_cuota(d, T, con_etiqueta)
        if c.empty:
            continue
        X = features_pagos(d, T).join(features_extra(d, T))
        if gps is not None:
            G = gps(T + pd.Timedelta(days=gps_dias_extra))
            X = X.join(G, how="left")
            if gps_dias_extra:  # semana posterior al corte vs. su propia base (la senal nueva)
                X = X.join(gps.semana_post(T, gps_dias_extra), how="left")
        filas.append(c.join(X, on="cli"))
    P = pd.concat(filas, ignore_index=True)
    return P


class GPSTabla:
    """Features GPS desde una tabla diaria (unit_code, dia, ...) ya construida (gps_diario.py).
    Para el Entregable 2 se combina sep-oct + la semana extra 1-8 nov; para el 1, solo sep-oct."""
    def __init__(self, cli_code, tabla):
        from gps_features import features_unidad
        self._f = features_unidad
        self.cli_code = cli_code
        self.T = {u: g.set_index("dia").drop(columns="unit_code").sort_index() for u, g in tabla.groupby("unit_code")}

    def __call__(self, fecha):
        filas = {cli: self._f(self.T[code], fecha) for cli, code in self.cli_code.items() if code in self.T}
        return pd.DataFrame.from_dict(filas, orient="index")

    def semana_post(self, T, k=7):
        """La semana (T, T+k] frente a las 3 semanas previas al corte del mismo vehiculo."""
        filas = {}
        for cli, code in self.cli_code.items():
            D = self.T.get(code)
            if D is None:
                continue
            post = D[(D.index > T) & (D.index <= T + pd.Timedelta(days=k))]
            base = D[(D.index > T - pd.Timedelta(days=21)) & (D.index <= T)]
            sp, sb = post[post.con_senal], base[base.con_senal]
            km_p = sp.km.mean() if len(sp) else np.nan
            km_b = sb.km.mean() if len(sb) else np.nan
            filas[cli] = {
                "post_dias_sin_senal": int((~post.con_senal).sum()) if len(post) else np.nan,
                "post_km_dia": km_p,
                "post_ratio_km": km_p / km_b if km_b and km_b > 1 and pd.notna(km_p) else np.nan,
                "post_frac_trabajados": (sp.km >= 20).mean() if len(sp) else np.nan,
                "post_dias_parado": int((sp.km < 5).sum()) if len(sp) else np.nan,
                "post_desconexiones": post.ev_desconexion.sum() if len(post) else np.nan,
                "post_frac_noche": (post.km_noche.sum() / post.km.sum()) if len(post) and post.km.sum() > 0 else np.nan,
            }
        return pd.DataFrame.from_dict(filas, orient="index")


def tabla_gps(con_semana_extra):
    """Tabla diaria de GPS: sep-oct (todas las unidades) y, si se pide, + 1-8 nov (351 unidades)."""
    t = pd.read_parquet(DATA / "gps_diario.parquet")
    if con_semana_extra and (DATA / "gps_diario_nov.parquet").exists():
        t = pd.concat([t, pd.read_parquet(DATA / "gps_diario_nov.parquet")], ignore_index=True)
    return t


COLS_CUOTA = ["posicion", "dias_a_venc", "dow_cuota", "adelantada", "completada_antes", "n"]
