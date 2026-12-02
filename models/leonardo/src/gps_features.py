"""Features de GPS por unidad a una fecha de corte (solo dias <= corte).

Ideas tomadas de: KKBox (actividad reciente vs. historica del mismo usuario),
AMEX (ultimo vs. promedio), AXA (velocidad, maniobras), y las reglas del reto:
SIN SENAL != INACTIVIDAD -> la cobertura se mide aparte y los km se promedian
solo sobre dias con senal.
"""
from pathlib import Path
import numpy as np
import pandas as pd

GPS = Path(__file__).resolve().parent.parent / "data" / "gps"
UMBRAL_TRABAJO_KM = 20   # un dia "trabajado" si recorre >= 20 km
UMBRAL_PARADO_KM = 5     # con senal y < 5 km = vehiculo parado


DIARIO = GPS.parent / "gps_diario.parquet"   # tabla de las 498 unidades (gps_diario.py)
_TABLA = None


def diario(code):
    """Tabla diaria de una unidad: una fila por dia del rango (aunque no haya datos)."""
    global _TABLA
    if DIARIO.exists():
        if _TABLA is None:
            _TABLA = {u: g.set_index("dia").drop(columns="unit_code") for u, g in pd.read_parquet(DIARIO).groupby("unit_code")}
        if code in _TABLA:
            return _TABLA[code]
    return _diario_descarga_propia(code)


def _diario_descarga_propia(code):
    """Version anterior: lee la descarga propia por hora (data/gps/<code>)."""
    d = GPS / code
    dias = pd.date_range("2026-09-01", "2026-10-31", freq="D")  # la API no entrega el 1 nov
    base = pd.DataFrame(index=dias)
    hs = sorted(d.glob("*_horas.parquet")) if d.exists() else []
    if hs:
        h = pd.concat([pd.read_parquet(f) for f in hs])
        h["dia"] = h.hora.dt.normalize()
        h["noche"] = h.hora.dt.hour.isin([22, 23, 0, 1, 2, 3, 4, 5])
        g = h.groupby("dia")
        base = base.join(pd.DataFrame({
            "km": g.km.sum(),
            "h_mov": g.seg_mov.sum() / 3600,
            "h_cob": g.seg_cob.sum() / 3600,
            "km_noche": h[h.noche].groupby("dia").km.sum(),
            "bloq": g.bloq.max().astype(float),
            "bat_min": g.bat_min.min(),
            "brusco": g.n_brusco.sum(),
            "exceso": g.n_exceso.sum(),
            "vmax": g.vmax.max(),
        }))
    es = sorted(d.glob("*_eventos.parquet")) if d.exists() else []
    if es:
        e = pd.concat([pd.read_parquet(f) for f in es])
        e["dia"] = (pd.to_datetime(e.time) - pd.Timedelta(hours=5)).dt.normalize()  # UTC -> Lima
        msg = e.message.fillna("").str.lower()
        e["ev_desconexion"] = e.type.isin(["offline_duration", "unplugged"]) | msg.str.contains("desconex|energía externa|energia externa")
        e["ev_manipulacion"] = msg.str.contains("manipulacion|manipulación|towing")
        e["ev_parado_largo"] = e.type.eq("stop_duration")
        base = base.join(e.groupby("dia")[["ev_desconexion", "ev_manipulacion", "ev_parado_largo"]].sum())
    for c in ["km", "h_mov", "h_cob", "km_noche", "bloq", "brusco", "exceso", "ev_desconexion", "ev_manipulacion", "ev_parado_largo"]:
        if c not in base:
            base[c] = np.nan
    base["con_senal"] = base.h_cob.fillna(0) >= 2  # al menos 2 h de reportes
    for c in ["ev_desconexion", "ev_manipulacion", "ev_parado_largo"]:
        base[c] = base[c].fillna(0)
    return base


def _racha(mask):
    c = 0
    for v in mask[::-1]:
        if v: c += 1
        else: break
    return c


def features_unidad(D, corte):
    x = D[D.index <= corte]
    if len(x) == 0:
        return {}
    w1, w2, wb = x.iloc[-7:], x.iloc[-14:-7], x.iloc[-28:-7]
    def km_dia(w):
        s = w[w.con_senal]
        return s.km.mean() if len(s) else np.nan
    def frac(w, cond):
        s = w[w.con_senal]
        return cond(s).mean() if len(s) else np.nan
    f = {
        "gps_cobertura_w1": w1.con_senal.mean(),
        "gps_dias_sin_senal_w1": (~w1.con_senal).sum(),
        "gps_racha_sin_senal": _racha((~x.con_senal).values),
        "gps_km_dia_w1": km_dia(w1),
        "gps_km_dia_base": km_dia(wb),
        "gps_h_mov_w1": w1[w1.con_senal].h_mov.mean() if w1.con_senal.any() else np.nan,
        "gps_h_mov_base": wb[wb.con_senal].h_mov.mean() if wb.con_senal.any() else np.nan,
        "gps_frac_trabajados_w1": frac(w1, lambda s: s.km >= UMBRAL_TRABAJO_KM),
        "gps_frac_trabajados_base": frac(wb, lambda s: s.km >= UMBRAL_TRABAJO_KM),
        "gps_racha_parado": _racha((x.con_senal & (x.km.fillna(0) < UMBRAL_PARADO_KM)).values),
        "gps_frac_noche_w1": (w1.km_noche.sum() / w1.km.sum()) if w1.km.sum() > 0 else np.nan,
        "gps_bloqueo_w1": float(w1.bloq.max() > 0) if w1.bloq.notna().any() else 0.0,
        "gps_desconexiones_w1": w1.ev_desconexion.sum(),
        "gps_desconexiones_base": wb.ev_desconexion.sum() / max(len(wb) / 7, 1),
        "gps_manipulacion_w4": x.iloc[-28:].ev_manipulacion.sum(),
        "gps_parado_largo_w1": w1.ev_parado_largo.sum(),
        "gps_brusco_100km_w1": 100 * w1.brusco.sum() / w1.km.sum() if w1.km.sum() > 0 else np.nan,
        "gps_exceso_w1": w1.exceso.sum(),
        "gps_km_dia_w2": km_dia(w2),
    }
    if "ev_bateria_baja" in x:
        f["gps_bateria_baja_w1"] = w1.ev_bateria_baja.sum()
        f["gps_choque_w4"] = x.iloc[-28:].ev_choque.sum()
    # cambios vs. su propio historial (la hipotesis del reto)
    f["gps_ratio_km"] = f["gps_km_dia_w1"] / f["gps_km_dia_base"] if f["gps_km_dia_base"] and f["gps_km_dia_base"] > 1 else np.nan
    f["gps_ratio_h_mov"] = f["gps_h_mov_w1"] / f["gps_h_mov_base"] if f["gps_h_mov_base"] and f["gps_h_mov_base"] > 0.1 else np.nan
    f["gps_delta_trabajados"] = f["gps_frac_trabajados_w1"] - f["gps_frac_trabajados_base"]
    f["gps_ratio_km_w1_w2"] = f["gps_km_dia_w1"] / f["gps_km_dia_w2"] if f["gps_km_dia_w2"] and f["gps_km_dia_w2"] > 1 else np.nan
    return f


class GPSFeatures:
    def __init__(self, cli_code):
        """cli_code: Serie cli -> code."""
        self.cli_code = cli_code
        self.cache = {}

    def disponibles(self):
        if DIARIO.exists():
            unidades = set(pd.read_parquet(DIARIO, columns=["unit_code"]).unit_code)
            return [c for c in self.cli_code.index if self.cli_code[c] in unidades]
        return [c for c in self.cli_code.index if (GPS / self.cli_code[c]).exists()
                and len(list((GPS / self.cli_code[c]).glob("*.ok"))) >= 30]

    def __call__(self, corte):
        filas = {}
        for cli, code in self.cli_code.items():
            if code not in self.cache:
                self.cache[code] = diario(code)
            filas[cli] = features_unidad(self.cache[code], corte)
        return pd.DataFrame.from_dict(filas, orient="index")
