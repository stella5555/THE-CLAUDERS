"""Modelo final: entrena con todos los cortes observables, predice al corte (1 nov),
explica cada alerta y genera el CSV de entrega.

Uso:  python modelo.py            -> data/predicciones_1nov.csv (formato de la plantilla)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from config import Rules
from data import cargar, panel, features_pagos
from experiment import modelos, evaluar, resumen
from gps_features import GPSFeatures

RAIZ = Path(__file__).resolve().parent.parent
DATA = RAIZ / "data"
PLANTILLA = DATA / "millennium" / "plantilla_predicciones.csv"
MODELO = "Ensamble RF+LogReg"

# nombre legible y frase de motivo para cada variable (para cobranzas y el agente IA)
NOMBRES = {
    "racha_grave": ("Racha de cuotas con atraso grave", "lleva {v:.0f} cuota(s) seguidas con atraso grave"),
    "abiertas": ("Cuotas vencidas sin cubrir", "tiene {v:.0f} cuota(s) vencida(s) sin completar"),
    "atr_ult": ("Atraso de la última cuota (días)", "su última cuota va {v:.0f} días de atraso"),
    "atr_penult": ("Atraso de la penúltima cuota (días)", "la penúltima cuota tuvo {v:.0f} días de atraso"),
    "atr_media": ("Atraso promedio (días)", "su atraso promedio es {v:.1f} días"),
    "atr_max": ("Atraso máximo (días)", "llegó a {v:.0f} días de atraso"),
    "atr_std": ("Variabilidad del atraso", "paga de forma irregular (desv. {v:.1f} días)"),
    "n_graves": ("N.º de cuotas con atraso grave", "acumula {v:.0f} cuota(s) con atraso grave"),
    "frac_graves": ("% de cuotas con atraso grave", "el {p:.0f}% de sus cuotas tuvo atraso grave"),
    "parciales": ("Cuotas con pago parcial", "tiene {v:.0f} cuota(s) pagada(s) solo en parte"),
    "d1_media": ("Días hasta el primer pago", "tarda en promedio {v:.1f} días en hacer el primer pago"),
    "atr_media_u2": ("Atraso promedio últimas 2", "en sus 2 últimas cuotas promedia {v:.1f} días de atraso"),
    "atr_media_u4": ("Atraso promedio últimas 4", "en sus 4 últimas cuotas promedia {v:.1f} días de atraso"),
    "graves_u2": ("Atrasos graves en últimas 2", "{v:.0f} de sus 2 últimas cuotas tuvieron atraso grave"),
    "graves_u4": ("Atrasos graves en últimas 4", "{v:.0f} de sus 4 últimas cuotas tuvieron atraso grave"),
    "tendencia_atr": ("Tendencia del atraso", "su atraso reciente empeoró {v:+.1f} días vs. su promedio"),
    "n_cuota": ("Antigüedad (semanas)", "lleva {v:.0f} semanas de contrato"),
    "n_hist": ("Cuotas vencidas", "tiene {v:.0f} cuotas vencidas en su historial"),
    "pago_adelantado": ("Pagos adelantados", "adelantó {v:.0f} pago(s)"),
    "gps_ratio_km": ("Km/día última semana vs. su base", "recorrió {p:.0f}% de sus km habituales la última semana"),
    "gps_delta_trabajados": ("Cambio en días trabajados", "cambió {p:+.0f} pts. su % de días trabajados"),
    "gps_dias_sin_senal_w1": ("Días sin señal GPS (última semana)", "estuvo {v:.0f} día(s) sin señal GPS"),
    "gps_racha_parado": ("Días seguidos parado", "lleva {v:.0f} día(s) seguidos con el vehículo parado"),
    "gps_km_dia_w1": ("Km/día última semana", "recorrió {v:.0f} km/día la última semana"),
    "gps_frac_trabajados_w1": ("% días trabajados (últ. semana)", "trabajó el {p:.0f}% de los días la última semana"),
    "gps_desconexiones_w1": ("Desconexiones del GPS", "tuvo {v:.0f} desconexión(es) del GPS"),
    "gps_bloqueo_w1": ("Bloqueo remoto activado", "tuvo el bloqueo remoto activado"),
}


def nombre(c):
    return NOMBRES.get(c, (c.replace("gps_", "GPS: ").replace("_", " "), ""))[0]


def frase(c, v):
    t = NOMBRES.get(c, (None, ""))[1]
    if not t or pd.isna(v):
        return None
    return t.format(v=v, p=100 * v)


class Modelo:
    def __init__(self, r: Rules = None, usar_gps=True):
        self.r = r or Rules()
        self.d = cargar(RAIZ / "millennium-cuotas-y-pagos-1nov.xlsx")
        self.cli_code = self.d.groupby("cli").code.first()
        self.G = GPSFeatures(self.cli_code) if usar_gps else None
        if self.G is not None and len(self.G.disponibles()) < len(self.cli_code) * 0.9:
            self.G = None  # sin GPS completo, no se usa
        self.usar_gps = self.G is not None

    def entrenar(self, validar=True):
        P = panel(self.d, self.r, extra=self.G)
        self.feats = [c for c in P.columns if c not in ("cli", "y", "corte")]
        self.P = P
        X = P[self.feats].astype(float).fillna(-1)
        self.m = modelos()[MODELO]().fit(X, P.y)
        self.metricas = None
        if validar:
            R = evaluar(P, self.feats, self.r, modelos_sel=[MODELO])
            if len(R):  # con reglas muy largas puede no quedar ninguna semana evaluable
                self.metricas = resumen(R)
                self.metricas_por_corte = R
        return self

    def predecir(self, corte=None):
        corte = corte or self.r.corte_final
        X = features_pagos(self.d, corte)
        # solo contratos con cuotas que vencen en el horizonte (los que se evaluan: 492 al 1 nov)
        vence = self.d[(self.d.fexp > corte) & (self.d.fexp <= corte + pd.Timedelta(days=self.r.horizonte_dias))].cli.unique()
        X = X[X.index.isin(vence)]
        if self.G is not None:
            X = X.join(self.G(corte), how="left")
        X = X.reindex(columns=self.feats)
        Xn = X.astype(float).fillna(-1)
        p = pd.Series(self.m.predict_proba(Xn)[:, 1], index=X.index, name="probabilidad")
        out = X.copy()
        out["probabilidad"] = p
        out["code"] = self.cli_code.reindex(out.index)
        out["rank"] = out.probabilidad.rank(ascending=False, method="first").astype(int)
        n = len(out)
        out["segmento"] = np.select([out["rank"] <= np.ceil(0.2 * n), out["rank"] <= np.ceil(0.4 * n)],
                                    ["Alto: llamar hoy", "Medio: recordatorio"], "Bajo: seguimiento normal")
        out["motivos"] = [self.motivos(Xn.loc[i], X.loc[i]) for i in out.index]
        return out.sort_values("rank")

    def contribuciones(self, xn):
        """Aporte de cada variable al riesgo segun la parte lineal del ensamble (z * coef)."""
        lr = self.m.named_estimators_["lr"]
        imp, sc, clf = lr[0], lr[1], lr[2]
        z = sc.transform(imp.transform(xn.values.reshape(1, -1)))[0]
        return pd.Series(z * clf.coef_[0], index=self.feats).sort_values(ascending=False)

    def motivos(self, xn, x, k=3):
        c = self.contribuciones(xn)
        frases = [frase(f, x[f]) for f in c.index[:6] if c[f] > 0]
        return [f for f in frases if f][:k]

    def importancia(self):
        rf = self.m.named_estimators_["rf"][-1]
        return pd.Series(rf.feature_importances_, index=self.feats).sort_values(ascending=False)

    def csv_entrega(self, pred, path=DATA / "predicciones_1nov.csv"):
        t = pd.read_csv(PLANTILLA, encoding="utf-8-sig")
        t["probabilidad"] = t.codigo_cliente.map(pred.probabilidad).round(6)
        assert t.probabilidad.notna().all(), "faltan contratos de la plantilla"
        t.to_csv(path, index=False)
        return path, t


if __name__ == "__main__":
    M = Modelo(usar_gps=False).entrenar()   # con 498 unidades el GPS no mejora la captura del ensamble
    print("GPS:", M.usar_gps, "| variables:", len(M.feats))
    print(M.metricas)
    pred = M.predecir()
    path, t = M.csv_entrega(pred)
    print(f"{path}: {len(t)} filas, prob. media {t.probabilidad.mean():.3f}")
    print(pred[["probabilidad", "segmento", "motivos"]].head(5).to_string())
