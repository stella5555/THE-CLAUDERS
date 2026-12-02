"""Modelo v3 para el Entregable 2: probabilidad de atraso por cuota (regla del 30-nov).

Nucleo: el mismo ensamble validado (RF + LogReg), ahora con
- una fila por CUOTA y solo clientes al dia en cada corte (la poblacion que evalua Millennium),
- variables de la cuota (1.a o 2.a de la ventana, dias al vencimiento, pago adelantado),
- 5 senales GPS, incluida la semana posterior al corte (permitida por el anuncio: GPS hasta el 8-nov).
Validacion: recall@20% agrupado 66.8% vs 65.9% solo pagos; AUC 0.857 vs 0.839 (experimento_v3b.py).
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from data import cargar
from experiment import modelos, captura_top
from cuota import panel_cuota, GPSTabla, tabla_gps, CORTE_E2, PLANTILLA_CUOTA, DATA
from modelo import NOMBRES, frase, nombre

GPS_COMPACTO = ["post_ratio_km", "post_frac_noche", "gps_frac_noche_w1", "gps_ratio_km", "post_dias_sin_senal"]
EXCLUIR = ("cli", "code", "fexp", "npag", "f1", "fcomp", "d1", "atraso", "com", "corte", "y")
CACHE = DATA / "cache_v3" / "modelo_cuota.joblib"

NOMBRES.update({
    # frases en lenguaje cotidiano (lo que lee cobranzas)
    "atr_media": ("Atraso promedio (días)", "suele pagar con unos {v:.0f} días de atraso"),
    "atr_std": ("Variabilidad del atraso", "paga en fechas muy irregulares"),
    "d1_media": ("Días hasta el primer pago", "suele hacer su primer pago {v:.0f} días después del vencimiento"),
    "atr_media_u2": ("Atraso promedio últimas 2", "sus 2 últimas cuotas las pagó con unos {v:.0f} días de atraso"),
    "atr_media_u4": ("Atraso promedio últimas 4", "sus 4 últimas cuotas las pagó con unos {v:.0f} días de atraso"),
    "tendencia_atr": ("Tendencia del atraso", "últimamente paga más tarde que antes"),
    "n_graves": ("N.º de cuotas con atraso grave", "ya tuvo {v:.0f} cuota(s) con más de una semana de atraso"),
    "frac_graves": ("% de cuotas con atraso grave", "{p:.0f}% de sus cuotas las pagó con más de una semana de atraso"),
    "abiertas": ("Cuotas vencidas sin cubrir", "tiene {v:.0f} cuota(s) vencida(s) todavía sin completar"),
    "atr_ult": ("Atraso de la última cuota (días)", "su última cuota la pagó con {v:.0f} días de atraso"),
    "atr_penult": ("Atraso de la penúltima cuota (días)", "su penúltima cuota la pagó con {v:.0f} días de atraso"),
    "atr_max": ("Atraso máximo (días)", "alguna vez llegó a {v:.0f} días de atraso"),
    "graves_u4": ("Atrasos graves en últimas 4", "{v:.0f} de sus 4 últimas cuotas se pagaron con más de una semana de atraso"),
    "graves_u2": ("Atrasos graves en últimas 2", "{v:.0f} de sus 2 últimas cuotas se pagaron con más de una semana de atraso"),
    "racha_grave": ("Racha de cuotas con atraso grave", "lleva {v:.0f} cuota(s) seguidas pagando con más de una semana de atraso"),
    "posicion": ("Cuota 1.a o 2.a de la ventana", None),
    "dias_a_venc": ("Días al vencimiento", None),
    "adelantada": ("Ya tenía un pago adelantado", None),
    "atr_ewm": ("Atraso reciente", "últimamente paga con unos {v:.0f} días de atraso"),
    "frac_a_tiempo": ("% de cuotas pagadas a tiempo", "solo pagó a tiempo el {p:.0f}% de sus cuotas"),
    "dias_desde_pago": ("Días desde su último pago", "no paga nada desde hace {v:.0f} días"),
    "frac_adelantado": ("% de cuotas con pago adelantado", "adelantó el {p:.0f}% de sus pagos"),
    "post_ratio_km": ("Uso del vehículo la última semana", "la última semana usó el vehículo al {p:.0f}% de lo habitual"),
    "post_frac_noche": ("Manejo de noche (última semana)", "la última semana el {p:.0f}% de sus km fueron de noche"),
    "gps_frac_noche_w1": ("Manejo de noche", "el {p:.0f}% de sus km son de noche"),
    "post_dias_sin_senal": ("Días sin señal del vehículo", "su vehículo estuvo {v:.0f} día(s) sin enviar señal"),
})


class ModeloCuota:
    def __init__(self, usar_gps=True):
        self.d = cargar(DATA.parent / "millennium-cuotas-y-pagos-1nov.xlsx")
        self.cli_code = self.d.groupby("cli").code.first()
        self.usar_gps = usar_gps

    def entrenar(self):
        G_hist = GPSTabla(self.cli_code, tabla_gps(False)) if self.usar_gps else None   # entrenamiento: sep-oct
        P = panel_cuota(self.d, gps=G_hist, gps_dias_extra=7 if self.usar_gps else 0)
        self.feats = [c for c in P.columns if c not in EXCLUIR and not c.startswith(("gps_", "post_"))]
        if self.usar_gps:
            self.feats += GPS_COMPACTO
        self.P = P
        self.m = modelos()["Ensamble RF+LogReg"]().fit(P[self.feats].astype(float).fillna(-1), P.y)
        self.validacion = self._walk_forward()
        return self

    def _walk_forward(self):
        out = []
        for T in [pd.Timestamp(x) for x in ("2026-09-27", "2026-10-04", "2026-10-11")]:
            tr = self.P[(self.P.fexp + pd.Timedelta(days=7) <= T) & (self.P.corte + pd.Timedelta(days=7) <= T)]
            te = self.P[self.P.corte == T]
            m = modelos()["Ensamble RF+LogReg"]().fit(tr[self.feats].astype(float).fillna(-1), tr.y)
            p = m.predict_proba(te[self.feats].astype(float).fillna(-1))[:, 1]
            out.append({"corte": T, "recall20": captura_top(te.y.reset_index(drop=True), p), "n": len(te)})
        return pd.DataFrame(out)

    def predecir(self):
        G_e2 = GPSTabla(self.cli_code, tabla_gps(True)) if self.usar_gps else None   # Entregable 2: GPS hasta el 8-nov
        X = panel_cuota(self.d, gps=G_e2, gps_dias_extra=7 if self.usar_gps else 0, cortes=[CORTE_E2], con_etiqueta=False)
        Xn = X[self.feats].astype(float).fillna(-1)
        X["probabilidad"] = self.m.predict_proba(Xn)[:, 1]
        rf, lr = self.m.named_estimators_["rf"], self.m.named_estimators_["lr"]
        p_rf, p_lr = rf.predict_proba(Xn)[:, 1], lr.predict_proba(Xn)[:, 1]
        dif = np.abs(p_rf - p_lr)
        X["confianza"] = np.select([dif < 0.15, dif < 0.30], ["Alta", "Media"], "Baja")
        sv = shap.TreeExplainer(rf[-1]).shap_values(rf[0].transform(Xn.values))
        sv = sv[:, :, 1] if np.ndim(sv) == 3 else sv
        z = lr[1].transform(lr[0].transform(Xn.values))
        self.contrib = pd.DataFrame(0.5 * (sv + z * lr[2].coef_[0] * (p_lr * (1 - p_lr))[:, None]), index=X.index, columns=self.feats)
        X["motivos"] = [self._motivos(i, X.loc[i]) for i in X.index]
        orden = X.sort_values("probabilidad", ascending=False).index
        X = X.loc[orden].reset_index(drop=True)
        self.contrib = self.contrib.loc[orden].reset_index(drop=True)
        X["rank"] = np.arange(1, len(X) + 1)
        n = len(X)
        X["segmento"] = np.select([X["rank"] <= np.ceil(0.2 * n), X["rank"] <= np.ceil(0.4 * n)],
                                  ["Alto: actuar antes del vencimiento", "Medio: recordatorio"], "Bajo: seguimiento normal")
        X["dia_contacto"] = (X.fexp - pd.Timedelta(days=2)).clip(lower=CORTE_E2 + pd.Timedelta(days=1))
        X["accion"] = np.where(X.segmento.str.startswith("Alto"),
                               np.where(X.posicion == 1, "Llamar antes del vencimiento (vence esta semana)",
                                        "Llamar la próxima semana, 2 días antes"),
                               np.where(X.segmento.str.startswith("Medio"), "Recordatorio por WhatsApp 2 días antes",
                                        "Recordatorio automático"))
        return X

    def _motivos(self, i, x, k=3):
        c = self.contrib.loc[i].sort_values(ascending=False)
        fr = [frase(f, x[f]) for f in c.index[:7] if c[f] > 0.005]
        return [f for f in fr if f][:k]

    def explicacion(self, fila_idx, k=8):
        c = self.contrib.loc[fila_idx]
        c = c.reindex(c.abs().sort_values(ascending=False).index)[:k]
        return pd.DataFrame({"variable": [nombre(i) for i in c.index], "aporte_pts": 100 * c.values})

    def csv_entrega(self, pred, path=DATA / "predicciones_cuota.csv"):
        t = pd.read_csv(PLANTILLA_CUOTA, encoding="utf-8-sig", parse_dates=["fecha_esperada"])
        p = pred.set_index(["cli", "n"]).probabilidad
        t["probabilidad"] = [round(float(p.loc[(c, n)]), 6) for c, n in zip(t.codigo_cliente, t.n_cuota)]
        assert t.probabilidad.notna().all() and len(t) == 702
        t["fecha_esperada"] = t.fecha_esperada.dt.strftime("%Y-%m-%d")
        t.to_csv(path, index=False)
        return path, t

    @classmethod
    def cargar_o_entrenar(cls, usar_gps=True):
        f = CACHE if usar_gps else CACHE.with_name("modelo_cuota_sin_gps.joblib")
        if f.exists():
            return joblib.load(f)
        M = cls(usar_gps).entrenar()
        M.pred = M.predecir()
        f.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(M, f, compress=3)
        return M
