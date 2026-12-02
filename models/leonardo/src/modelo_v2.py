"""Modelo v2: mismo nucleo validado (ensamble RF + LogReg) con
- explicacion por contrato (SHAP del Random Forest + aporte lineal de la LogReg, en puntos de probabilidad),
- confianza (acuerdo entre los dos modelos del ensamble),
- riesgo de la semana anterior (deteccion temprana de contratos que empeoran),
- predicciones walk-forward guardadas (curva de ganancia para la capa de negocio),
- cache en disco por regla de negocio (arranque instantaneo de la app).
"""
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from config import Rules
from data import panel, features_pagos
from experiment import modelos, captura_top
from modelo import Modelo, NOMBRES, frase, nombre, DATA, MODELO

CACHE = DATA / "cache_v2"
VERSION = "v2.0"


def regla_rapida(X):
    """Linea base sin ML (lo que hace hoy un analista)."""
    return X["racha_grave"].fillna(0).values * 10 + X["abiertas"].fillna(0).values * 5 + X["atr_ult"].fillna(0).values / 10


class ModeloV2(Modelo):
    def __init__(self, r: Rules = None):
        super().__init__(r, usar_gps=False)  # con las 498 unidades el GPS no mejora la captura (ver experimento)

    # ---------- entrenamiento + validacion con predicciones guardadas ----------
    def entrenar(self, validar=True):
        super().entrenar(validar=validar)
        self.oof = self._walk_forward_oof() if validar else None
        return self

    def _walk_forward_oof(self):
        """Predicciones fuera de muestra (walk-forward estricto) para la curva de ganancia."""
        P, r = self.P.copy(), self.r
        P[self.feats] = P[self.feats].astype(float).fillna(-1)
        gap = pd.Timedelta(days=r.horizonte_dias + r.umbral_dias)
        out = []
        for T in sorted(P.corte.unique()):
            tr, te = P[P.corte + gap <= T], P[P.corte == T]
            if tr.y.nunique() < 2 or len(te) == 0:
                continue
            m = modelos()[MODELO]().fit(tr[self.feats], tr.y)
            out.append(pd.DataFrame({"cli": te.cli.values, "corte": T, "y": te.y.values,
                                     "p": m.predict_proba(te[self.feats])[:, 1],
                                     "regla": regla_rapida(self.P.loc[te.index])}))
        return pd.concat(out, ignore_index=True) if out else None

    def curva_ganancia(self):
        """% de atrasos capturados segun el % de contratos contactados (modelo, regla simple, azar)."""
        if self.oof is None:
            return None
        filas = []
        for frac in np.linspace(0.05, 1, 20):
            for col, nom in (("p", "Modelo v2"), ("regla", "Regla simple")):
                caps = [captura_top(g.y.reset_index(drop=True), g[col].values, frac) for _, g in self.oof.groupby("corte")]
                filas.append({"contactados": frac, "capturados": float(np.mean(caps)), "metodo": nom})
            filas.append({"contactados": frac, "capturados": frac, "metodo": "Al azar"})
        return pd.DataFrame(filas)

    # ---------- prediccion enriquecida ----------
    def predecir(self, corte=None):
        corte = corte or self.r.corte_final
        out = super().predecir(corte)
        X = out[self.feats].astype(float).fillna(-1)
        rf, lr = self.m.named_estimators_["rf"], self.m.named_estimators_["lr"]
        p_rf, p_lr = rf.predict_proba(X)[:, 1], lr.predict_proba(X)[:, 1]
        dif = np.abs(p_rf - p_lr)
        out["confianza"] = np.select([dif < 0.15, dif < 0.30], ["Alta", "Media"], "Baja")
        # explicacion: SHAP (RF, en probabilidad) + aporte lineal de la LogReg llevado a probabilidad
        Ximp = rf[0].transform(X.values)
        sv = shap.TreeExplainer(rf[-1]).shap_values(Ximp)
        sv = sv[:, :, 1] if np.ndim(sv) == 3 else (sv[1] if isinstance(sv, list) else sv)
        z = lr[1].transform(lr[0].transform(X.values))
        c_lr = z * lr[2].coef_[0] * (p_lr * (1 - p_lr))[:, None]
        self.contrib = pd.DataFrame(0.5 * (sv + c_lr), index=out.index, columns=self.feats)
        out["motivos"] = [self._motivos(out.loc[i]) for i in out.index]
        # semana anterior (deteccion temprana)
        prev = super().predecir(corte - pd.Timedelta(days=7))
        out["prob_semana_ant"] = prev.probabilidad.reindex(out.index)
        out["cambio_pts"] = 100 * (out.probabilidad - out.prob_semana_ant)
        out["accion"] = [self._accion(out.loc[i]) for i in out.index]
        return out

    def _motivos(self, x, k=3):
        c = self.contrib.loc[x.name].sort_values(ascending=False)
        fr = [frase(f, x[f]) for f in c.index[:6] if c[f] > 0.005]
        return [f for f in fr if f][:k]

    def explicacion(self, cli, k=8):
        """Aportes al riesgo de un contrato, en puntos porcentuales."""
        c = self.contrib.loc[cli]
        c = c.reindex(c.abs().sort_values(ascending=False).index)[:k]
        return pd.DataFrame({"variable": [nombre(i) for i in c.index], "aporte_pts": 100 * c.values})

    @staticmethod
    def _accion(x):
        """Accion de cobranza sugerida (reglas explicables sobre los motivos)."""
        alto, medio = x.segmento.startswith("Alto"), x.segmento.startswith("Medio")
        if alto and (x.abiertas >= 2 or x.racha_grave >= 3):
            return "Llamada hoy + proponer fraccionar lo vencido"
        if alto:
            return "Llamada hoy antes del vencimiento"
        if pd.notna(x.cambio_pts) and x.cambio_pts >= 15:
            return "Contacto preventivo: su riesgo subió esta semana"
        if medio:
            return "Recordatorio por WhatsApp 2 días antes"
        return "Recordatorio automático"

    # ---------- cache ----------
    @staticmethod
    def _clave(r):
        s = json.dumps({"u": r.umbral_dias, "h": r.horizonte_dias, "refi": r.refinanciada_es_impaga, "v": VERSION})
        return hashlib.md5(s.encode()).hexdigest()[:10]

    @classmethod
    def cargar_o_entrenar(cls, r: Rules = None):
        r = r or Rules()
        CACHE.mkdir(parents=True, exist_ok=True)
        f = CACHE / f"modelo_{cls._clave(r)}.joblib"
        if f.exists():
            return joblib.load(f)
        M = cls(r).entrenar()
        M.pred = M.predecir()
        joblib.dump(M, f, compress=3)
        return M
