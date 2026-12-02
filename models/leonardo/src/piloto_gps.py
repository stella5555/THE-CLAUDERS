"""Piloto: ¿el GPS mejora la prediccion frente a solo pagos? (unidades con GPS descargado)

1) Prueba de la hipotesis: ¿cambia el uso del vehiculo antes del atraso? (AUC de cada senal sola)
2) Modelos: solo pagos vs pagos+GPS, mismas filas, validacion temporal estricta
   + validacion agrupada por contrato (mas estable con pocos datos).
"""
import json, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from config import Rules
from data import cargar, panel
from experiment import evaluar, resumen, modelos, captura_top
from gps_features import GPSFeatures

r = Rules()
d = cargar("../millennium-cuotas-y-pagos-1nov.xlsx")
cli_code = d.groupby("cli").code.first()
G = GPSFeatures(cli_code)
con_gps = G.disponibles()
print(f"Unidades con GPS: {len(con_gps)}")
d = d[d.cli.isin(con_gps)]
G.cli_code = cli_code.loc[con_gps]

P = panel(d, r, extra=G)
pag = [c for c in P.columns if c not in ("cli", "y", "corte") and not c.startswith("gps_")]
gps = [c for c in P.columns if c.startswith("gps_")]
gps_c = ["gps_ratio_km", "gps_delta_trabajados", "gps_frac_trabajados_base", "gps_km_dia_base", "gps_racha_parado", "gps_dias_sin_senal_w1"]
print(f"Filas: {len(P)}  positivos: {P.y.mean():.3f}  features pagos={len(pag)} gps={len(gps)}")
P.to_pickle("../data/panel_piloto.pkl")

# 1) Hipotesis: AUC univariado de cada senal GPS (0.5 = no sirve; lejos de 0.5 = sirve)
hip = []
for c in gps:
    s = P[[c, "y"]].dropna()
    if s[c].nunique() > 1 and s.y.nunique() > 1:
        a = roc_auc_score(s.y, s[c])
        hip.append(dict(senal=c, auc=a, fuerza=abs(a - 0.5), media_atraso=s[s.y == 1][c].mean(),
                        media_al_dia=s[s.y == 0][c].mean(), n=len(s)))
H = pd.DataFrame(hip).sort_values("fuerza", ascending=False)
print("\n== Hipotesis: senales GPS solas ==\n", H.round(3).to_string(index=False))

# 2a) Walk-forward estricto
res = {}
for nombre, feats in (("solo_pagos", pag), ("pagos_gps", pag + gps), ("pagos_gps_compacto", pag + gps_c)):
    R = evaluar(P, feats, r, incluir_baselines=(nombre == "solo_pagos"))
    R["set"] = nombre
    res[nombre] = R
W = pd.concat(res.values())
print("\n== Walk-forward estricto ==\n", W.groupby(["set", "modelo"]).captura20.mean().unstack(0).round(3))

# 2b) Validacion agrupada por contrato (5 folds x 3 repeticiones), captura por corte y promedio
filas = []
Pn = P.copy()
Pn[pag + gps] = Pn[pag + gps].astype(float).fillna(-1)
for rep in range(3):
    clis = Pn.cli.unique()
    rng = np.random.RandomState(rep)
    grupo = dict(zip(clis, rng.permutation(len(clis)) % 5))
    Pn["fold"] = Pn.cli.map(grupo)
    for nombre, feats in (("solo_pagos", pag), ("pagos_gps", pag + gps), ("pagos_gps_compacto", pag + gps_c)):
        for mn, mk in modelos().items():
            pred = pd.Series(index=Pn.index, dtype=float)
            for k in range(5):
                tr, te = Pn[Pn.fold != k], Pn[Pn.fold == k]
                pred[te.index] = mk().fit(tr[feats], tr.y).predict_proba(te[feats])[:, 1]
            caps = [captura_top(g.y, pred[g.index].values) for _, g in Pn.groupby("corte")]
            filas.append(dict(set=nombre, modelo=mn, rep=rep, captura20=np.mean(caps), auc=roc_auc_score(Pn.y, pred)))
C = pd.DataFrame(filas)
print("\n== Validacion agrupada por contrato ==\n", C.groupby(["modelo", "set"])[["captura20", "auc"]].mean().unstack(1).round(3))

pd.to_pickle(dict(H=H, W=W, C=C, n_unidades=len(con_gps), n_filas=len(P), prev=P.y.mean()), "../data/resultados_piloto.pkl")
