"""Resultados con las 498 unidades (solo pagos) + robustez ante cambios de regla."""
import time
import pandas as pd
from config import Rules
from data import cargar, panel
from experiment import evaluar, resumen

d = cargar("../millennium-cuotas-y-pagos-1nov.xlsx")
r = Rules()
P = panel(d, r)
feats = [c for c in P.columns if c not in ("cli", "y", "corte")]
R = evaluar(P, feats, r)
base = resumen(R)
print(base)

esc = {
    "Base: >=7 dias en 14 dias": Rules(),
    "Umbral baja a 5 dias": Rules(umbral_dias=5),
    "Umbral sube a 10 dias": Rules(umbral_dias=10),
    "Horizonte baja a 7 dias": Rules(horizonte_dias=7),
    "Refinanciada cuenta como impaga": Rules(refinanciada_es_impaga=True),
}
filas = []
for k, rr in esc.items():
    t0 = time.time()
    Pk = panel(d, rr)
    Rk = evaluar(Pk, feats, rr)
    s = resumen(Rk).reset_index()
    s["escenario"], s["prevalencia"], s["seg_total"] = k, Pk.y.mean(), time.time() - t0
    filas.append(s)
E = pd.concat(filas)
print(E.pivot_table(index="modelo", columns="escenario", values="captura20").round(3))
pd.to_pickle(dict(R=R, base=base, E=E, n=len(P), prev=P.y.mean(), cortes=sorted(P.corte.unique())),
             "../data/resultados_pagos.pkl")
