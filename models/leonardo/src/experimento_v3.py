"""Experimento v3 (Entregable 2, por cuota): ¿hay que cambiar la logica? ¿sirve la semana extra de GPS?

Configuraciones (mismas cuotas de prueba, recall@20% por corte):
 A. Sin ajustar: el modelo por CONTRATO de la v2 (regla original, toda la cartera) asignado a sus 2 cuotas.
 B. Modelo por CUOTA, poblacion al dia, solo pagos.
 C. B + GPS hasta el corte.
 D. B + GPS hasta corte+7 (la semana extra que permite el anuncio) + variables de esa semana.
 E. D con LightGBM.
Validacion walk-forward: para evaluar el corte T solo se entrena con filas cuyo desenlace se conocia en T.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from config import Rules
from data import cargar, panel
from experiment import modelos, captura_top, SEED
from cuota import panel_cuota, GPSTabla, tabla_gps, COLS_CUOTA, FECHA_DATOS

d = cargar("../millennium-cuotas-y-pagos-1nov.xlsx")
cli_code = d.groupby("cli").code.first()
G0 = GPSTabla(cli_code, tabla_gps(False))

P_pag = panel_cuota(d)
P_c = panel_cuota(d, gps=G0, gps_dias_extra=0)
P_d = panel_cuota(d, gps=G0, gps_dias_extra=7)
base = [c for c in P_pag.columns if c not in ("cli", "code", "fexp", "npag", "f1", "fcomp", "d1", "atraso", "com", "corte", "y")]
gps0 = [c for c in P_c.columns if c.startswith("gps_")]
post = [c for c in P_d.columns if c.startswith("post_")]
print("filas", len(P_pag), "| variables pagos+cuota", len(base), "gps", len(gps0), "semana post", len(post))

# A: modelo por contrato (regla original, toda la cartera)
Pk = panel(d, Rules())
fk = [c for c in Pk.columns if c not in ("cli", "y", "corte")]

ens = modelos()["Ensamble RF+LogReg"]
def lgbm():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=30, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.7, reg_lambda=2, random_state=SEED, verbose=-1)

configs = {"B. Por cuota, solo pagos": (P_pag, base, ens),
           "C. Por cuota + GPS hasta el corte": (P_c, base + gps0, ens),
           "D. Por cuota + GPS hasta corte+7": (P_d, base + gps0 + post, ens),
           "E. D con LightGBM": (P_d, base + gps0 + post, lgbm)}

cortes_test = [pd.Timestamp(x) for x in ("2026-09-27", "2026-10-04", "2026-10-11")]
filas = []
for T in cortes_test:
    # A
    trk = Pk[Pk.corte + pd.Timedelta(days=21) <= T]
    mk = ens().fit(trk[fk].astype(float).fillna(-1), trk.y)
    tek = Pk[Pk.corte == T].set_index("cli")
    # el modelo por contrato puntua a TODA la cartera; se evalua sobre las cuotas de la poblacion al dia
    from data import features_pagos
    Xall = features_pagos(d, T)[fk].astype(float).fillna(-1)
    pk = pd.Series(mk.predict_proba(Xall)[:, 1], index=Xall.index)
    te_ref = P_pag[P_pag.corte == T]
    sA = pk.reindex(te_ref.cli).values
    filas.append(dict(config="A. Sin ajustar (modelo por contrato v2)", corte=T, recall20=captura_top(te_ref.y.reset_index(drop=True), sA),
                      auc=roc_auc_score(te_ref.y, sA)))
    for nombre, (P, feats, mkf) in configs.items():
        tr = P[(P.fexp + pd.Timedelta(days=7) <= T) & (P.corte + pd.Timedelta(days=7) <= T)]  # desenlace y GPS conocidos en T
        te = P[P.corte == T]
        m = mkf().fit(tr[feats].astype(float).fillna(-1), tr.y)
        p = m.predict_proba(te[feats].astype(float).fillna(-1))[:, 1]
        filas.append(dict(config=nombre, corte=T, recall20=captura_top(te.y.reset_index(drop=True), p), auc=roc_auc_score(te.y, p)))
    print("listo", T.date())

R = pd.DataFrame(filas)
S = R.groupby("config")[["recall20", "auc"]].agg(["mean", "min"]).round(3)
print(S.to_string())

# importancia de la semana extra (modelo D entrenado con todo)
P = P_d
m = ens().fit(P[base + gps0 + post].astype(float).fillna(-1), P.y)
imp = pd.Series(m.named_estimators_["rf"][-1].feature_importances_, index=base + gps0 + post).sort_values(ascending=False)
print("\nTop variables (RF, modelo D):\n", imp.head(15).round(3).to_string())
uni = {c: roc_auc_score(P.y, P[c].fillna(P[c].median())) for c in post if P[c].notna().sum() > 100}
print("\nAUC univariado semana post:", {k: round(v, 3) for k, v in uni.items()})
pd.to_pickle(dict(R=R, S=S, imp=imp, uni=uni, n=len(P_pag), prev=P_pag.y.mean()), "../data/resultados_v3.pkl")
