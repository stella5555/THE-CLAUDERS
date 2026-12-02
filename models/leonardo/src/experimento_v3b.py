"""Confirmacion v3: validacion agrupada por contrato (todas las semanas) + GPS compacto."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from data import cargar
from experiment import modelos, captura_top
from cuota import panel_cuota, GPSTabla, tabla_gps

d = cargar("../millennium-cuotas-y-pagos-1nov.xlsx")
G0 = GPSTabla(d.groupby("cli").code.first(), tabla_gps(False))
P = panel_cuota(d, gps=G0, gps_dias_extra=7)
excl = ("cli", "code", "fexp", "npag", "f1", "fcomp", "d1", "atraso", "com", "corte", "y")
base = [c for c in P.columns if c not in excl and not c.startswith(("gps_", "post_"))]
gps = [c for c in P.columns if c.startswith("gps_")]
post = [c for c in P.columns if c.startswith("post_")]
compacto = ["post_ratio_km", "post_frac_noche", "gps_frac_noche_w1", "gps_ratio_km", "post_dias_sin_senal"]
sets = {"B. Solo pagos": base, "D. + GPS completo (semana extra)": base + gps + post, "F. + GPS compacto (5 senales)": base + compacto}
ens = modelos()["Ensamble RF+LogReg"]
X = P.copy()
filas = []
for rep in range(3):
    clis = X.cli.unique(); rng = np.random.RandomState(rep)
    fold = X.cli.map(dict(zip(clis, rng.permutation(len(clis)) % 5)))
    for nombre, f in sets.items():
        pred = pd.Series(index=X.index, dtype=float)
        for k in range(5):
            tr, te = X[fold != k], X[fold == k]
            pred[te.index] = ens().fit(tr[f].astype(float).fillna(-1), tr.y).predict_proba(te[f].astype(float).fillna(-1))[:, 1]
        rec = np.mean([captura_top(g.y.reset_index(drop=True), pred[g.index].values) for _, g in X.groupby("corte")])
        filas.append(dict(set=nombre, rep=rep, recall20=rec, auc=roc_auc_score(X.y, pred)))
R = pd.DataFrame(filas)
print(R.groupby("set")[["recall20", "auc"]].agg(["mean", "std"]).round(4).to_string())
pd.to_pickle(R, "../data/resultados_v3b.pkl")
