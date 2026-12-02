"""Experimento v1 vs v2: mismas filas, validacion walk-forward estricta + agrupada por contrato."""
import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss
import lightgbm as lgb
from config import Rules
from data import cargar, panel
from experiment import modelos, captura_top, SEED
from features_v2 import ExtraV2

r = Rules()
d = cargar("../millennium-cuotas-y-pagos-1nov.xlsx")
P = panel(d, r, extra=ExtraV2(d))
v1 = ["n_cuota", "atr_ult", "atr_penult", "atr_media", "atr_max", "atr_std", "n_graves", "frac_graves", "abiertas",
      "parciales", "d1_media", "n_hist", "atr_media_u2", "graves_u2", "atr_media_u4", "graves_u4", "tendencia_atr",
      "racha_grave", "pago_adelantado", "dow_venc"]
v2 = [c for c in P.columns if c not in ("cli", "y", "corte")]
print("filas", len(P), "variables v1", len(v1), "v2", len(v2))

M = modelos()
def ens3():
    return VotingClassifier([("rf", M["RandomForest"]()), ("lr", M["LogReg"]()),
                             ("gb", lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=6, min_child_samples=30,
                                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=2,
                                                       random_state=SEED, verbose=-1))], voting="soft")
def rf_lr_ext():
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    return VotingClassifier([("rf", M["RandomForest"]()), ("lr", M["LogReg"]()),
                             ("et", make_pipeline(SimpleImputer(strategy="median"),
                                                  ExtraTreesClassifier(500, min_samples_leaf=8, n_jobs=-1, random_state=SEED)))],
                            voting="soft")
def calibrado():
    return CalibratedClassifierCV(M["Ensamble RF+LogReg"](), method="sigmoid", cv=3)

class EnsPeso:
    """RF + LogReg (promedio de probabilidades) que acepta pesos por fila."""
    def fit(self, X, y, sample_weight=None):
        self.rf, self.lr = M["RandomForest"](), M["LogReg"]()
        self.rf.fit(X, y, randomforestclassifier__sample_weight=sample_weight)
        self.lr.fit(X, y, logisticregression__sample_weight=sample_weight)
        return self
    def predict_proba(self, X):
        return (self.rf.predict_proba(X) + self.lr.predict_proba(X)) / 2

configs = {
    "v1: ensamble, 20 variables": (M["Ensamble RF+LogReg"], v1, False),
    "v2: ensamble, variables v2": (M["Ensamble RF+LogReg"], v2, False),
    "v2: ensamble + peso a cortes recientes": (EnsPeso, v2, True),
    "v2: RF+LogReg+LightGBM": (ens3, v2, False),
    "v2: RF+LogReg+ExtraTrees": (rf_lr_ext, v2, False),
    "v2: ensamble calibrado": (calibrado, v2, False),
}

def fit(mk, X, y, w=None):
    m = mk()
    if w is None:
        return m.fit(X, y)
    try:
        return m.fit(X, y, sample_weight=w)
    except TypeError:
        return m.fit(X, y)

Pn = P.copy()
Pn[v2] = Pn[v2].astype(float).fillna(-1)
cortes = sorted(Pn.corte.unique())
gap = pd.Timedelta(days=r.horizonte_dias + r.umbral_dias)
filas = []
for nombre, (mk, feats, pesos) in configs.items():
    # walk-forward estricto
    for T in [c for c in cortes if any(t + gap <= c for t in cortes)]:
        tr, te = Pn[Pn.corte + gap <= T], Pn[Pn.corte == T]
        w = None
        if pesos:
            edad = (T - tr.corte).dt.days.values
            w = np.exp(-edad / 21.0)
        p = fit(mk, tr[feats], tr.y, w).predict_proba(te[feats])[:, 1]
        filas.append(dict(config=nombre, val="walk-forward", corte=T, captura20=captura_top(te.y, p),
                          auc=roc_auc_score(te.y, p), brier=brier_score_loss(te.y, p)))
    # agrupada por contrato, 5 folds x 2 repeticiones
    for rep in range(2):
        clis = Pn.cli.unique(); rng = np.random.RandomState(rep)
        grupo = dict(zip(clis, rng.permutation(len(clis)) % 5)); fold = Pn.cli.map(grupo)
        pred = pd.Series(index=Pn.index, dtype=float)
        for k in range(5):
            tr, te = Pn[fold != k], Pn[fold == k]
            pred[te.index] = fit(mk, tr[feats], tr.y).predict_proba(te[feats])[:, 1]
        filas.append(dict(config=nombre, val="agrupada", corte=None,
                          captura20=np.mean([captura_top(g.y, pred[g.index].values) for _, g in Pn.groupby("corte")]),
                          auc=roc_auc_score(Pn.y, pred), brier=brier_score_loss(Pn.y, pred)))
    print("listo:", nombre)

R = pd.DataFrame(filas)
S = R.groupby(["config", "val"])[["captura20", "auc", "brier"]].mean().unstack("val")
print(S.round(4).to_string())
pd.to_pickle(dict(R=R, S=S, v1=v1, v2=v2, n=len(P), prev=P.y.mean()), "../data/resultados_v2.pkl")
