"""Banco de pruebas: compara modelos con validacion temporal estricta.

Validacion walk-forward ESTRICTA: para evaluar en el corte T solo se entrena con
cortes cuya etiqueta ya era conocida en T (corte + horizonte + umbral <= T),
igual que en produccion (modelo final: cortes <= 11 oct, predice al 1 nov).
Metrica principal = captura en top 20% (como 'default rate captured at 4%' de AMEX).
"""
import time, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier
from interpret.glassbox import ExplainableBoostingClassifier

warnings.filterwarnings("ignore")
SEED = 42


def captura_top(y, s, frac=0.20):
    k = int(np.ceil(frac * len(y)))
    idx = np.argsort(-s, kind="stable")[:k]
    return y.iloc[idx].sum() / max(y.sum(), 1)


def modelos():
    imp = lambda: SimpleImputer(strategy="median")
    m = {
        "LogReg": lambda: make_pipeline(imp(), StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)),
        "RandomForest": lambda: make_pipeline(imp(), RandomForestClassifier(400, min_samples_leaf=10, n_jobs=-1, random_state=SEED)),
        "HistGB": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=SEED),
        "LightGBM": lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=20,
                                               subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                                               random_state=SEED, verbose=-1),
        "XGBoost": lambda: xgb.XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8,
                                             colsample_bytree=0.7, min_child_weight=5, reg_lambda=1.0, random_state=SEED,
                                             eval_metric="logloss"),
        "CatBoost": lambda: CatBoostClassifier(iterations=400, learning_rate=0.03, depth=4, l2_leaf_reg=5,
                                               random_seed=SEED, verbose=0),
        "EBM": lambda: ExplainableBoostingClassifier(interactions=5, outer_bags=8, random_state=SEED),
    }
    from sklearn.ensemble import VotingClassifier
    m["Ensamble RF+LogReg"] = lambda: VotingClassifier([("rf", m["RandomForest"]()), ("lr", m["LogReg"]())], voting="soft")
    return m


def baselines(X):
    """Reglas sin ML (lo que hace hoy un analista)."""
    return {
        "Regla: atraso ultima cuota": X["atr_ult"].fillna(0).values + 0.01 * X["abiertas"].values,
        "Regla: racha+abiertas": X["racha_grave"].values * 10 + X["abiertas"].values * 5 + X["atr_ult"].fillna(0).values / 10,
    }


def evaluar(P, feats, r, cortes_test=None, incluir_baselines=True, modelos_sel=None):
    P = P.copy()
    P[feats] = P[feats].astype(float).fillna(-1)  # -1 = sin historia suficiente
    cortes = sorted(P.corte.unique())
    gap = pd.Timedelta(days=r.horizonte_dias + r.umbral_dias)
    cortes_test = cortes_test or [c for c in cortes if any(t + gap <= c for t in cortes)]
    res = []
    for T in cortes_test:
        tr = P[P.corte + gap <= T]
        te = P[P.corte == T]
        if tr.y.nunique() < 2 or len(te) == 0:
            continue
        if incluir_baselines:
            for nombre, s in baselines(te).items():
                res.append(dict(modelo=nombre, corte=T, n_train=0, captura20=captura_top(te.y, s),
                                auc=roc_auc_score(te.y, s), brier=np.nan, seg=0))
        for nombre, mk in modelos().items():
            if modelos_sel and nombre not in modelos_sel:
                continue
            t0 = time.time()
            m = mk().fit(tr[feats], tr.y)
            p = m.predict_proba(te[feats])[:, 1]
            res.append(dict(modelo=nombre, corte=T, n_train=len(tr), captura20=captura_top(te.y, p),
                            auc=roc_auc_score(te.y, p), brier=brier_score_loss(te.y, p), seg=time.time() - t0))
    return pd.DataFrame(res)


def resumen(R):
    s = R.groupby("modelo").agg(captura20=("captura20", "mean"), captura20_min=("captura20", "min"),
                                 auc=("auc", "mean"), brier=("brier", "mean"), seg=("seg", "mean"))
    return s.sort_values("captura20", ascending=False).round(3)
