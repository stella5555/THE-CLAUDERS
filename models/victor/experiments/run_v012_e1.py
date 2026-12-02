"""v012, Entregable 1 report-only run: do the survival / ordinal / Markov ideas move the contract-level model?

Reference = v001 `pay_lgbm` (payments only, top-14 features, the E1 official model family). Installment-level
learners (hazard, multiclass, Tweedie, plain binary control) are trained on the window installments of the
E1 folds (``Refinanciada`` and unobservable installments excluded from training, all window installments scored)
and aggregated to the contract as ``1 - prod(1 - p_i)`` (the Tweedie expected days are summed instead). The Markov chain is aggregated the same way. Nothing here
touches ``final.py`` or the official ``submission.csv``.

Run: ``uv run python -m models.victor.experiments.run_v012_e1`` (a few minutes, writes to ``$OUTPUT_DIR``).
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

from eval import config

from .. import backtest, installment as inst, labels, markov_features as MK, paths, settings
from ..features import PAY_PREFIX
from ..gps_daily import build_gps_daily
from . import hazard as HZ
from .run_v011 import SEED_SETS, cols_of, fit_lgbm, rank_avg

warnings.filterwarnings("ignore")
KEY = "client_code"
REF = "e1_ref_pay_lgbm"
CONS = ("2026-10-04", "2026-10-11")
K = settings.TOP_K_PAY


def agg_noisy_or(p: np.ndarray, clients: np.ndarray) -> pd.Series:
    s = pd.Series(1.0 - np.asarray(p), index=clients)
    return 1.0 - s.groupby(level=0).prod()


def load_e1():
    out = paths.output_dir()
    cache = out / "tables_v012_e1.pkl"
    cuotas = labels.load_cuotas()
    if cache.exists():
        return cuotas, pd.read_pickle(cache)
    gps = build_gps_daily()
    tables = backtest.build_fold_tables(cuotas, gps)
    folds = {}
    for a, (X, y) in tables.items():
        if not len(y):
            continue
        w = labels.installment_labels(cuotas, a)
        w = w[w[KEY].isin(y.index)].reset_index(drop=True)
        F = inst.build_e2_features(a, cuotas, gps, w).reset_index()
        F["due_date"] = w["due_date"].to_numpy()
        F["lab"] = w["label"].to_numpy()
        F["refin"] = w["is_refinanced"].to_numpy()
        mk = MK.build_mk_features(a, cuotas, w).reset_index()
        F = F.merge(mk, on=[KEY, "installment_no"], how="left", validate="1:1")
        known = F["lab"].notna() & ~F["refin"]
        Ft = F[known].reset_index(drop=True)
        yi = Ft["lab"].to_numpy().astype(int)
        oc = HZ.outcomes(Ft, yi, cuotas)
        # contract-level Markov block: noisy-or of the step-wise p7, first-step p7 and the last state
        g = F.groupby(KEY)
        mkc = pd.DataFrame({"mkc_p_any": 1.0 - g["mk_p7"].apply(lambda s: float(np.prod(1.0 - s.fillna(s.median())))),
                            "mkc_p_pop": 1.0 - g["mk_pop_p7"].apply(lambda s: float(np.prod(1.0 - s.fillna(s.median())))),
                            "mkc_s0": g["mk_s0"].first(), "mkc_stay": g["mk_stay"].first(), "mkc_n_trans": g["mk_n_trans"].first()})
        folds[a] = {"X": X.join(mkc), "y": y, "F": F, "Ft": Ft, "yi": yi, "oc": oc}
    pd.to_pickle(folds, cache)
    return cuotas, folds


def scores(tr, te, seeds) -> dict[str, np.ndarray]:
    Xtr, ytr = tr["X"], tr["y"].to_numpy().astype(int)
    Xte = te["X"]
    P = cols_of(Xtr, (PAY_PREFIX,))
    MKc = cols_of(Xtr, ("mkc_",))
    out = {REF: fit_lgbm(Xtr, ytr, Xte, P, K, seeds)}
    out["e1_s3_feat"] = fit_lgbm(Xtr, ytr, Xte, P + MKc, K, seeds)
    med = Xtr["mkc_p_any"].median()
    out["e1_s3_markov"] = Xte["mkc_p_any"].fillna(med).to_numpy()
    out["e1_s3_pop"] = Xte["mkc_p_pop"].fillna(Xtr["mkc_p_pop"].median()).to_numpy()
    out["e1_s4_ref_s3_75"] = rank_avg(out[REF], out["e1_s3_markov"], w=[0.75, 0.25])
    # installment-level learners: train on the pooled training installments of the training folds
    Ftr = pd.concat([f["Ft"] for f in tr["parts"]], ignore_index=True)
    ytri = np.concatenate([f["yi"] for f in tr["parts"]])
    otr = pd.concat([f["oc"] for f in tr["parts"]], ignore_index=True)
    Fte = te["F"]
    cols = cols_of(Ftr, (PAY_PREFIX, inst.INST_PREFIX))
    cl = Fte[KEY].to_numpy()
    agg = lambda p: agg_noisy_or(p, cl).reindex(Xte.index).to_numpy()  # noqa: E731
    out["e1_ctl_inst_lgbm"] = agg(fit_lgbm(Ftr, ytri, Fte, cols, K, seeds))
    out["e1_s1_hazard"] = agg(HZ.fit_hazard(Ftr, ytri, otr["event_day"].to_numpy(), Fte, cols, K, seeds, n_estimators=400))
    mc = HZ.fit_multiclass(Ftr, ytri, otr["bucket"].to_numpy(), Fte, cols, K, seeds)
    out["e1_s2a_mc_p7"] = agg(mc["p7"])
    out["e1_s2c_tweedie"] = pd.Series(HZ.fit_tweedie(Ftr, ytri, otr["dl14"].to_numpy(), Fte, cols, K, seeds), index=cl).groupby(level=0).sum().reindex(Xte.index).to_numpy()
    out["e1_s4_ref_s1"] = rank_avg(out[REF], out["e1_s1_hazard"])
    out["e1_s4_ref_s2a"] = rank_avg(out[REF], out["e1_s2a_mc_p7"])
    return out


def run(n_boot=settings.N_BOOT):
    t0 = time.time()
    outdir = paths.output_dir()
    cuotas, folds = load_e1()
    all_folds = [a for a in settings.ALL_FOLDS if a in folds]
    preds = {k: [] for k in SEED_SETS}
    for T in settings.TEST_FOLDS:
        train = [a for a in all_folds if a < T]
        tr = {"X": pd.concat([folds[a]["X"] for a in train]), "y": pd.concat([folds[a]["y"] for a in train]),
              "parts": [folds[a] for a in train]}
        te = folds[T]
        for name, seeds in SEED_SETS.items():
            sc = scores(tr, te, seeds)
            df = pd.DataFrame({KEY: te["X"].index, "fold": pd.Timestamp(T), "y": te["y"].to_numpy().astype(int)})
            df["had_open_delay"] = (te["X"]["pay_n_open_ge_delay"].fillna(0) > 0).to_numpy()
            for k, v in sc.items():
                df[k] = v
            preds[name].append(df)
            print(f"[v012 e1] fold {T} seed set {name} {time.time() - t0:.0f}s", flush=True)
    preds = {k: pd.concat(v, ignore_index=True) for k, v in preds.items()}
    for k, v in preds.items():
        v.to_parquet(outdir / f"v012_e1_predictions_{k}.parquet", index=False)
    return preds


def summarize(preds, n_boot=settings.N_BOOT):
    outdir = paths.output_dir()
    A = preds["A"]
    models = [c for c in A.columns if c not in (KEY, "fold", "y", "had_open_delay")]
    fmt = lambda d: d.date().isoformat()  # noqa: E731
    cons = lambda df: df[df["fold"].map(fmt).isin(CONS)]  # noqa: E731
    tabs = {n: (backtest.metrics_table(d, models, "all"), backtest.metrics_table(cons(d), models, "all")) for n, d in preds.items()}
    ci_c = backtest.bootstrap(cons(A), models, REF, "all", n_boot)
    ci_a = backtest.bootstrap(A, models, REF, "all", n_boot)
    rows = []
    for m in models:
        r = {"model": m}
        for tag, tab in (("pooled", tabs["A"][0]), ("cons", tabs["A"][1])):
            p = tab[(tab["model"] == m) & (tab["fold"] == "pooled")].iloc[0]
            r.update({f"cap_{tag}": p["captured"], f"pos_{tag}": p["positives"], f"recall_{tag}": p["recall"], f"auc_{tag}": p["auc"]})
        for f in ("2026-10-04", "2026-10-11", "2026-10-18"):
            r[f"cap_{f[5:]}"] = tabs["A"][0][(tabs["A"][0]["model"] == m) & (tabs["A"][0]["fold"] == f)].iloc[0]["captured"]
        for s in SEED_SETS:
            ma, mc = tabs[s]
            r[f"cap_cons_{s}"] = mc[(mc["model"] == m) & (mc["fold"] == "pooled")]["captured"].iloc[0]
            r[f"cap_pooled_{s}"] = ma[(ma["model"] == m) & (ma["fold"] == "pooled")]["captured"].iloc[0]
        for tag, ci in (("cons", ci_c), ("all", ci_a)):
            q = ci[(ci["model"] == m) & (ci["fold"] == "pooled") & (ci["metric"] == "d_recall")]
            r[f"d_{tag}_lo"], r[f"d_{tag}_hi"] = (float(q["lo"].iloc[0]), float(q["hi"].iloc[0])) if len(q) else (np.nan, np.nan)
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(outdir / "v012_e1_results.csv", index=False)
    return res


if __name__ == "__main__":
    import sys
    out = paths.output_dir()
    preds = ({k: pd.read_parquet(out / f"v012_e1_predictions_{k}.parquet") for k in SEED_SETS}
             if "--summary-only" in sys.argv else run())
    res = summarize(preds)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(res[["model", "cap_10-04", "cap_10-11", "cap_10-18", "cap_pooled", "auc_pooled", "cap_cons", "recall_cons", "auc_cons",
               "cap_cons_A", "cap_cons_B", "cap_cons_C"]].round(4).to_string())
