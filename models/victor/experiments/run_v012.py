"""v012: Entregable 2 experiments S1-S4 (discrete-time hazard, ordinal buckets / expected lateness,
Markov roll-rate chain, blends), ideas taken from public Kaggle survival / credit notebooks.

Walk-forward on the E2 folds, paired cluster bootstrap against the v009 model (reference ``ref_v009``,
reproduced exactly), three disjoint seed sets. Run: ``uv run python -m models.victor.experiments.run_v012``
(writes to ``$OUTPUT_DIR``; aggregates and row-level predictions stay in the confidential data folder).
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd

from eval import config
from eval.metrics import recall_at_top_k

from .. import backtest, installment as inst, markov_features as MK, paths, settings
from ..features import GPS_PREFIX, PAY_PREFIX
from . import hazard as HZ
from .run_v011 import BASE_PFX, CONS, SEED_SETS, cols_of, fit_lgbm, load_all, rank_avg

warnings.filterwarnings("ignore")
KEY = "client_code"
REF = "ref_v009"
META = (KEY, "installment_no", "fold", "y", "had_open_delay", "pos", "due_clean")
W_GRID = (1.0, 0.75, 0.5, 0.25)      # weight of the reference in the learned blend


# ----------------------------------------------------------------------------- data
def load_v012():
    """v011 fold tables + the Markov block + the outcome table (days late, event day, bucket) per fold."""
    out = paths.output_dir()
    cuotas, gps_e1, gps_all, folds = load_all()
    cache = out / "tables_v012.pkl"
    if cache.exists():
        return cuotas, gps_e1, gps_all, pd.read_pickle(cache)
    res = {}
    for a, (Z, y) in folds.items():
        mk = MK.build_mk_features(a, cuotas, Z[[KEY, "installment_no"]])
        mk = mk.reset_index()
        Z2 = Z.merge(mk, on=[KEY, "installment_no"], how="left", validate="1:1")
        assert (Z2[KEY].to_numpy() == Z[KEY].to_numpy()).all()
        res[a] = (Z2, y, HZ.outcomes(Z2, y, cuotas))
    pd.to_pickle(res, cache)
    return cuotas, gps_e1, gps_all, res


# ----------------------------------------------------------------------------- scorers
def components(Xtr, ytr, otr, Xte, seeds, mk_cols, B, K) -> dict[str, np.ndarray]:
    """The scorers used inside the learned blend (reference, S1, S2a, S3a)."""
    return {
        REF: fit_lgbm(Xtr, ytr, Xte, B, K, seeds),
        "s1": HZ.fit_hazard(Xtr, ytr, otr["event_day"].to_numpy(), Xte, B, K, seeds, n_estimators=400),
        "s2a": HZ.fit_multiclass(Xtr, ytr, otr["bucket"].to_numpy(), Xte, B, K, seeds)["p7"],
        "s3a": Xte["mk_p7"].fillna(Xte["mk_p7"].median()).to_numpy(),
    }


def _avg_others(comp: dict, names=("s1", "s2a", "s3a")):
    return rank_avg(*[comp[n] for n in names])


def blend_w(comp: dict, w: float) -> np.ndarray:
    return w * pd.Series(comp[REF]).rank(pct=True).to_numpy() + (1 - w) * _avg_others(comp) / 1.0


def _score(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return 0.5 * recall_at_top_k(y, s, config.TOP_FRAC) + 0.5 * roc_auc_score(y, s)


def learn_weight(folds_all, train, tables, seeds, mk_cols, B, K) -> tuple[float, dict]:
    """Choose the reference weight of the blend by an inner walk-forward INSIDE the training folds."""
    inner = train[1:]
    scores = {w: [] for w in W_GRID}
    for f in inner:
        prev = [a for a in train if a < f]
        Xtr = pd.concat([tables[a][0] for a in prev], ignore_index=True)
        ytr = np.concatenate([tables[a][1] for a in prev])
        otr = pd.concat([tables[a][2] for a in prev], ignore_index=True)
        Xf, yf, _ = tables[f]
        comp = components(Xtr, ytr, otr, Xf, seeds, mk_cols, B, K)
        for w in W_GRID:
            scores[w].append(_score(yf, blend_w(comp, w)))
    mean = {w: float(np.mean(v)) for w, v in scores.items()}
    best = max(W_GRID, key=lambda w: (mean[w], w))      # ties -> keep more of the reference
    return best, mean


def variants(Xtr, ytr, otr, Xte, seeds, folds_all, train, tables) -> tuple[dict, dict]:
    MKc = cols_of(Xtr, (MK.MK_PREFIX,))
    B = cols_of(Xtr, BASE_PFX)
    K = settings.TOP_K_COMBINED
    btr = otr["bucket"].to_numpy()
    ev = otr["event_day"].to_numpy()
    out = {}
    out[REF] = ref = fit_lgbm(Xtr, ytr, Xte, B, K, seeds)
    # S1 discrete-time hazard
    out["s1_hz160"] = s1a = HZ.fit_hazard(Xtr, ytr, ev, Xte, B, K, seeds)
    out["s1_hz400"] = s1 = HZ.fit_hazard(Xtr, ytr, ev, Xte, B, K, seeds, n_estimators=400)
    out["s1_hz400_mk"] = HZ.fit_hazard(Xtr, ytr, ev, Xte, B + MKc, K, seeds, n_estimators=400)
    # S2 ordinal / expected lateness
    mc = HZ.fit_multiclass(Xtr, ytr, btr, Xte, B, K, seeds)
    out["s2a_mc_p7"], out["s2b_mc_expdays"] = mc["p7"], mc["exp_days"]
    out["s2c_tweedie"] = s2c = HZ.fit_tweedie(Xtr, ytr, otr["dl14"].to_numpy(), Xte, B, K, seeds)
    out["s2d_contratio"] = HZ.fit_continuation(Xtr, ytr, btr, Xte, B, K, seeds)
    # S3 Markov roll-rate chain
    med = Xtr["mk_p7"].median()
    out["s3a_mk_p7"] = s3a = Xte["mk_p7"].fillna(med).to_numpy()
    out["s3a_mk_pop"] = Xte["mk_pop_p7"].fillna(Xtr["mk_pop_p7"].median()).to_numpy()
    out["s3b_lgbm_mk"] = fit_lgbm(Xtr, ytr, Xte, B + MKc, K, seeds)
    out["s3c_lgbm_mk_nosel"] = fit_lgbm(Xtr, ytr, Xte, B + MKc, 0, seeds)
    # S4 blends (rank average, fixed weights set beforehand) and a learned weight
    out["s4a_ref_s1"] = rank_avg(ref, s1)
    out["s4b_ref_s2a"] = rank_avg(ref, mc["p7"])
    out["s4c_ref_s3a_75"] = rank_avg(ref, s3a, w=[0.75, 0.25])
    out["s4d_ref_s2c"] = rank_avg(ref, s2c)
    comp = {REF: ref, "s1": s1, "s2a": mc["p7"], "s3a": s3a}
    out["s4e_ref_all3_50"] = blend_w(comp, 0.5)
    w, inner = learn_weight(folds_all, train, tables, seeds, MKc, B, K)
    out["s4f_learned"] = blend_w(comp, w)
    return out, {"w": w, "inner": inner}


def run():
    t0 = time.time()
    outdir = paths.output_dir()
    cuotas, gps_e1, gps_all, tables = load_v012()
    print(f"[v012] data ready {time.time() - t0:.0f}s", flush=True)
    all_folds = [a for a in settings.ALL_FOLDS if a in tables]
    rows = {k: [] for k in SEED_SETS}
    chosen = []
    for T in settings.TEST_FOLDS:
        train = [a for a in all_folds if a < T]
        Xtr = pd.concat([tables[a][0] for a in train], ignore_index=True)
        ytr = np.concatenate([tables[a][1] for a in train])
        otr = pd.concat([tables[a][2] for a in train], ignore_index=True)
        Xte, yte, _ = tables[T]
        for name, seeds in SEED_SETS.items():
            sc, info = variants(Xtr, ytr, otr, Xte, seeds, all_folds, train, tables)
            df = pd.DataFrame({KEY: Xte[KEY], "installment_no": Xte["installment_no"], "fold": pd.Timestamp(T),
                               "y": yte, "had_open_delay": False, "pos": Xte["inst_pos"], "due_clean": Xte["due_clean"]})
            for k, v in sc.items():
                df[k] = v
            rows[name].append(df)
            chosen.append({"fold": str(T), "seed_set": name, "w_ref": info["w"], **{f"inner_{w}": v for w, v in info["inner"].items()}})
            print(f"[v012] fold {T} seed set {name} done {time.time() - t0:.0f}s (learned w_ref={info['w']})", flush=True)
    preds = {k: pd.concat(v, ignore_index=True) for k, v in rows.items()}
    for k, v in preds.items():
        v.to_parquet(outdir / f"v012_predictions_{k}.parquet", index=False)
    pd.DataFrame(chosen).to_csv(outdir / "v012_learned_weights.csv", index=False)
    return preds


# ----------------------------------------------------------------------------- reporting
def summarize(preds: dict, n_boot=settings.N_BOOT, decision_delta: float = 0.010):
    outdir = paths.output_dir()
    A = preds["A"]
    models = [c for c in A.columns if c not in META]
    fmt = lambda d: d.date().isoformat()  # noqa: E731
    tabs = {}
    for name, df in preds.items():
        cons = df[df["fold"].map(fmt).isin(CONS)]
        tabs[name] = (backtest.metrics_table(df, models, "all"), backtest.metrics_table(cons, models, "all"))
    m_all, m_cons = tabs["A"]
    Acons = A[A["fold"].map(fmt).isin(CONS)]
    ci_all = backtest.bootstrap(A, models, REF, "all", n_boot)
    ci_cons = backtest.bootstrap(Acons, models, REF, "all", n_boot)
    res = []
    for m in models:
        row = {"model": m}
        pa = m_all[(m_all["model"] == m) & (m_all["fold"] == "pooled")].iloc[0]
        pc = m_cons[(m_cons["model"] == m) & (m_cons["fold"] == "pooled")].iloc[0]
        for f in ("2026-10-04", "2026-10-11", "2026-10-18"):
            row[f"cap_{f[5:]}"] = m_all[(m_all["model"] == m) & (m_all["fold"] == f)].iloc[0]["captured"]
        row.update(pos_pooled=pa["positives"], cap_pooled=pa["captured"], recall_pooled=pa["recall"], auc_pooled=pa["auc"],
                   pos_cons=pc["positives"], cap_cons=pc["captured"], recall_cons=pc["recall"], auc_cons=pc["auc"])
        for name in SEED_SETS:
            ma, mc = tabs[name]
            row[f"cap_pooled_{name}"] = ma[(ma["model"] == m) & (ma["fold"] == "pooled")]["captured"].iloc[0]
            row[f"cap_cons_{name}"] = mc[(mc["model"] == m) & (mc["fold"] == "pooled")]["captured"].iloc[0]
            row[f"auc_cons_{name}"] = mc[(mc["model"] == m) & (mc["fold"] == "pooled")]["auc"].iloc[0]
            row[f"auc_pooled_{name}"] = ma[(ma["model"] == m) & (ma["fold"] == "pooled")]["auc"].iloc[0]
        for tag, ci in (("all", ci_all), ("cons", ci_cons)):
            for met, key in (("d_recall", "d"), ("d_auc", "dauc")):
                r = ci[(ci["model"] == m) & (ci["fold"] == "pooled") & (ci["metric"] == met)]
                row[f"{key}_{tag}_lo"], row[f"{key}_{tag}_hi"] = (float(r["lo"].iloc[0]), float(r["hi"].iloc[0])) if len(r) else (np.nan, np.nan)
        res.append(row)
    res = pd.DataFrame(res)
    # decision rule fixed beforehand (see VERSIONS.md v012)
    ref = res.set_index("model").loc[REF]
    n_cons = ref["pos_cons"]
    dec = []
    for _, r in res.iterrows():
        sets_ok = sum((r[f"cap_cons_{s}"] - res.set_index("model").loc[REF, f"cap_cons_{s}"]) / n_cons >= decision_delta - 1e-9
                      for s in SEED_SETS)
        c1 = (r["cap_cons"] - ref["cap_cons"]) / n_cons >= decision_delta - 1e-9
        c2 = r["cap_pooled"] >= ref["cap_pooled"]
        c3 = r["auc_pooled"] >= ref["auc_pooled"] and r["auc_cons"] >= ref["auc_cons"]
        c4 = sets_ok >= 2
        dec.append({"model": r["model"], "cons_gain_ok": bool(c1), "pooled_ok": bool(c2), "auc_ok": bool(c3),
                    "seed_sets_ok": int(sets_ok), "ADOPT": bool(c1 and c2 and c3 and c4)})
    dec = pd.DataFrame(dec)
    res = res.merge(dec, on="model")
    res.to_csv(outdir / "v012_results.csv", index=False)
    return res


if __name__ == "__main__":
    import sys
    out = paths.output_dir()
    if "--summary-only" in sys.argv:
        preds = {k: pd.read_parquet(out / f"v012_predictions_{k}.parquet") for k in SEED_SETS}
    else:
        preds = run()
    res = summarize(preds)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(res[["model", "cap_10-04", "cap_10-11", "cap_10-18", "cap_pooled", "recall_pooled", "auc_pooled",
               "cap_cons", "auc_cons", "cap_cons_A", "cap_cons_B", "cap_cons_C", "seed_sets_ok", "ADOPT"]].round(4).to_string())
