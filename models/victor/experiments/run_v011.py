"""v011: Entregable 2 experiments X1-X5 (installment differentiation, rank-aware training, blend with E1,
pre-due GPS, tie-breaking). Walk-forward on the E2 folds, paired cluster bootstrap against the v009 model.

Run: ``uv run python -m models.victor.experiments.run_v011`` (about 10 minutes). Writes to ``$OUTPUT_DIR``
(aggregates and row-level predictions stay in the confidential data folder, never in the repo).
"""
from __future__ import annotations

import json
import os
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from eval import config
from eval.metrics import recall_at_top_k

from .. import backtest, inst_features as IF, installment as inst, paths, settings
from ..features import GPS_PREFIX, PAY_PREFIX
from ..models import _lgbm, select_top_k

warnings.filterwarnings("ignore")
KEY = "client_code"
REF = "ref_v009"
BASE_PFX = (PAY_PREFIX, inst.INST_PREFIX, GPS_PREFIX)
SEED_SETS = {"A": ((0, 1, 2), (0, 1, 2, 3, 4)), "B": ((10, 11, 12), (10, 11, 12, 13, 14)),
             "C": ((20, 21, 22), (20, 21, 22, 23, 24))}
CONS = ("2026-10-04", "2026-10-11")      # conservative folds (the 10-18 fold is right-censored)


# ----------------------------------------------------------------------------- data
def extra_blocks(a, cuotas, gps_all, X):
    """i2_ and pd_ blocks for fold ``a`` (same row order as X, the v009 fold table)."""
    lab = inst.installment_labels(cuotas, a)
    lab = lab[~lab[KEY].isin(inst.arrears_contracts(cuotas, a))]
    lab = lab[lab["label"].notna()].reset_index(drop=True)
    assert len(lab) == len(X) and (lab[KEY].to_numpy() == X.index.get_level_values(0).to_numpy()).all()
    units = cuotas.drop_duplicates(KEY).set_index(KEY)["unit_code"]
    i2 = IF.build_i2_features(a, cuotas, lab)
    base = X.droplevel(1)
    base = base[~base.index.duplicated()]
    pdf = IF.build_pd_features(a, lab, gps_all, units, base)
    return lab, i2, pdf


def load_all():
    out = paths.output_dir()
    cuotas, gps_e1, gps_all = inst.load_e2_inputs()
    cache = out / "tables_v011.pkl"
    if cache.exists():
        return cuotas, gps_e1, gps_all, pd.read_pickle(cache)
    tables = inst.build_tables(cuotas, gps_all)
    folds = {}
    data_end = pd.Timestamp(config.FINAL_CUTOFF)
    for a, (X, y) in tables.items():
        if not len(X):
            continue
        lab, i2, pdf = extra_blocks(a, cuotas, gps_all, X)
        Z = pd.concat([X, i2, pdf], axis=1)
        Z = Z.reset_index()
        Z["fold_id"] = pd.Timestamp(a).value
        Z["due_clean"] = ((lab["due_date"] + pd.Timedelta(days=config.DELAY_DAYS)) <= data_end).to_numpy()
        Z["due_date"] = lab["due_date"].to_numpy()
        folds[a] = (Z, y.to_numpy().astype(int))
    pd.to_pickle(folds, cache)
    return cuotas, gps_e1, gps_all, folds


# ----------------------------------------------------------------------------- learners
def cols_of(df, prefixes, drop=()):
    return [c for c in df.columns if c.startswith(tuple(prefixes)) and not any(c.startswith(d) for d in drop)]


def fit_lgbm(Xtr, ytr, Xte, cols, top_k, seeds, weight=None, extra_cols=()):
    sel_seeds, seeds = seeds
    keep = select_top_k(Xtr[cols], ytr, top_k, seeds=sel_seeds) if top_k else list(cols)
    keep = keep + [c for c in extra_cols if c not in keep]
    preds = []
    for s in seeds:
        m = _lgbm(s).fit(Xtr[keep], ytr, sample_weight=weight)
        preds.append(m.predict_proba(Xte[keep])[:, 1])
    return np.mean(preds, axis=0)


def fit_ranker(Xtr, ytr, Xte, cols, top_k, seeds, trunc=None):
    sel_seeds, seeds = seeds
    keep = select_top_k(Xtr[cols], ytr, top_k, seeds=sel_seeds) if top_k else list(cols)
    order = np.argsort(Xtr["fold_id"].to_numpy(), kind="stable")
    Xo, yo = Xtr.iloc[order], ytr[order]
    group = Xo.groupby("fold_id", sort=False).size().to_numpy()
    params = {k: v for k, v in settings.LGBM_PARAMS.items()}
    preds = []
    for s in seeds:
        extra = {"lambdarank_truncation_level": trunc} if trunc else {}
        m = lgb.LGBMRanker(objective="lambdarank", random_state=s, **params, **extra)
        m.fit(Xo[keep], yo, group=group)
        preds.append(pd.Series(m.predict(Xte[keep])).rank(pct=True).to_numpy())
    return np.mean(preds, axis=0)


def two_stage(Xtr, ytr, Xte, cols, top_k, seeds):
    """P(1st late) from the first-installment rows; P(2nd late | 1st late flag) from the second-installment
    rows, mixed with P(1st late): p2 = p1 * P(2|1 late) + (1 - p1) * P(2|1 on time)."""
    pos_tr, pos_te = Xtr["inst_pos"].to_numpy(), Xte["inst_pos"].to_numpy()
    m1 = pos_tr == 1
    p_a = fit_lgbm(Xtr[m1], ytr[m1], Xte, cols, top_k, seeds)          # P(late) as if it were the first installment
    first = pd.Series(ytr[m1], index=pd.MultiIndex.from_arrays([Xtr.loc[m1, "fold_id"], Xtr.loc[m1, KEY]]))
    m2 = pos_tr == 2
    idx2 = pd.MultiIndex.from_arrays([Xtr.loc[m2, "fold_id"], Xtr.loc[m2, KEY]])
    sib = first.reindex(idx2).to_numpy()
    ok = ~np.isnan(sib)
    B = Xtr[m2][ok].copy()
    B["first_late"] = sib[ok]
    yb = ytr[m2][ok]
    Xb1, Xb0 = Xte.copy(), Xte.copy()
    Xb1["first_late"], Xb0["first_late"] = 1.0, 0.0
    keep = select_top_k(B[cols], yb, top_k, seeds=seeds[0])
    keep = keep + ["first_late"]
    p1_te = pd.Series(p_a[pos_te == 1], index=Xte.loc[pos_te == 1, KEY].to_numpy())
    p1 = Xte[KEY].map(p1_te).fillna(pd.Series(p_a, index=Xte.index)).to_numpy()
    ps1, ps0 = [], []
    for s in seeds[1]:
        m = _lgbm(s).fit(B[keep], yb)
        ps1.append(m.predict_proba(Xb1[keep])[:, 1])
        ps0.append(m.predict_proba(Xb0[keep])[:, 1])
    p2 = p1 * np.mean(ps1, axis=0) + (1 - p1) * np.mean(ps0, axis=0)
    return np.where(pos_te == 2, p2, p_a)


def rank_avg(*arrs, w=None):
    w = w or [1.0 / len(arrs)] * len(arrs)
    return sum(wi * pd.Series(a).rank(pct=True).to_numpy() for wi, a in zip(w, arrs))


def tiebreak(s, pos, direction):
    """Add an epsilon that only orders exact ties (direction +1: first installment first, -1: second first)."""
    eps = 1e-9
    return s + eps * direction * np.where(pos == 1, 1.0, 0.0)


# ----------------------------------------------------------------------------- experiment set
def variants(Xtr, ytr, Xte, e1te, seeds, rate_by_pos):
    I2 = cols_of(Xtr, (IF.I2_PREFIX,), drop=(IF.CAL_PREFIX,))
    CAL = cols_of(Xtr, (IF.CAL_PREFIX,))
    PD = cols_of(Xtr, (IF.PD_PREFIX,))
    B = cols_of(Xtr, BASE_PFX)
    K = settings.TOP_K_COMBINED
    out = {}
    out[REF] = ref = fit_lgbm(Xtr, ytr, Xte, B, K, seeds)
    out["x1_i2"] = x1 = fit_lgbm(Xtr, ytr, Xte, B + I2, K, seeds)
    out["x1_i2_cal"] = fit_lgbm(Xtr, ytr, Xte, B + I2 + CAL, K, seeds)
    out["x1_i2_nosel"] = fit_lgbm(Xtr, ytr, Xte, B + I2, 0, seeds)
    out["x1_2stage_base"] = two_stage(Xtr, ytr, Xte, B, K, seeds)
    out["x1_2stage_i2"] = two_stage(Xtr, ytr, Xte, B + I2, K, seeds)
    out["x2_rank"] = fit_ranker(Xtr, ytr, Xte, B, K, seeds)
    out["x2_rank_trunc"] = fit_ranker(Xtr, ytr, Xte, B, K, seeds, trunc=int(0.3 * len(Xtr) / max(1, Xtr["fold_id"].nunique())))
    out["x2_w2"] = fit_lgbm(Xtr, ytr, Xte, B, K, seeds, weight=np.where(ytr == 1, 2.0, 1.0))
    out["x2_w3"] = fit_lgbm(Xtr, ytr, Xte, B, K, seeds, weight=np.where(ytr == 1, 3.0, 1.0))
    out["x3_blend_e1_50"] = rank_avg(ref, e1te)
    out["x3_blend_e1_25"] = rank_avg(ref, e1te, w=[0.75, 0.25])
    out["x3_blend_e1_75"] = rank_avg(ref, e1te, w=[0.25, 0.75])
    out["x3_blend_x1_e1"] = rank_avg(x1, e1te)
    out["x4_pd"] = x4 = fit_lgbm(Xtr, ytr, Xte, B + PD, K, seeds)
    out["x4_pd_i2"] = fit_lgbm(Xtr, ytr, Xte, B + I2 + PD, K, seeds)
    pos = Xte["inst_pos"].to_numpy()
    out["x5_tb_first"] = tiebreak(ref, pos, +1)
    out["x5_tb_second"] = tiebreak(ref, pos, -1)
    d = +1 if rate_by_pos[1] >= rate_by_pos[2] else -1
    out["x5_tb_learned"] = tiebreak(ref, pos, d)
    hi = ref >= np.quantile(ref, 0.8)      # first installment first only for high-risk contracts
    out["x5_tb_first_if_high"] = ref + 1e-9 * np.where(hi, np.where(pos == 1, 1.0, 0.0), np.where(pos == 2, 1.0, 0.0))
    return out


def run(n_boot=settings.N_BOOT):
    t0 = time.time()
    outdir = paths.output_dir()
    cuotas, gps_e1, gps_all, folds = load_all()
    print(f"[v011] data ready {time.time() - t0:.0f}s", flush=True)
    e1_summary = json.loads((outdir / "backtest_summary.json").read_text())
    e1_tables = backtest.build_fold_tables(cuotas, gps_e1)
    all_folds = [a for a in settings.ALL_FOLDS if a in folds]
    rows = {k: [] for k in SEED_SETS}
    for T in settings.TEST_FOLDS:
        train = [a for a in all_folds if a < T]
        Xtr = pd.concat([folds[a][0] for a in train], ignore_index=True)
        ytr = np.concatenate([folds[a][1] for a in train])
        Xte, yte = folds[T]
        idx = pd.MultiIndex.from_arrays([Xte[KEY], Xte["installment_no"]])
        e1te = inst.e1_broadcast_scores(cuotas, gps_e1, T, idx, e1_tables, e1_summary["chosen_model"])
        # direction of the tie-break learned in the training folds only
        rate = {p: float(ytr[(Xtr["inst_pos"] == p).to_numpy()].mean()) for p in (1, 2)}
        for name, seeds in SEED_SETS.items():
            sc = variants(Xtr, ytr, Xte, e1te, seeds, rate)
            df = pd.DataFrame({KEY: Xte[KEY], "installment_no": Xte["installment_no"], "fold": pd.Timestamp(T),
                               "y": yte, "had_open_delay": False, "pos": Xte["inst_pos"], "due_clean": Xte["due_clean"]})
            for k, v in sc.items():
                df[k] = v
            df["e1_broadcast"] = e1te
            rows[name].append(df)
            print(f"[v011] fold {T} seed set {name} done {time.time() - t0:.0f}s", flush=True)
    preds = {k: pd.concat(v, ignore_index=True) for k, v in rows.items()}
    for k, v in preds.items():
        v.to_parquet(outdir / f"v011_predictions_{k}.parquet", index=False)
    return preds


# ----------------------------------------------------------------------------- reporting
def summarize(preds: dict, n_boot=settings.N_BOOT):
    outdir = paths.output_dir()
    A = preds["A"]
    models = [c for c in A.columns if c not in (KEY, "installment_no", "fold", "y", "had_open_delay", "pos", "due_clean")]
    fmt = lambda d: d.date().isoformat()  # noqa: E731
    tabs = {}
    for name, df in preds.items():
        m_all = backtest.metrics_table(df, models, "all")
        cons = df[df["fold"].map(fmt).isin(CONS)]
        m_cons = backtest.metrics_table(cons, models, "all")
        clean = df[df["due_clean"]]
        m_clean = backtest.metrics_table(clean, models, "all")
        tabs[name] = (m_all, m_cons, m_clean)
    m_all, m_cons, m_clean = tabs["A"]
    ci_all = backtest.bootstrap(A, models, REF, "all", n_boot)
    ci_cons = backtest.bootstrap(A[A["fold"].map(fmt).isin(CONS)], models, REF, "all", n_boot)
    ci_all.to_csv(outdir / "v011_ci_all.csv", index=False)
    ci_cons.to_csv(outdir / "v011_ci_cons.csv", index=False)
    res = []
    for m in models:
        row = {"model": m}
        pa = m_all[(m_all["model"] == m) & (m_all["fold"] == "pooled")].iloc[0]
        pc = m_cons[(m_cons["model"] == m) & (m_cons["fold"] == "pooled")].iloc[0]
        pk = m_clean[(m_clean["model"] == m) & (m_clean["fold"] == "pooled")].iloc[0]
        for f in ("2026-10-04", "2026-10-11", "2026-10-18"):
            r = m_all[(m_all["model"] == m) & (m_all["fold"] == f)].iloc[0]
            row[f"cap_{f[5:]}"] = r["captured"]
        row.update(pos_pooled=pa["positives"], cap_pooled=pa["captured"], recall_pooled=pa["recall"], auc_pooled=pa["auc"],
                   cap_cons=pc["captured"], recall_cons=pc["recall"], auc_cons=pc["auc"],
                   recall_clean=pk["recall"], auc_clean=pk["auc"])
        for name in ("A", "B", "C"):
            ma, mc, _ = tabs[name]
            row[f"cap_pooled_{name}"] = ma[(ma["model"] == m) & (ma["fold"] == "pooled")]["captured"].iloc[0]
            row[f"cap_cons_{name}"] = mc[(mc["model"] == m) & (mc["fold"] == "pooled")]["captured"].iloc[0]
            row[f"auc_pooled_{name}"] = ma[(ma["model"] == m) & (ma["fold"] == "pooled")]["auc"].iloc[0]
        for tag, ci in (("all", ci_all), ("cons", ci_cons)):
            r = ci[(ci["model"] == m) & (ci["fold"] == "pooled") & (ci["metric"] == "d_recall")]
            row[f"d_{tag}_lo"], row[f"d_{tag}_hi"] = (float(r["lo"].iloc[0]), float(r["hi"].iloc[0])) if len(r) else (np.nan, np.nan)
            r = ci[(ci["model"] == m) & (ci["fold"] == "pooled") & (ci["metric"] == "d_auc")]
            row[f"dauc_{tag}_lo"], row[f"dauc_{tag}_hi"] = (float(r["lo"].iloc[0]), float(r["hi"].iloc[0])) if len(r) else (np.nan, np.nan)
        res.append(row)
    res = pd.DataFrame(res)
    res.to_csv(outdir / "v011_results.csv", index=False)
    return res


if __name__ == "__main__":
    import sys
    n_boot = settings.N_BOOT
    out = paths.output_dir()
    if "--summary-only" in sys.argv:
        preds = {k: pd.read_parquet(out / f"v011_predictions_{k}.parquet") for k in SEED_SETS}
    else:
        preds = run()
    res = summarize(preds, n_boot)
    pd.set_option("display.width", 250)
    print(res.round(4).to_string())
