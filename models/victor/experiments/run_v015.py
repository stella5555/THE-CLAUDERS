"""v015: is an Entregable 1 model optimised for NEW delinquencies better under a "new only" evaluation?

Walk-forward backtest (test folds 2026-10-04 / 10-11 / 10-18, conservative = first two) evaluated under three
variants (see ``new_delinq.py``): ALL, NEW_A (arrears contracts stay in the list as negatives) and NEW_B
(arrears contracts removed). Candidate models, all with the shipped E1 payment features (censored at the
as-of date, in-fold top-14 selection, 5-seed LightGBM):

* M0   shipped model, trained on the ALL label.
* M1a  same features, trained on the NEW label (arrears contracts are negatives).
* M1b  same features, trained on the NEW label with arrears contracts dropped from training.
* M2   M0 + rank penalty for contracts in arrears at the as-of date: strict (always below the rest),
       soft (fixed 0.2 of the percentile rank), learned (grid, maximises NEW_A on inner out-of-fold scores)
       and hedge (the largest grid penalty whose inner out-of-fold ALL recall loss stays within HEDGE_TOL).
* M3   rank blend of M0 and M1 (variant and weight learned on inner out-of-fold scores).
* M4   M3 followed by the learned penalty (extra; most parameters, so the most exposed to overfit).

Everything learned (selection, penalty, blend weight) uses the training folds only: the learned
parameters come from an inner walk-forward over those folds (train on folds before j, score fold j).
Nothing here touches ``final.py`` or the official ``predicciones_contrato.csv``.

Run: ``uv run python -m models.victor.experiments.run_v015`` (a few minutes, writes to ``$OUTPUT_DIR``).
"""
from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

from eval import config
from eval.metrics import recall_at_top_k, roc_auc

from .. import backtest, labels, paths, settings
from ..features import PAY_PREFIX, build_features
from ..gps_daily import build_gps_daily
from . import new_delinq as ND
from .run_v011 import SEED_SETS, cols_of, fit_lgbm

warnings.filterwarnings("ignore")
KEY = "client_code"
REF = "M0"
K = settings.TOP_K_PAY
CONS = ("2026-10-04", "2026-10-11")
SOFT_DELTA = 0.2
DELTAS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 2.0)      # 2.0 = strict (arrears always below the rest)
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)                     # weight of M1 in the M0/M1 rank blend
HEDGE_TOL = 0.02          # hedge: tolerated ALL-recall loss (the v004 rule treats a CI bound above -0.02 as not worse)
MODELS = ["M0", "M1a", "M1b", "M2_strict", "M2_soft", "M2_learn", "M2_hedge", "M3", "M4"]
LABELS = {
    "M0": "M0 shipped (ALL label)",
    "M1a": "M1a NEW label, arrears as negatives",
    "M1b": "M1b NEW label, arrears dropped",
    "M2_strict": "M2 strict penalty on M0",
    "M2_soft": "M2 soft penalty (0.2) on M0",
    "M2_learn": "M2 learned penalty on M0 (NEW_A objective)",
    "M2_hedge": "M2 hedge penalty on M0 (ALL loss <= 2 pp)",
    "M3": "M3 learned rank blend M0+M1",
    "M4": "M4 blend + learned penalty",
}


# ----------------------------------------------------------------------------- data
def load_folds():
    """Per as-of fold: X (E1 features), y (ALL label) and ``arr`` (in arrears at the as-of date)."""
    out = paths.output_dir()
    cuotas = labels.load_cuotas()
    cache = out / "tables_e1.pkl"
    if cache.exists():
        tables = pd.read_pickle(cache)
    else:
        tables = backtest.build_fold_tables(cuotas, build_gps_daily())
        pd.to_pickle(tables, cache)
    folds = {}
    for a, (X, y) in tables.items():
        if not len(y):
            continue
        arr = ND.arrears_flags(cuotas, a, list(X.index))
        folds[a] = {"X": X, "y": y.to_numpy().astype(int), "arr": arr}
    return cuotas, folds


def rank_pct(a) -> np.ndarray:
    return pd.Series(np.asarray(a, dtype=float)).rank(pct=True).to_numpy()


# ----------------------------------------------------------------------------- models
def base_scores(Xtr, ytr, arrtr, Xte, seeds) -> dict[str, np.ndarray]:
    """M0, M1a and M1b probabilities for the rows of ``Xte`` (same features, three training labels)."""
    P = cols_of(Xtr, (PAY_PREFIX,))
    y_new = ND.new_delinquency_labels(ytr, arrtr)
    keep = ~arrtr
    return {
        "M0": fit_lgbm(Xtr, ytr, Xte, P, K, seeds),
        "M1a": fit_lgbm(Xtr, y_new, Xte, P, K, seeds),
        "M1b": fit_lgbm(Xtr[keep], y_new[keep], Xte, P, K, seeds),
    }


def blend(s0, s1, w: float) -> np.ndarray:
    return (1.0 - w) * rank_pct(s0) + w * rank_pct(s1)


def penalise(score_rank, arr, delta: float) -> np.ndarray:
    return np.asarray(score_rank) - delta * np.asarray(arr, dtype=float)


def _oof(parts, seeds) -> list[dict]:
    """Inner walk-forward over the training folds: fold j is scored by models trained on folds < j."""
    res = []
    for j in range(1, len(parts)):
        tr = parts[:j]
        Xtr = pd.concat([p["X"] for p in tr])
        ytr = np.concatenate([p["y"] for p in tr])
        atr = np.concatenate([p["arr"] for p in tr])
        te = parts[j]
        sc = base_scores(Xtr, ytr, atr, te["X"], seeds)
        res.append({"sc": sc, "y": te["y"], "y_new": ND.new_delinquency_labels(te["y"], te["arr"]), "arr": te["arr"]})
    return res


def _obj(oof: list[dict], make, label: str = "y_new") -> tuple[float, float]:
    """Pooled captured@20% (NEW_A label by default, ``label="y"`` for ALL) and mean AUC over the inner folds."""
    cap, aucs = 0.0, []
    for o in oof:
        s = make(o["sc"], o["arr"])
        y = o[label]
        cap += recall_at_top_k(y, s, config.TOP_FRAC) * y.sum()
        aucs.append(roc_auc(y, s))
    return cap, float(np.mean(aucs))


def _argmax(grid, oof, make):
    best, best_key = None, None
    for g in grid:                        # grid is ordered simplest first; strict > keeps the simpler one on ties
        key = _obj(oof, lambda sc, arr, g=g: make(g, sc, arr))
        if best_key is None or key > best_key:
            best, best_key = g, key
    return best, best_key


def score_models(parts, Xte, arr_te, seeds) -> tuple[dict[str, np.ndarray], dict]:
    """Scores of every candidate for ``Xte``; ``parts`` are the training folds in date order."""
    Xtr = pd.concat([p["X"] for p in parts])
    ytr = np.concatenate([p["y"] for p in parts])
    atr = np.concatenate([p["arr"] for p in parts])
    b = base_scores(Xtr, ytr, atr, Xte, seeds)
    oof = _oof(parts, seeds)

    r0 = rank_pct(b["M0"])
    out = {"M0": b["M0"], "M1a": b["M1a"], "M1b": b["M1b"],
           "M2_strict": penalise(r0, arr_te, 2.0),
           "M2_soft": penalise(r0, arr_te, SOFT_DELTA)}
    d_learn, _ = _argmax(DELTAS, oof, lambda d, sc, arr: penalise(rank_pct(sc["M0"]), arr, d))
    out["M2_learn"] = penalise(r0, arr_te, d_learn)
    pos_all = sum(int(o["y"].sum()) for o in oof)
    cap_all = {d: _obj(oof, lambda sc, arr, d=d: penalise(rank_pct(sc["M0"]), arr, d), "y")[0] for d in DELTAS}
    d_hedge = max([d for d in DELTAS if (cap_all[0.0] - cap_all[d]) / pos_all <= HEDGE_TOL], default=0.0)
    out["M2_hedge"] = penalise(r0, arr_te, d_hedge)

    vw = [(v, w) for v in ("M1a", "M1b") for w in WEIGHTS]
    (v3, w3), _ = _argmax(vw, oof, lambda g, sc, arr: blend(sc["M0"], sc[g[0]], g[1]))
    out["M3"] = blend(b["M0"], b[v3], w3)
    vwd = [(v, w, d) for v in ("M1a", "M1b") for w in WEIGHTS for d in DELTAS]
    (v4, w4, d4), _ = _argmax(vwd, oof, lambda g, sc, arr: penalise(blend(sc["M0"], sc[g[0]], g[1]), arr, g[2]))
    out["M4"] = penalise(blend(b["M0"], b[v4], w4), arr_te, d4)
    info = {"delta_learn": d_learn, "delta_hedge": d_hedge, "M3": {"variant": v3, "w": w3}, "M4": {"variant": v4, "w": w4, "delta": d4},
            "n_inner": len(oof)}
    return out, info


# ----------------------------------------------------------------------------- walk-forward
def run(seed_sets=SEED_SETS) -> tuple[dict, dict]:
    t0 = time.time()
    outdir = paths.output_dir()
    _, folds = load_folds()
    all_folds = [a for a in settings.ALL_FOLDS if a in folds]
    preds = {k: [] for k in seed_sets}
    learned = {k: {} for k in seed_sets}
    for T in settings.TEST_FOLDS:
        parts = [folds[a] for a in all_folds if a < T]
        te = folds[T]
        for name, seeds in seed_sets.items():
            sc, info = score_models(parts, te["X"], te["arr"], seeds)
            df = pd.DataFrame({KEY: te["X"].index, "fold": pd.Timestamp(T), "y": te["y"], "arrears": te["arr"]})
            for k, v in sc.items():
                df[k] = v
            preds[name].append(df)
            learned[name][T.isoformat()] = info
            print(f"[v015] fold {T} seed set {name} {time.time() - t0:.0f}s {info}", flush=True)
    preds = {k: pd.concat(v, ignore_index=True) for k, v in preds.items()}
    for k, v in preds.items():
        v.to_parquet(outdir / f"v015_predictions_{k}.parquet", index=False)
    (outdir / "v015_learned_params.json").write_text(json.dumps(learned, indent=2))
    return preds, learned


# ----------------------------------------------------------------------------- summary
def _cons(df):
    return df[df["fold"].dt.date.astype(str).isin(CONS)]


def _pooled_row(df, m):
    t = backtest.metrics_table(df, [m], "all")
    return t[t["fold"] == "pooled"].iloc[0] if len(t) else None


def summarize(preds, n_boot=settings.N_BOOT) -> pd.DataFrame:
    outdir = paths.output_dir()
    A = preds["A"]
    rows = []
    for var in ND.VARIANTS:
        ev = {k: ND.evaluation_frame(v, var) for k, v in preds.items()}
        cis = {"cons": backtest.bootstrap(_cons(ev["A"]), MODELS, REF, "all", n_boot),
               "all3": backtest.bootstrap(ev["A"], MODELS, REF, "all", n_boot)}
        for m in MODELS:
            r = {"variant": var, "model": m}
            for tag, sel in (("cons", _cons), ("all3", lambda d: d)):
                p = _pooled_row(sel(ev["A"]), m)
                r.update({f"{tag}_captured": p["captured"], f"{tag}_positives": int(p["positives"]),
                          f"{tag}_recall": p["recall"], f"{tag}_precision": p["precision"], f"{tag}_auc": p["auc"],
                          f"{tag}_k": int(p["k"])})
                q = cis[tag]
                q = q[(q["model"] == m) & (q["fold"] == "pooled")]
                for met in ("d_recall", "d_auc"):
                    z = q[q["metric"] == met]
                    r[f"{tag}_{met}_lo"] = float(z["lo"].iloc[0]) if len(z) else np.nan
                    r[f"{tag}_{met}_hi"] = float(z["hi"].iloc[0]) if len(z) else np.nan
            for f in ("2026-10-04", "2026-10-11", "2026-10-18"):
                t = backtest.metrics_table(ev["A"], [m], "all")
                z = t[(t["fold"] == f)]
                r[f"cap_{f[5:]}"] = float(z["captured"].iloc[0]) if len(z) else np.nan
                r[f"pos_{f[5:]}"] = int(z["positives"].iloc[0]) if len(z) else 0
            for s, d in ev.items():
                r[f"cons_captured_{s}"] = _pooled_row(_cons(d), m)["captured"]
                r[f"all3_captured_{s}"] = _pooled_row(d, m)["captured"]
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(outdir / "v015_results.csv", index=False)
    return res


def frontier(preds, deltas=(0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 2.0)) -> pd.DataFrame:
    """Post-hoc diagnostic (not used to select anything): M0 with a fixed rank penalty on arrears
    contracts, captured@20% under ALL and NEW_A, mean over the three seed sets."""
    rows = []
    for d in deltas:
        r = {"delta": d}
        for tag, sel in (("cons", _cons), ("all3", lambda x: x)):
            for var in ("ALL", "NEW_A"):
                caps, rec = [], []
                for p in preds.values():
                    q = p.copy()
                    q["h"] = q.groupby("fold")["M0"].rank(pct=True) - d * q["arrears"].astype(float)
                    t = backtest.metrics_table(sel(ND.evaluation_frame(q, var)), ["h"], "all")
                    z = t[t["fold"] == "pooled"].iloc[0]
                    caps.append(z["captured"])
                    rec.append(z["recall"])
                r[f"{tag}_{var}_captured"] = float(np.mean(caps))
                r[f"{tag}_{var}_recall"] = float(np.mean(rec))
                r[f"{tag}_{var}_positives"] = int(z["positives"])
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(paths.output_dir() / "v015_frontier.csv", index=False)
    return res


def strict_probability(p0, arr) -> np.ndarray:
    """Shipped probability for contracts not in arrears; contracts in arrears are scaled so that the
    largest of them sits below the smallest non-arrears probability (P(new delinquency) is 0 by definition)."""
    p0 = np.asarray(p0, dtype=float)
    arr = np.asarray(arr, dtype=bool)
    eps = 0.5 * p0[~arr].min() / p0[arr].max()
    p = np.where(arr, p0 * min(eps, 1.0), p0)
    assert p[arr].max() < p[~arr].min()
    return p


# ----------------------------------------------------------------------------- candidate files
def spearman(a, b) -> float:
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def write_candidates(models: dict[str, str], seeds_name: str = "A") -> pd.DataFrame:
    """Fit on every observable fold, score the real cutoff and write one template-format CSV per model.

    ``models`` maps a model id to the output file name. Rank-based scores (M2-M4) are min-max scaled to
    [0, 1] (a monotone map: the ranking, which is all Recall@20% uses, is untouched)."""
    outdir = paths.output_dir()
    cuotas, folds = load_folds()
    parts = [folds[a] for a in settings.ALL_FOLDS if a in folds]
    cutoff = pd.Timestamp(config.FINAL_CUTOFF)
    template = pd.read_csv(paths.template_path(), dtype={"fecha_corte": str})
    clients = list(template["codigo_cliente"])
    gps = build_gps_daily()
    assert gps["date"].max() < cutoff, "GPS rows on or after the cutoff would leak"
    X_final = build_features(cutoff, cuotas, gps, clients=clients).loc[clients]
    arr = ND.arrears_flags(cuotas, cutoff, clients)
    sc, info = score_models(parts, X_final, arr, SEED_SETS[seeds_name])
    from ..final import validate_submission
    official = pd.read_csv(paths.data_dir() / "outputs" / "predicciones_contrato.csv", dtype={"fecha_corte": str})
    validate_submission(official, template)
    n_top = int(np.ceil(round(config.TOP_FRAC * len(template), 9)))
    rows = []
    for m, fname in models.items():
        s = np.asarray(sc[m], dtype=float)
        if m == "M2_strict":                 # same probabilities as M0 for non-arrears contracts
            p = strict_probability(sc["M0"], arr)
            assert (np.argsort(-p, kind="stable") == np.argsort(-s, kind="stable")).all()   # same ranking as the penalty
        else:
            p = (s - s.min()) / (s.max() - s.min()) if (s.min() < 0 or s.max() > 1) else s
        sub = template.copy()
        sub["probabilidad"] = np.clip(p, 0.0, 1.0)
        validate_submission(sub, template)
        sub.to_csv(outdir / fname, index=False, float_format="%.6f")
        chk = pd.read_csv(outdir / fname, dtype={"fecha_corte": str})
        validate_submission(chk, template)
        top = set(chk.nlargest(n_top, "probabilidad")["codigo_cliente"])
        top_off = set(official.nlargest(n_top, "probabilidad")["codigo_cliente"])
        top_arr = int(chk.loc[chk["codigo_cliente"].isin(top), "codigo_cliente"].isin(
            [c for c, f in zip(clients, arr) if f]).sum())
        rows.append({"model": m, "file": fname, "spearman_vs_official": spearman(chk["probabilidad"], official["probabilidad"]),
                     "top20_overlap_vs_official": len(top & top_off) / n_top, "top20_n": n_top,
                     "top20_in_arrears": top_arr, "n_arrears_at_cutoff": int(arr.sum()),
                     "n_rows": len(chk), "ties_at_threshold": int((chk["probabilidad"] == chk["probabilidad"].nlargest(n_top).min()).sum())})
    res = pd.DataFrame(rows)
    res.to_csv(outdir / "v015_candidates_summary.csv", index=False)
    (outdir / "v015_final_params.json").write_text(json.dumps(info, indent=2))
    return res


def main():
    out = paths.output_dir()
    if "--summary-only" in sys.argv:
        preds = {k: pd.read_parquet(out / f"v015_predictions_{k}.parquet") for k in SEED_SETS}
    else:
        preds, _ = run()
    res = summarize(preds)
    print(frontier(preds).round(3).to_string())
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(res[["variant", "model", "cons_captured", "cons_positives", "cons_recall", "cons_auc", "all3_captured",
               "all3_positives", "all3_recall", "all3_auc"]].round(4).to_string())


if __name__ == "__main__":
    main()
