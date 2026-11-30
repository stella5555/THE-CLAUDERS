"""v004 experiments E1-E6 on the conservative walk-forward folds.

    uv run python -m models.victor.experiments.run_v004 [--n-boot 1000] [--only NAME ...]

* Decision folds ("conservative"): 2026-10-04 and 2026-10-11. Fold 2026-10-18 is right-censored:
  it is reported but never used for decisions.
* Same protocol as ``backtest.py`` (train on every earlier fold, never a random split) and the same
  metrics (recall@top20% with absolute counts, AUC, Brier), with paired cluster-bootstrap CIs over
  contracts against the reference ``pay_lgbm`` (v001 final model).
* Everything is written to ``$OUTPUT_DIR`` (row-level predictions included, so never committed).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from datetime import date

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

CONSERVATIVE = (date(2026, 10, 4), date(2026, 10, 11))
CENSORED = date(2026, 10, 18)
REFERENCE = "pay_lgbm"
ADOPT_DELTA = 0.01           # +1 pp recall@20% (about 3 of 289 positives)


def prepare():
    from .. import backtest, settings
    from .extra_features import extra_features
    cuotas, gps = backtest.load_inputs()
    tables = backtest.build_fold_tables(cuotas, gps)
    wide = {}
    for a in settings.ALL_FOLDS:
        X, y = tables[a]
        ex = extra_features(a, cuotas, gps, X, clients=list(X.index))
        wide[a] = (X.join(ex), y)
    return wide


def registry(tuned_log: list):
    from . import variants as v
    from ..models import SPECS, fit_predict

    def base_spec(name):
        def fit(train, Xte):
            X, y = v._concat(train)
            return fit_predict(SPECS[name], X, y, Xte)
        return fit

    lgb0 = v.lgbm_fitter()
    logit0 = v.logit_fitter()
    reg: dict[str, tuple[str, str, object, bool]] = {}   # name -> (experiment, description, fitter, is_prob)

    def add(name, exp, desc, fitter, prob=True):
        reg[name] = (exp, desc, fitter, prob)

    add("rule_baseline", "base", "eval/README deterministic rule", base_spec("rule_baseline"), False)
    add("pay_lgbm", "base", "v001 final: payments, LightGBM (reference)", base_spec("pay_lgbm"))
    add("pay_logit", "base", "payments, logistic L2", base_spec("pay_logit"))
    add("e1_d4_lgbm", "E1", "pay + Day-4 features, LightGBM", v.lgbm_fitter(("d4",)))
    add("e1_d4_logit", "E1", "pay + Day-4 features, logistic", v.logit_fitter(("d4",)))
    add("e2_haz_lgbm", "E2", "pay + hazard features, LightGBM", v.lgbm_fitter(("haz",)))
    add("e2_haz_logit", "E2", "pay + hazard features, logistic", v.logit_fitter(("haz",)))
    add("e12_lgbm", "E1+E2", "pay + Day-4 + hazard, LightGBM", v.lgbm_fitter(("d4", "haz")))
    add("e1_d4_nosel", "E1", "pay + Day-4, LightGBM, no feature selection", v.lgbm_fitter(("d4",), top_k=0))
    add("e2_haz_nosel", "E2", "pay + hazard, LightGBM, no feature selection", v.lgbm_fitter(("haz",), top_k=0))
    add("e12_nosel", "E1+E2", "pay + Day-4 + hazard, LightGBM, no feature selection",
        v.lgbm_fitter(("d4", "haz"), top_k=0))
    add("e3_mono", "E3", "pay, monotone constraints (fixed params)", v.lgbm_fitter(mono=True))
    add("e3_tuned", "E3", "pay, nested hyperparameter search", v.tuned_fitter(log=tuned_log))
    add("e3_mono_tuned", "E3", "pay, monotone + nested search", v.tuned_fitter(mono=True, log=tuned_log))
    add("e4_rank_lgbm_logit", "E4", "rank-average pay LightGBM + pay logistic", v.ensemble_fitter([lgb0, logit0], "rank"), False)
    add("e4_prob_lgbm_logit", "E4", "probability-average pay LightGBM + pay logistic",
        v.ensemble_fitter([lgb0, logit0], "prob"))
    add("e4_rank_e1", "E4", "rank-average LightGBM + logistic, both with Day-4 features",
        v.ensemble_fitter([v.lgbm_fitter(("d4",)), v.logit_fitter(("d4",))], "rank"), False)
    add("e5_gx_lgbm", "E5", "pay + robust GPS (no interactions)", v.lgbm_fitter(("gx",)))
    add("e5_gxi_lgbm", "E5", "pay + robust GPS + interactions with payment risk", v.lgbm_fitter(("gx", "gxi")))
    add("e5_gxi_only_lgbm", "E5", "pay + GPS x payment interactions only", v.lgbm_fitter(("gxi",)))
    add("e5_stack_flags", "E5", "pay_lgbm score + 3 pre-specified GPS flags, logistic stacker (inner OOF)",
        v.stack_fitter(lgb0))
    for k in (8, 10, 20):
        add(f"x_top{k}", "X", f"pay_lgbm with {k} selected features (reference keeps 14)", v.lgbm_fitter(top_k=k))
    add("x_allfeat", "X", "pay_lgbm with all payment features, no selection", v.lgbm_fitter(top_k=0))
    add("e6_platt", "E6", "pay_lgbm + Platt (inner OOF)", v.calibrated_fitter(lgb0, "platt"))
    add("e6_isotonic", "E6", "pay_lgbm + isotonic (inner OOF)", v.calibrated_fitter(lgb0, "isotonic"))
    return reg


def walk_forward(wide, reg, names, verbose=True) -> pd.DataFrame:
    from .. import settings
    rows = []
    for T in settings.TEST_FOLDS:
        train = [(a, *wide[a]) for a in settings.ALL_FOLDS if a < T]
        Xte, yte = wide[T]
        out = pd.DataFrame({"client_code": Xte.index, "fold": pd.Timestamp(T),
                            "y": yte.to_numpy().astype(int)})
        for name in names:
            t0 = time.time()
            out[name] = reg[name][2](train, Xte)
            if verbose:
                print(f"  [{T}] {name:<22} {time.time() - t0:5.1f}s", flush=True)
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def metrics_long(preds: pd.DataFrame, names, reg) -> pd.DataFrame:
    from ..backtest import _pooled, fold_metrics
    rows = []
    for scope, folds in (("conservative", CONSERVATIVE), ("censored_1018", (CENSORED,))):
        df = preds[preds["fold"].isin([pd.Timestamp(f) for f in folds])]
        for m in names:
            prob = reg[m][3]
            parts = []
            for fold, g in df.groupby("fold"):
                y, s = g["y"].to_numpy(), g[m].to_numpy()
                parts.append((y, s))
                rows.append({"scope": scope, "model": m, "fold": fold.date().isoformat(),
                             **fold_metrics(y, s, prob)})
            if len(parts) > 1:
                rows.append({"scope": scope, "model": m, "fold": "pooled", **_pooled(parts, prob)})
    return pd.DataFrame(rows)


def decisions(met: pd.DataFrame, ci: pd.DataFrame, names, reg) -> pd.DataFrame:
    m = met[(met["scope"] == "conservative")].set_index(["model", "fold"])
    c = ci.set_index(["model", "fold", "metric"])
    folds = [d.isoformat() for d in CONSERVATIVE]
    out = []
    for n in names:
        if n == REFERENCE:
            continue
        pr, br = m.loc[(n, "pooled")], m.loc[(REFERENCE, "pooled")]
        d_rec = pr["recall"] - br["recall"]
        d_auc = pr["auc"] - br["auc"]
        per_fold = {f: m.loc[(n, f), "captured"] - m.loc[(REFERENCE, f), "captured"] for f in folds}
        row = {"model": n, "experiment": reg[n][0], "captured": pr["captured"], "positives": pr["positives"],
               "recall": pr["recall"], "d_recall": d_rec, "d_recall_lo": c.loc[(n, "pooled", "d_recall"), "lo"],
               "d_recall_hi": c.loc[(n, "pooled", "d_recall"), "hi"], "p_gt0": c.loc[(n, "pooled", "d_recall"), "p_gt0"],
               "auc": pr["auc"], "d_auc": d_auc, "d_auc_lo": c.loc[(n, "pooled", "d_auc"), "lo"],
               "d_auc_hi": c.loc[(n, "pooled", "d_auc"), "hi"], "brier": pr["brier"],
               "d_captured_f1": per_fold[folds[0]], "d_captured_f2": per_fold[folds[1]]}
        better = d_rec >= ADOPT_DELTA - 1e-9
        ci_ok = row["d_recall_lo"] > -0.02          # CI not clearly negative
        auc_ok = d_auc >= -1e-9
        both = all(v >= 0 for v in per_fold.values())
        row["rule_recall_gain"] = bool(better and ci_ok and auc_ok and both)
        simpler_eq = abs(d_rec) < ADOPT_DELTA and ci_ok and auc_ok
        row["rule_equal_simpler_or_calibrated"] = bool(simpler_eq and reg[n][0] in ("E3", "E6"))
        out.append(row)
    return pd.DataFrame(out)


def reliability(preds, models, bins=5) -> pd.DataFrame:
    df = preds[preds["fold"].isin([pd.Timestamp(f) for f in CONSERVATIVE])]
    rows = []
    for m in models:
        s, y = df[m].to_numpy(), df["y"].to_numpy()
        q = pd.qcut(pd.Series(s).rank(method="first"), bins, labels=False)
        ece = 0.0
        for b in range(bins):
            sel = (q == b).to_numpy()
            ece += sel.mean() * abs(s[sel].mean() - y[sel].mean())
            rows.append({"model": m, "bin": b + 1, "n": int(sel.sum()), "mean_pred": s[sel].mean(),
                         "obs_rate": y[sel].mean(), "positives": int(y[sel].sum())})
        rows.append({"model": m, "bin": "ECE", "n": len(s), "mean_pred": np.nan, "obs_rate": ece,
                     "positives": int(y.sum())})
    return pd.DataFrame(rows)


def purged_sensitivity(wide, reg, names) -> pd.DataFrame:
    """Same variants, but trained only on folds whose labels were fully known at the test date
    (as_of + HORIZON + DELAY <= T): 2026-10-11 (1 training fold) and 2026-10-18 (3-4 folds)."""
    from .. import settings
    from ..backtest import fold_metrics
    names = [n for n in names if not n.startswith(("e3_tuned", "e3_mono_tuned", "e6_", "e5_stack"))]
    rows = []
    for T in settings.TEST_FOLDS:
        train = [(a, *wide[a]) for a in settings.ALL_FOLDS if a < T and settings.label_known_by(a, T)]
        if not train:
            continue
        Xte, yte = wide[T]
        y = yte.to_numpy().astype(int)
        for n in names:
            m = fold_metrics(y, reg[n][2](train, Xte), False)
            rows.append({"model": n, "fold": T.isoformat(), "captured": m["captured"],
                         "positives": m["positives"], "recall": m["recall"], "auc": m["auc"]})
    return pd.DataFrame(rows)


def seed_robustness(wide, names=("pay_lgbm", "e1_d4_lgbm", "e2_haz_lgbm", "e12_lgbm", "e5_gxi_lgbm")) -> pd.DataFrame:
    """Re-run LightGBM variants with three disjoint seed sets: how much of a +-2 contracts
    difference is just seed noise?"""
    from . import variants as v
    from .. import settings
    from ..backtest import _pooled
    groups = {"pay_lgbm": (), "e1_d4_lgbm": ("d4",), "e2_haz_lgbm": ("haz",), "e12_lgbm": ("d4", "haz"),
              "e5_gxi_lgbm": ("gx", "gxi")}
    rows = []
    for tag, seeds in (("seeds0-4", (0, 1, 2, 3, 4)), ("seeds5-9", (5, 6, 7, 8, 9)),
                       ("seeds10-14", (10, 11, 12, 13, 14))):
        for n in names:
            f = v.lgbm_fitter(groups[n], seeds=seeds)
            parts = []
            for T in CONSERVATIVE:
                train = [(a, *wide[a]) for a in settings.ALL_FOLDS if a < T]
                Xte, yte = wide[T]
                parts.append((yte.to_numpy().astype(int), f(train, Xte)))
            p = _pooled(parts, False)
            rows.append({"model": n, "seeds": tag, "captured": p["captured"], "positives": p["positives"],
                         "recall": p["recall"], "auc": p["auc"]})
    return pd.DataFrame(rows)


def brier_deltas(preds: pd.DataFrame, names, reg, n_boot=1000, seed=7) -> pd.DataFrame:
    """Paired cluster bootstrap of the Brier-score difference against the reference (probabilistic
    variants only)."""
    df = preds[preds["fold"].isin([pd.Timestamp(f) for f in CONSERVATIVE])].reset_index(drop=True)
    cidx = df["client_code"].astype("category").cat.codes.to_numpy()
    n_cl = cidx.max() + 1
    y = df["y"].to_numpy()
    ref = (df[REFERENCE].to_numpy() - y) ** 2
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, n_cl, n_cl), minlength=n_cl)[cidx] for _ in range(n_boot)])
    rows = []
    for n in names:
        if n == REFERENCE or not reg[n][3]:
            continue
        d = (df[n].to_numpy() - y) ** 2 - ref
        boot = (w @ d) / w.sum(axis=1)
        rows.append({"model": n, "d_brier": d.mean(), "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5)})
    return pd.DataFrame(rows)


def gps_band_analysis(preds: pd.DataFrame, wide, n_boot=500, seed=11) -> pd.DataFrame:
    """E5: do the robust GPS signals say anything about delinquency once the payment score is known?

    (a) positive rate by flag inside the boundary band (ranks 10%-30% of the payment score, the
        contracts where a small score change decides who enters the top 20%);
    (b) logit(y) ~ logit(pay score) + flag, coefficient of the flag with a cluster-bootstrap CI.
    """
    from sklearn.linear_model import LogisticRegression
    flags = {"sudden_stop (>=3 days with signal and <20 km after active period)": ("gx_sudden_stop", lambda x: x >= 1),
             "worked share fell >= 0.3 (7d vs 28d)": ("gx_worked_drop", lambda x: x >= 0.3),
             "any no-signal day in last 7": ("gx_nosig_w7", lambda x: x > 0)}
    rows = []
    frames = []
    for T in CONSERVATIVE:
        g = preds[preds["fold"] == pd.Timestamp(T)].set_index("client_code")
        X = wide[T][0].loc[g.index]
        g = g.join(X[[c for c, _ in flags.values()]])
        g["q"] = g[REFERENCE].rank(ascending=False, method="first") / len(g)
        frames.append(g)
    df = pd.concat(frames)
    df["logit"] = np.log(np.clip(df[REFERENCE], 1e-4, 1 - 1e-4) / (1 - np.clip(df[REFERENCE], 1e-4, 1 - 1e-4)))
    band = (df["q"] > 0.10) & (df["q"] <= 0.30)
    cl = df.index.astype("category").codes
    rng = np.random.default_rng(seed)
    for label, (col, fn) in flags.items():
        f = df[col].map(lambda x: np.nan if pd.isna(x) else float(fn(x)))
        ok = f.notna()
        r = {"flag": label, "n_flagged_all": int((f == 1).sum()), "pos_rate_flagged_all": df.loc[f == 1, "y"].mean(),
             "pos_rate_unflagged_all": df.loc[f == 0, "y"].mean(),
             "n_flagged_band": int(((f == 1) & band).sum()), "pos_flagged_band": int(df.loc[(f == 1) & band, "y"].sum()),
             "pos_rate_flagged_band": df.loc[(f == 1) & band, "y"].mean(),
             "pos_rate_unflagged_band": df.loc[(f == 0) & band, "y"].mean()}
        Z = np.column_stack([df.loc[ok, "logit"], f[ok]])
        y = df.loc[ok, "y"].to_numpy()
        c = cl[ok.to_numpy()]
        coefs = []
        for b in range(n_boot):
            wts = np.bincount(rng.integers(0, cl.max() + 1, cl.max() + 1), minlength=cl.max() + 1)[c]
            if wts.sum() == 0 or f[ok].to_numpy()[wts > 0].std() == 0:
                continue
            m = LogisticRegression(C=1e6, max_iter=500).fit(Z, y, sample_weight=wts)
            coefs.append(m.coef_[0, 1])
        m = LogisticRegression(C=1e6, max_iter=500).fit(Z, y)
        r.update({"coef_flag": m.coef_[0, 1], "coef_lo": np.percentile(coefs, 2.5), "coef_hi": np.percentile(coefs, 97.5)})
        rows.append(r)
    return pd.DataFrame(rows)


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def write_tables_md(path, met, dec, brier, purged, seeds, band, rel) -> None:
    """Aggregate-only tables (counts and rates, no contract codes) ready to paste in VERSIONS.md."""
    cons = met[met["scope"] == "conservative"]
    per = cons.pivot_table(index="model", columns="fold", values="captured", sort=False).astype(int)
    pos = cons[cons["model"] == REFERENCE].set_index("fold")["positives"].astype(int)
    per.columns = [f"{c} (/{pos[c]})" for c in per.columns]
    d = dec.copy()
    d["recall 95% CI of delta"] = d.apply(lambda r: f"[{r.d_recall_lo:+.3f}, {r.d_recall_hi:+.3f}]", axis=1)
    d["AUC 95% CI of delta"] = d.apply(lambda r: f"[{r.d_auc_lo:+.3f}, {r.d_auc_hi:+.3f}]", axis=1)
    keep = ["model", "experiment", "captured", "recall", "d_recall", "recall 95% CI of delta", "auc", "d_auc",
            "AUC 95% CI of delta", "d_captured_f1", "d_captured_f2", "brier", "rule_recall_gain"]
    cen = met[met["scope"] == "censored_1018"][["model", "captured", "positives", "recall", "auc"]]
    parts = [("Captured positives in the top 20% per conservative fold", per.reset_index()),
             ("Pooled conservative folds vs reference, paired bootstrap", d[keep]),
             ("Brier delta vs reference (paired bootstrap)", brier),
             ("Purged sensitivity (labels fully known at test date)", purged),
             ("Seed robustness (three disjoint seed sets)", seeds),
             ("Fold 2026-10-18, right-censored, report only", cen),
             ("E5 GPS flags", band), ("Reliability (5 quantile bins, conservative folds)", rel)]
    path.write_text("\n\n".join(f"### {t}\n\n{_md(df)}" for t, df in parts))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--only", nargs="*", help="run only these variants (reference is always added)")
    ap.add_argument("--tag", default="v004", help="prefix of the output files")
    args = ap.parse_args()

    from .. import backtest, paths
    out = paths.output_dir()
    t0 = time.time()
    wide = prepare()
    print(f"[v004] tables ready in {time.time() - t0:.0f}s: "
          + ", ".join(f"{a}:{len(wide[a][0])}x{wide[a][0].shape[1]}" for a in wide), flush=True)
    tuned_log: list = []
    reg = registry(tuned_log)
    names = list(reg) if not args.only else [n for n in reg if n in set(args.only) | {REFERENCE}]
    preds = walk_forward(wide, reg, names)
    preds.to_parquet(out / f"{args.tag}_predictions.parquet", index=False)

    met = metrics_long(preds, names, reg)
    met.to_csv(out / f"{args.tag}_metrics.csv", index=False)
    cons = preds[preds["fold"].isin([pd.Timestamp(f) for f in CONSERVATIVE])]
    ci = backtest.bootstrap(cons, names, REFERENCE, "all", args.n_boot)
    ci.to_csv(out / f"{args.tag}_ci.csv", index=False)
    dec = decisions(met, ci, names, reg)
    dec.to_csv(out / f"{args.tag}_decisions.csv", index=False)
    rel = reliability(preds, [n for n in names if reg[n][3]])
    rel.to_csv(out / f"{args.tag}_reliability.csv", index=False)
    (out / f"{args.tag}_tuned_params.json").write_text(json.dumps(tuned_log, indent=1))
    brier = brier_deltas(preds, names, reg, args.n_boot)
    purged = purged_sensitivity(wide, reg, names)
    seeds = seed_robustness(wide)
    band = gps_band_analysis(preds, wide) if "e5_gxi_lgbm" in names else pd.DataFrame()
    for nm, df in (("brier_ci", brier), ("purged", purged), ("seed_robustness", seeds), ("gps_band", band)):
        df.to_csv(out / f"{args.tag}_{nm}.csv", index=False)
    write_tables_md(out / f"{args.tag}_tables.md", met, dec, brier, purged, seeds, band, rel)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    cols = ["model", "experiment", "captured", "positives", "recall", "d_recall", "d_recall_lo", "d_recall_hi",
            "auc", "d_auc", "d_captured_f1", "d_captured_f2", "brier", "rule_recall_gain"]
    print(dec[cols].round(4).to_string(index=False))
    print(f"[v004] done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    if not os.environ.get("TMPDIR"):
        os.environ["TMPDIR"] = os.path.expanduser("~/.cache/tmp")
    main()
