"""Walk-forward backtest, metrics with bootstrap CIs and model selection.

Protocol (eval/README.md): for each test as-of date T, train on earlier as-of folds only and
predict the contracts labelled at T. Never a random KFold across time.

* ``standard``  walk-forward: train on every fold with as_of < T.
* ``purged``    sensitivity: train only on folds whose labels were fully known at T
                (as_of + HORIZON + DELAY <= T), i.e. no label information from the future.

Metrics per fold and pooled (micro-average of the per-fold top-20% selections):
recall@top20% (primary, with absolute counts), precision@20%, lift@20%, ROC AUC, Brier.
Bootstrap CIs resample contracts (all their fold rows together), 1000 draws.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from eval import config
from eval.metrics import recall_at_top_k, roc_auc

from . import labels, paths, settings
from .features import build_features
from .gps_daily import build_gps_daily
from .models import SPECS, fit_predict

KEY = "client_code"


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    return labels.load_cuotas(), build_gps_daily()


def build_fold_tables(cuotas: pd.DataFrame, gps: pd.DataFrame) -> dict:
    """as_of -> (X, y) with y NaN-free (unobservable contracts removed)."""
    tables, template = {}, None
    for as_of in settings.ALL_FOLDS:
        y = labels.contract_labels(cuotas, as_of)
        if y.empty:                       # no contract labelled under the current rules
            continue
        X = build_features(as_of, cuotas, gps, clients=list(y.index))
        tables[as_of] = (X.loc[y.index], y)
        template = X.iloc[0:0] if template is None else template
    for as_of in settings.ALL_FOLDS:
        if as_of not in tables:
            tables[as_of] = (template.copy(), pd.Series(dtype="float64", name="y"))
    return tables


MIN_OBSERVABLE = 20   # a test fold needs this many known positives AND negatives to be scored


def unobservable_test_folds(tables: dict, min_n: int = MIN_OBSERVABLE) -> list:
    """Test folds whose labels cannot be scored under the current rules (e.g. a threshold larger
    than what the data snapshot can still show for the last cutoff)."""
    return [a for a in settings.TEST_FOLDS
            if int(tables[a][1].sum()) < min_n or int((tables[a][1] == 0).sum()) < min_n]


def run_walk_forward(tables: dict, model_names=None, purged: bool = False,
                     verbose: bool = True) -> pd.DataFrame:
    names = model_names or list(SPECS)
    rows = []
    for T in settings.TEST_FOLDS:
        train_folds = [a for a in settings.ALL_FOLDS if a < T
                       and (not purged or settings.label_known_by(a, T))]
        if not train_folds:
            continue
        Xtr = pd.concat([tables[a][0] for a in train_folds])
        ytr = pd.concat([tables[a][1] for a in train_folds]).to_numpy().astype(int)
        if len(Xtr) == 0 or len(set(ytr)) < 2:      # nothing (or one class) to learn from under this rule
            continue
        Xte, yte = tables[T]
        out = pd.DataFrame({KEY: Xte.index, "fold": pd.Timestamp(T), "y": yte.to_numpy().astype(int)})
        out["had_open_delay"] = (Xte["pay_n_open_ge_delay"].fillna(0) > 0).to_numpy()
        for name in names:
            out[name] = fit_predict(SPECS[name], Xtr, ytr, Xte)
        rows.append(out)
        if verbose:
            print(f"[backtest{' purged' if purged else ''}] fold {T}: train={len(Xtr)} "
                  f"({len(train_folds)} folds) test={len(Xte)} pos={int(yte.sum())}", flush=True)
    if not rows:
        return pd.DataFrame(columns=[KEY, "fold", "y", "had_open_delay", *names])
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------------------ metrics
def _topk(n: int) -> int:
    return max(1, math.ceil(round(config.TOP_FRAC * n, 9)))


def fold_metrics(y: np.ndarray, s: np.ndarray, with_brier: bool) -> dict:
    n, pos = len(y), int(y.sum())
    k = _topk(n)
    rec = recall_at_top_k(y, s, config.TOP_FRAC)
    captured = rec * pos if pos else float("nan")
    prec = captured / k if pos else float("nan")
    base = pos / n
    return {
        "n": n, "positives": pos, "base_rate": base, "k": k, "captured": captured,
        "recall": rec, "precision": prec, "lift": prec / base if base else float("nan"),
        "max_recall": min(k, pos) / pos if pos else float("nan"),
        "auc": roc_auc(y, s) if 0 < pos < n else float("nan"),
        "brier": float(np.mean((s - y) ** 2)) if with_brier else float("nan"),
    }


def _pooled(parts: list[tuple[np.ndarray, np.ndarray]], with_brier: bool) -> dict:
    ms = [fold_metrics(y, s, with_brier) for y, s in parts]
    pos = sum(m["positives"] for m in ms)
    n = sum(m["n"] for m in ms)
    captured = sum(m["captured"] for m in ms)
    k = sum(m["k"] for m in ms)
    y_all = np.concatenate([y for y, _ in parts])
    s_all = np.concatenate([s for _, s in parts])
    return {
        "n": n, "positives": pos, "base_rate": pos / n, "k": k, "captured": captured,
        "recall": captured / pos, "precision": captured / k, "lift": (captured / k) / (pos / n),
        "max_recall": sum(min(m["k"], m["positives"]) for m in ms) / pos,
        "auc": roc_auc(y_all, s_all),
        "brier": float(np.mean((s_all - y_all) ** 2)) if with_brier else float("nan"),
    }


PROB_MODELS = {n for n, s in SPECS.items() if s.kind != "rule"}


def metrics_table(preds: pd.DataFrame, models: list[str], variant: str = "all") -> pd.DataFrame:
    if preds.empty:                      # no observable fold under the current rules
        return pd.DataFrame()
    df = preds if variant == "all" else preds[~preds["had_open_delay"]]
    rows = []
    for m in models:
        parts = []
        for fold, g in df.groupby("fold"):
            y, s = g["y"].to_numpy(), g[m].to_numpy()
            if y.sum() == 0:
                continue
            parts.append((y, s))
            rows.append({"model": m, "fold": fold.date().isoformat(), "variant": variant,
                         **fold_metrics(y, s, m in PROB_MODELS)})
        if parts:
            rows.append({"model": m, "fold": "pooled", "variant": variant,
                         **_pooled(parts, m in PROB_MODELS)})
    return pd.DataFrame(rows)


def bootstrap(preds: pd.DataFrame, models: list[str], reference: str, variant: str = "all",
              n_boot: int = settings.N_BOOT, seed: int = 123) -> pd.DataFrame:
    """Percentile CIs (cluster bootstrap over contracts) for pooled/per-fold recall, AUC and the
    paired difference of each model vs ``reference``."""
    df = (preds if variant == "all" else preds[~preds["had_open_delay"]]).reset_index(drop=True)
    clients = df[KEY].astype("category")
    cidx = clients.cat.codes.to_numpy()
    n_cl = len(clients.cat.categories)
    folds = sorted(df["fold"].unique())
    fold_rows = {f: np.flatnonzero((df["fold"] == f).to_numpy()) for f in folds}
    rng = np.random.default_rng(seed)
    keys = [*(f.date().isoformat() for f in folds), "pooled"]
    acc: dict[tuple[str, str, str], list[float]] = {}

    def put(model, key, metric, val):
        acc.setdefault((model, key, metric), []).append(val)

    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, n_cl, n_cl), minlength=n_cl)
        res: dict[tuple[str, str], tuple[float, float]] = {}
        for m in models:
            cap_tot = pos_tot = 0.0
            ys, ss = [], []
            for f in folds:
                rows = fold_rows[f]
                rep = np.repeat(rows, counts[cidx[rows]])
                y, s = df["y"].to_numpy()[rep], df[m].to_numpy()[rep]
                if len(y) == 0 or y.sum() == 0:
                    continue
                r = recall_at_top_k(y, s, config.TOP_FRAC)
                cap_tot += r * y.sum()
                pos_tot += y.sum()
                ys.append(y)
                ss.append(s)
                res[(m, f.date().isoformat())] = (r, roc_auc(y, s) if 0 < y.sum() < len(y) else np.nan)
            if pos_tot:
                y_all, s_all = np.concatenate(ys), np.concatenate(ss)
                res[(m, "pooled")] = (cap_tot / pos_tot, roc_auc(y_all, s_all))
        for (m, key), (r, a) in res.items():
            put(m, key, "recall", r)
            put(m, key, "auc", a)
            ref = res.get((reference, key))
            if ref is not None:
                put(m, key, "d_recall", r - ref[0])
                put(m, key, "d_auc", a - ref[1])
    rows = []
    for (m, key, metric), vals in acc.items():
        v = np.array(vals, dtype=float)
        v = v[~np.isnan(v)]
        rows.append({"model": m, "fold": key, "metric": metric, "lo": np.percentile(v, 2.5),
                     "hi": np.percentile(v, 97.5), "p_gt0": float((v > 0).mean())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------ selection
TIE_PP = 0.01   # recall differences below 1 pp (about 4 of 415 positives) count as a tie
# The shipped model must be explainable with SHAP TreeExplainer, so the pool is the LightGBM family
# that can score contracts (GPS-only is a hypothesis probe, not a deliverable).
FINAL_POOL = [n for n, s in SPECS.items() if s.kind == "lgbm" and not n.startswith("gps_")]


def choose_model(pooled: pd.DataFrame, candidates: list[str], tie_pp: float = TIE_PP) -> tuple[str, str]:
    """Highest pooled recall@20%; anything within ``tie_pp`` of the best is a tie and the
    simplest model (SPECS[...].complexity) wins."""
    p = pooled.set_index("model").loc[candidates]
    best = p["recall"].max()
    tied = [m for m in candidates if p.loc[m, "recall"] >= best - tie_pp]
    pick = min(tied, key=lambda m: SPECS[m].complexity)
    top = p["recall"].idxmax()
    why = (f"best pooled recall@20% is {top} ({best:.3f}); models within {tie_pp * 100:.0f} pp: "
           f"{', '.join(tied)}; simplest among them: {pick}")
    return pick, why


def run_all(n_boot: int = settings.N_BOOT) -> dict:
    cuotas, gps = load_inputs()
    tables = build_fold_tables(cuotas, gps)
    dropped = unobservable_test_folds(tables)
    if dropped:
        print(f"[backtest] WARNING: test fold(s) {[d.isoformat() for d in dropped]} are not observable "
              "under the current rules and are excluded", flush=True)
    folds_before = {"all": settings.ALL_FOLDS, "test": settings.TEST_FOLDS}
    settings.drop_folds(dropped)
    base_rates = {a.isoformat(): {"n": len(tables[a][1]), "positives": int(tables[a][1].sum()),
                                  "base_rate": float(tables[a][1].mean())} for a in folds_before["all"]}
    models = list(SPECS)
    preds = run_walk_forward(tables, models)
    out = paths.output_dir()
    preds.to_parquet(out / "backtest_predictions.parquet", index=False)

    tbl = pd.concat([metrics_table(preds, models, "all"), metrics_table(preds, models, "new")])
    cis = pd.concat([bootstrap(preds, models, "pay_lgbm", "all", n_boot).assign(variant="all"),
                     bootstrap(preds, models, "pay_lgbm", "new", n_boot).assign(variant="new")])
    tbl.to_csv(out / "backtest_metrics.csv", index=False)
    cis.to_csv(out / "backtest_ci.csv", index=False)

    purged_models = ["rule_baseline", "pay_logit", "pay_lgbm", "gps_lgbm", "pay_gpschg_lgbm", "pay_gps_lgbm"]
    pp = run_walk_forward(tables, purged_models, purged=True)
    ptbl = pd.concat([metrics_table(pp, purged_models, "all"), metrics_table(pp, purged_models, "new")])
    ptbl.to_csv(out / "backtest_metrics_purged.csv", index=False)

    pooled_all = tbl[(tbl["fold"] == "pooled") & (tbl["variant"] == "all")]
    overall = [m for m in models if m != "rule_baseline"]
    best_overall, why_overall = choose_model(pooled_all, overall, tie_pp=0.0)
    pick, why = choose_model(pooled_all, FINAL_POOL)
    pooled_i = pooled_all.set_index("model")
    summary = {"base_rates": base_rates, "chosen_model": pick, "choice_reason": why,
               "best_overall_model": best_overall, "best_overall_recall": float(pooled_i.loc[best_overall, "recall"]),
               "pool": FINAL_POOL, "tie_pp": TIE_PP,
               "pool_best_recall": float(pooled_i.loc[FINAL_POOL, "recall"].max()),
               "tied_models": [m for m in FINAL_POOL if pooled_i.loc[m, "recall"]
                               >= pooled_i.loc[FINAL_POOL, "recall"].max() - TIE_PP],
               "test_folds": [d.isoformat() for d in settings.TEST_FOLDS],
               "dropped_folds": [d.isoformat() for d in dropped],
               "config": {"DELAY_DAYS": config.DELAY_DAYS, "HORIZON_DAYS": config.HORIZON_DAYS,
                          "TOP_FRAC": config.TOP_FRAC}}
    (out / "backtest_summary.json").write_text(json.dumps(summary, indent=2))
    print(why_overall, "|", why)
    return summary
