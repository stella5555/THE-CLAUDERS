"""Hypothesis test ("usage drops before non-payment") and one bonus operational finding.

Everything here is descriptive/aggregate. Outputs:
  * ``findings_numbers.json``  all numbers (confidential folder, used by RESULTS.md)
  * ``findings.md``            Spanish write-up for the team (no contract identifiers listed)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from eval import config
from eval.metrics import roc_auc

from . import paths, settings
from .backtest import KEY, build_fold_tables, load_inputs

RNG_SEED = 7
KEY_FEATURES = {
    "gps_chg7v21_km": "Recorrido (km): últimos 7 días vs 3 semanas previas",
    "gps_chg7v21_drive_h": "Horas de conducción: 7 días vs 3 semanas previas",
    "gps_chg7v21_active_h": "Horas activas: 7 días vs 3 semanas previas",
    "gps_chg7v21_worked_share": "Días trabajados: 7 días vs 3 semanas previas",
    "gps_chg3v28_km": "Recorrido (km): 3 días vs 28 días",
    "gps_chg14v14_km": "Recorrido (km): 14 días vs 14 previos",
    "gps_w14_nosig_share": "Proporción de días sin señal (14 días)",
    "gps_w14_night_share": "Proporción de conducción nocturna (14 días)",
    "gps_w14_harsh_per_100km": "Eventos bruscos por 100 km (14 días)",
    "gps_w28_km": "Nivel de uso: km por día con señal (28 días)",
    "gps_ev14_tamper_per_day": "Eventos de manipulación por día (14 días)",
}


def _auc_ci(y: np.ndarray, v: np.ndarray, cl: np.ndarray, n_boot: int, rng) -> tuple[float, float, float]:
    ok = ~np.isnan(v)
    y, v, cl = y[ok], v[ok], cl[ok]
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan"), float("nan"), float("nan")
    auc = roc_auc(y, v)
    uniq, inv = np.unique(cl, return_inverse=True)
    idx_by = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        rows = np.concatenate([idx_by[i] for i in pick])
        yy = y[rows]
        if 0 < yy.sum() < len(yy):
            boots.append(roc_auc(yy, v[rows]))
    return auc, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def feature_effects(D: pd.DataFrame, n_boot: int = 300) -> list[dict]:
    rng = np.random.default_rng(RNG_SEED)
    clean = (D["pay_n_open"].fillna(0) == 0) & (D["pay_n_late_last4"].fillna(0) == 0)
    rows = []
    for feat, label in KEY_FEATURES.items():
        for subset, mask in (("todos", slice(None)), ("historial_limpio", clean)):
            S = D[mask] if subset != "todos" else D
            v = S[feat].to_numpy(dtype=float)
            y = S["y"].to_numpy().astype(int)
            auc, lo, hi = _auc_ci(y, v, S[KEY].to_numpy(), n_boot, rng)
            ok = ~np.isnan(v)
            rows.append({
                "feature": feat, "descripcion": label, "subset": subset, "n": int(ok.sum()),
                "positives": int(y[ok].sum()),
                "median_pos": float(np.nanmedian(v[ok & (y == 1)])) if (ok & (y == 1)).any() else np.nan,
                "median_neg": float(np.nanmedian(v[ok & (y == 0)])),
                "auc": auc, "auc_lo": lo, "auc_hi": hi, "cliffs_delta": 2 * auc - 1,
            })
    return rows


def usage_drop_flag(D: pd.DataFrame, thresh: float = 0.7) -> dict:
    """Delinquency rate when the last-7-day km fell >= 30% vs the previous 3 weeks."""
    out = {}
    clean = (D["pay_n_open"].fillna(0) == 0) & (D["pay_n_late_last4"].fillna(0) == 0)
    for subset, S in (("todos", D), ("historial_limpio", D[clean])):
        r = S["gps_chg7v21_km"]
        flag = r <= thresh
        ok = r.notna()
        a, b = S[flag & ok], S[~flag & ok]
        out[subset] = {
            "n_flag": int(len(a)), "rate_flag": float(a["y"].mean()) if len(a) else np.nan,
            "n_noflag": int(len(b)), "rate_noflag": float(b["y"].mean()),
            "rel_risk": float(a["y"].mean() / b["y"].mean()) if len(a) and b["y"].mean() > 0 else np.nan,
            "pos_flag": int(a["y"].sum()),
        }
    return out


def event_study(cuotas: pd.DataFrame, gps: pd.DataFrame, n_boot: int = 200) -> dict:
    """Mean daily km relative to each contract's own baseline, around the due date of installments
    that did / did not reach DELAY_DAYS late. Baseline = days -28..-15 (signal days only)."""
    dates = pd.date_range(gps["date"].min(), gps["date"].max())
    km = (gps.pivot(index="unit_code", columns="date", values="km").reindex(columns=dates))
    unit_pos = {u: i for i, u in enumerate(km.index)}
    M = km.to_numpy(dtype=float)
    first, last = dates[0], dates[-1]
    c = cuotas[(cuotas["due_date"] >= first + pd.Timedelta(days=28))
               & (cuotas["due_date"] + pd.Timedelta(days=6) <= last)].copy()
    # installment-level label with the same rules as labels.py, for every due date in range
    final = pd.Timestamp(config.FINAL_CUTOFF)
    done = c["completed_date"].notna()
    c["y"] = np.where(c["is_refinanced"], 0.0,
                      np.where(done, (c["days_late"] >= config.DELAY_DAYS).astype(float),
                               np.where(c["due_date"] + pd.Timedelta(days=config.DELAY_DAYS) <= final, 1.0, np.nan)))
    c = c[c["y"].notna()]
    rel = np.arange(-14, 7)
    ratios = np.full((len(c), len(rel)), np.nan)
    for i, (u, d) in enumerate(zip(c["unit_code"], c["due_date"])):
        di = (d - first).days
        row = M[unit_pos[u]]
        base = np.nanmean(row[di - 28:di - 14]) if not np.all(np.isnan(row[di - 28:di - 14])) else np.nan
        if not base or np.isnan(base) or base < 5:
            continue
        ratios[i] = row[di + rel] / base
    y = c["y"].to_numpy()
    cl = c[KEY].to_numpy()

    def windows(R, yv):
        out = {}
        for name, sl in (("pre14_8", (rel >= -14) & (rel <= -8)), ("pre7_1", (rel >= -7) & (rel <= -1)),
                         ("due0_6", (rel >= 0) & (rel <= 6))):
            per = np.nanmean(R[:, sl], axis=1)
            for g, m in (("pos", yv == 1), ("neg", yv == 0)):
                out[f"{g}_{name}"] = float(np.nanmean(per[m]))
            out[f"diff_{name}"] = out[f"pos_{name}"] - out[f"neg_{name}"]
        return out

    point = windows(ratios, y)
    uniq, inv = np.unique(cl, return_inverse=True)
    idx_by = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(RNG_SEED)
    boots = {k: [] for k in point}
    for _ in range(n_boot):
        rows = np.concatenate([idx_by[i] for i in rng.integers(0, len(uniq), len(uniq))])
        w = windows(ratios[rows], y[rows])
        for k, v in w.items():
            boots[k].append(v)
    cis = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in boots.items()}
    curve = {"rel_day": rel.tolist(),
             "pos": np.nanmean(ratios[y == 1], axis=0).round(4).tolist(),
             "neg": np.nanmean(ratios[y == 0], axis=0).round(4).tolist()}
    return {"n_installments": int(len(c)), "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
            "point": point, "ci": cis, "curve": curve}


def persistence_and_timing(cuotas: pd.DataFrame, D: pd.DataFrame) -> dict:
    """Bonus finding: lateness is sticky, and half of the delinquents are 'new' at the cutoff."""
    final = pd.Timestamp(config.FINAL_CUTOFF)
    c = cuotas[cuotas["due_date"] + pd.Timedelta(days=config.DELAY_DAYS) <= final].copy()
    done = c["completed_date"].notna()
    c["pos"] = np.where(c["is_refinanced"], 0, np.where(done, c["days_late"] >= config.DELAY_DAYS, 1)).astype(int)
    c["late_days"] = np.where(done, c["days_late"], (final - c["due_date"]).dt.days)
    c = c.sort_values([KEY, "due_date"])
    c["prev_late"] = c.groupby(KEY)["late_days"].shift(1)
    c["prev_pos"] = c.groupby(KEY)["pos"].shift(1)
    c = c[c["prev_late"].notna()]
    buckets = pd.cut(c["prev_late"], [-100, 0, 3, 6, 1000], labels=["a_tiempo(<=0)", "1-3", "4-6", "7+"])
    pers = c.groupby(buckets, observed=True)["pos"].agg(["mean", "size"]).reset_index()
    pers.columns = ["prev_late_bucket", "rate_next_ge_delay", "n"]
    # day of week of the due date
    c["dow"] = c["due_date"].dt.dayofweek
    dow = c.groupby("dow")["pos"].agg(["mean", "size"]).reset_index()
    # new vs already delinquent among positives (test folds)
    test = D[D["fold"].isin([pd.Timestamp(d) for d in settings.TEST_FOLDS])]
    pos = test[test["y"] == 1]
    already = (pos["pay_n_open_ge_delay"].fillna(0) > 0)
    mild = ((~already) & ((pos["pay_n_open_late"].fillna(0) > 0) | (pos["pay_dpd_last"].fillna(0) > 0)))
    return {
        "persistence": pers.to_dict("records"),
        "dow": dow.to_dict("records"),
        "positives_test": int(len(pos)),
        "share_already_delinquent": float(already.mean()),
        "share_new_with_prior_lateness": float(mild.mean()),
        "share_new_clean_history": float((~already & ~mild).mean()),
    }


def subgroup_model_comparison(D: pd.DataFrame, n_boot: int = 500) -> dict:
    """OOF predictions of the backtest: payments-only vs payments+GPS where payments alone give no
    warning (no open installment, no late payment in the last 4)."""
    pred = pd.read_parquet(paths.output_dir() / "backtest_predictions.parquet")
    feats = D[["fold", KEY, "pay_n_open", "pay_n_late_last4"]]
    pred = pred.merge(feats, left_on=["fold", KEY], right_on=["fold", KEY], how="left")
    clean = pred[(pred["pay_n_open"].fillna(0) == 0) & (pred["pay_n_late_last4"].fillna(0) == 0)]
    out = {"n": int(len(clean)), "positives": int(clean["y"].sum()), "models": {}}
    rng = np.random.default_rng(RNG_SEED)
    cl = clean[KEY].to_numpy()
    uniq, inv = np.unique(cl, return_inverse=True)
    idx_by = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    y = clean["y"].to_numpy()
    for m in ("pay_lgbm", "gps_lgbm", "pay_gps_lgbm", "pay_gpschg_lgbm"):
        s = clean[m].to_numpy()
        auc = roc_auc(y, s)
        diffs, aucs = [], []
        for _ in range(n_boot):
            rows = np.concatenate([idx_by[i] for i in rng.integers(0, len(uniq), len(uniq))])
            if 0 < y[rows].sum() < len(rows):
                aucs.append(roc_auc(y[rows], s[rows]))
                diffs.append(aucs[-1] - roc_auc(y[rows], clean["pay_lgbm"].to_numpy()[rows]))
        out["models"][m] = {"auc": auc, "auc_lo": float(np.percentile(aucs, 2.5)),
                            "auc_hi": float(np.percentile(aucs, 97.5)),
                            "d_vs_pay_lo": float(np.percentile(diffs, 2.5)),
                            "d_vs_pay_hi": float(np.percentile(diffs, 97.5))}
    return out


def all_fold_table(tables: dict) -> pd.DataFrame:
    rows = []
    for a in settings.ALL_FOLDS:
        X, y = tables[a]
        d = X.copy()
        d["y"] = y.to_numpy()
        d["fold"] = pd.Timestamp(a)
        rows.append(d.reset_index())
    return pd.concat(rows, ignore_index=True)


def run_findings() -> dict:
    cuotas, gps = load_inputs()
    tables = build_fold_tables(cuotas, gps)
    D = all_fold_table(tables)
    res = {
        "effects": feature_effects(D),
        "usage_drop": usage_drop_flag(D),
        "event_study": event_study(cuotas, gps),
        "bonus": persistence_and_timing(cuotas, D),
        "subgroup": subgroup_model_comparison(D),
        "n_rows_descriptive": int(len(D)),
    }
    (paths.output_dir() / "findings_numbers.json").write_text(json.dumps(res, indent=1, default=float))
    from .report import write_findings_md
    write_findings_md(res)
    return res
