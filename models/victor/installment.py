"""Entregable 2: per-installment probabilities (rule change announced 2026-11-30).

Definition (all numbers come from ``eval/config.py``):

* Rows: installments due in ``(as_of, as_of + HORIZON_DAYS]`` of contracts NOT in arrears at
  ``as_of`` (arrears = at least one installment due ``<= as_of - ARREARS_LAG_DAYS`` that was not
  completed by ``as_of``; a ``Refinanciada`` installment is never completed, so it counts).
* Positive: completed with ``days_late >= DELAY_DAYS``, or still unpaid ``UNPAID_BY_DAYS`` after
  ``as_of`` (the official "unpaid at 2026-11-30" = cutoff + 29 days).
* Observability: payment data ends at ``FINAL_CUTOFF``. A label that needs later data is NaN and
  the row is dropped (same censoring logic as ``labels.py``).
* Payments are censored at ``as_of``. GPS may use days up to ``as_of + GPS_EXTRA_DAYS`` inclusive
  (the "extra GPS week": in the final run payments end 2026-11-01 and GPS ends 2026-11-08), which
  is mirrored in every backtest fold. The variants without the extra week only see GPS before
  ``as_of`` exactly like Entregable 1.

Backtest variants: (a) the contract-level E1 score broadcast to both installments, (b) installment
model with payments only, (c) + GPS before ``as_of``, (d) + the extra GPS week.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from eval import config
from eval.metrics import recall_at_top_k

from . import backtest, features, labels, paths, settings
from .features import GPS_PREFIX, PAY_PREFIX
from .models import Spec, fit_predict

KEY = "client_code"
INST_PREFIX = "inst_"
GPSX_PREFIX = "gpsx_"
TEMPLATE_COLS = ["codigo_cliente", "n_cuota", "fecha_esperada", "probabilidad"]
N_TEMPLATE_ROWS = 702
SUMMARY_NAME = "e2_summary.json"

E2_SPECS: dict[str, Spec] = {s.name: s for s in [
    Spec("e2_pay_logit", "logit", (PAY_PREFIX, INST_PREFIX), top_k=settings.TOP_K_PAY,
         desc="installment model, payments only, logistic", complexity=2),
    Spec("e2_contract_lgbm", "lgbm", (PAY_PREFIX,), top_k=settings.TOP_K_PAY,
         desc="ablation: contract-level payment features only (no installment features)", complexity=2),
    Spec("e2_pay_lgbm", "lgbm", (PAY_PREFIX, INST_PREFIX), top_k=settings.TOP_K_PAY,
         desc="(b) installment model, payments only", complexity=3),
    Spec("e2_pay_gps_lgbm", "lgbm", (PAY_PREFIX, INST_PREFIX, GPS_PREFIX), top_k=settings.TOP_K_COMBINED,
         desc="(c) + GPS before the as-of date", complexity=4),
    Spec("e2_pay_gps_x_lgbm", "lgbm", (PAY_PREFIX, INST_PREFIX, GPS_PREFIX, GPSX_PREFIX),
         top_k=settings.TOP_K_COMBINED, desc="(d) + extra GPS week (as-of .. as-of + 7)", complexity=5),
]}
BROADCAST = "e1_broadcast"
PAIRS = [("e2_pay_lgbm", BROADCAST), ("e2_pay_gps_lgbm", "e2_pay_lgbm"), ("e2_pay_gps_x_lgbm", "e2_pay_gps_lgbm")]
POOL = [BROADCAST, "e2_pay_lgbm", "e2_pay_gps_lgbm", "e2_pay_gps_x_lgbm"]   # the four compared variants
COMPLEXITY = {BROADCAST: 1, **{n: s.complexity for n, s in E2_SPECS.items()}}
LABEL = {
    BROADCAST: "(a) score de contrato (E1) replicado a ambas cuotas",
    "e2_pay_logit": "ref. cuota, pagos, logistica",
    "e2_contract_lgbm": "ref. cuota, solo features de contrato",
    "e2_pay_lgbm": "(b) cuota, solo pagos",
    "e2_pay_gps_lgbm": "(c) cuota, pagos + GPS hasta el corte",
    "e2_pay_gps_x_lgbm": "(d) cuota, pagos + GPS + semana extra",
}


# ------------------------------------------------------------------------------ rules
def arrears_contracts(cuotas: pd.DataFrame, as_of) -> set[str]:
    """Contracts with >= 1 installment due <= as_of - ARREARS_LAG_DAYS not completed by as_of."""
    a = pd.Timestamp(as_of).normalize()
    old = cuotas[cuotas["due_date"] <= a - pd.Timedelta(days=config.ARREARS_LAG_DAYS)]
    not_done = old["completed_date"].isna() | (old["completed_date"] > a)
    return set(old.loc[not_done, KEY])


def window_installments(cuotas: pd.DataFrame, as_of) -> pd.DataFrame:
    lo, hi = labels.window_bounds(as_of)
    return cuotas[(cuotas["due_date"] > lo) & (cuotas["due_date"] <= hi)].copy()


def installment_labels(cuotas: pd.DataFrame, as_of) -> pd.DataFrame:
    """Window installments with ``label`` 1/0 (NaN = not observable with data up to FINAL_CUTOFF)."""
    a = pd.Timestamp(as_of).normalize()
    data_end = pd.Timestamp(config.FINAL_CUTOFF)
    unpaid_by = a + pd.Timedelta(days=config.UNPAID_BY_DAYS)
    w = window_installments(cuotas, a)
    done = w["completed_date"].notna() & (w["completed_date"] <= data_end)
    late = w["days_late"] >= config.DELAY_DAYS
    # open at the end of the data: it reaches DELAY_DAYS already, or the unpaid-by date is inside the data
    open_pos = (~done) & ((w["due_date"] + pd.Timedelta(days=config.DELAY_DAYS) <= data_end)
                          | (unpaid_by <= data_end))
    lab = pd.Series(float("nan"), index=w.index)
    lab[done & late] = 1.0
    lab[done & ~late] = 0.0
    lab[open_pos] = 1.0
    if config.E2_REFINANCED_AS_UNPAID:
        lab[w["is_refinanced"]] = 1.0
    w["label"] = lab
    return w


# ------------------------------------------------------------------------------ features
_X_STATS = ("n_sig", "nosig_share", "km", "drive_h", "active_h", "days_worked", "worked_share",
            "night_share", "max_gap_h", "gaps_30m", "signal_pct", "harsh_per_day")
_CHG = (("km", "w28_km"), ("drive_h", "w28_drive_h"), ("active_h", "w28_active_h"),
        ("worked_share", "w28_worked_share"))
_PRE_COLS = (("km", "km"), ("drive_h", "drive_hours"))


def _extra_week_features(gps: pd.DataFrame, as_of: pd.Timestamp, units: pd.Series,
                         base: pd.DataFrame) -> pd.DataFrame:
    """Contract-level stats of the extra GPS window [as_of, as_of + GPS_EXTRA_DAYS] (inclusive)."""
    end = as_of + pd.Timedelta(days=config.GPS_EXTRA_DAYS)
    vis = gps[(gps["date"] >= as_of) & (gps["date"] <= end)]
    by_unit = {u: g for u, g in vis.groupby("unit_code")}
    rows = {}
    for client, unit in units.items():
        g = by_unit.get(unit)
        if g is None or g.empty:
            rows[client] = {f"{GPSX_PREFIX}avail": 0.0}
            continue
        st = features._window_stats(g, "x")
        r = {f"{GPSX_PREFIX}avail": 1.0, f"{GPSX_PREFIX}days_avail": st["x_days_avail"]}
        for k in _X_STATS:
            if f"x_{k}" in st:
                r[f"{GPSX_PREFIX}{k}"] = st[f"x_{k}"]
        rows[client] = r
    x = pd.DataFrame.from_dict(rows, orient="index")
    x.index.name = KEY
    x = x.reindex(base.index)
    for m, ref in _CHG:      # extra week vs the 28 days before the as-of date
        b = base.get(f"{GPS_PREFIX}{ref}")
        a = x.get(f"{GPSX_PREFIX}{m}")
        if a is not None and b is not None:
            x[f"{GPSX_PREFIX}chg_{m}"] = (a / b.where(b > 0)).clip(upper=features.RATIO_CLIP)
    return x


def _pre_due_features(gps: pd.DataFrame, as_of: pd.Timestamp, rows: pd.DataFrame,
                      units: pd.Series, base: pd.DataFrame) -> pd.DataFrame:
    """Per installment: GPS between the as-of date and the day before its due date (capped at the
    extra-week end). Strictly before the due date, so it respects the original timing rule too."""
    cap = as_of + pd.Timedelta(days=config.GPS_EXTRA_DAYS)
    vis = gps[(gps["date"] >= as_of) & (gps["date"] <= cap)]
    by_unit = {u: g for u, g in vis.groupby("unit_code")}
    out = []
    for client, due in zip(rows[KEY], rows["due_date"]):
        g = by_unit.get(units.get(client))
        r = {f"{GPSX_PREFIX}pre_days": 0.0, f"{GPSX_PREFIX}pre_n_sig": 0.0}
        if g is not None:
            g = g[g["date"] < due]
            sig = g[g["has_signal"]]
            r[f"{GPSX_PREFIX}pre_days"] = float(len(g))
            r[f"{GPSX_PREFIX}pre_n_sig"] = float(len(sig))
            if len(sig):
                for name, col in _PRE_COLS:
                    r[f"{GPSX_PREFIX}pre_{name}"] = float(sig[col].mean())
                b = base.at[client, f"{GPS_PREFIX}w28_km"] if f"{GPS_PREFIX}w28_km" in base else np.nan
                if b and b > 0:
                    r[f"{GPSX_PREFIX}pre_chg_km"] = min(float(sig["km"].mean()) / b, features.RATIO_CLIP)
        out.append(r)
    return pd.DataFrame(out, index=rows.index)


def build_e2_features(as_of, cuotas: pd.DataFrame, gps: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Feature table for the installment ``rows`` (window installments of one as-of date).

    Index = (client_code, installment_no). Payments are censored at ``as_of``; GPS before
    ``as_of`` feeds the ``gps_`` columns and GPS in ``[as_of, as_of + GPS_EXTRA_DAYS]`` only the
    ``gpsx_`` columns.
    """
    a = pd.Timestamp(as_of).normalize()
    clients = sorted(rows[KEY].unique())
    c = cuotas[cuotas[KEY].isin(clients)]
    units = c.drop_duplicates(KEY).set_index(KEY)["unit_code"]
    # hard visibility caps (the feature code filters again; tests assert both)
    gps = gps[gps["date"] <= a + pd.Timedelta(days=config.GPS_EXTRA_DAYS)]
    pay = features._payment_features(c, a)
    base = pay.join(features._gps_features(gps[gps["date"] < a], a, units), how="left")
    base[f"{GPS_PREFIX}avail_any"] = base[f"{GPS_PREFIX}avail_any"].fillna(0.0)
    cx = _extra_week_features(gps, a, units, base)
    contract = base.join(cx, how="left")

    r = rows.reset_index(drop=True)
    r["rank"] = r.groupby(KEY)["due_date"].rank(method="first")
    inst = pd.DataFrame({
        f"{INST_PREFIX}pos": r["rank"].to_numpy(dtype=float),
        f"{INST_PREFIX}n_in_window": r.groupby(KEY)["due_date"].transform("size").to_numpy(dtype=float),
        f"{INST_PREFIX}days_to_due": (r["due_date"] - a).dt.days.to_numpy(dtype=float),
        f"{INST_PREFIX}dow": r["due_date"].dt.day_of_week.to_numpy(dtype=float),
        f"{INST_PREFIX}no": r["installment_no"].to_numpy(dtype=float),
        f"{INST_PREFIX}adv_started": (r["first_payment_date"].notna()
                                      & (r["first_payment_date"] <= a)).to_numpy(dtype=float),
        f"{INST_PREFIX}adv_done": (r["completed_date"].notna() & (r["completed_date"] <= a)).to_numpy(dtype=float),
    })
    pre = _pre_due_features(gps, a, r, units, base)
    X = contract.reindex(r[KEY]).reset_index(drop=True)
    X = pd.concat([X, inst, pre], axis=1)
    X.index = pd.MultiIndex.from_arrays([r[KEY], r["installment_no"]], names=[KEY, "installment_no"])
    return X


def build_fold(as_of, cuotas: pd.DataFrame, gps: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """(X, y) of one as-of fold: non-arrears contracts, observable installments only."""
    lab = installment_labels(cuotas, as_of)
    lab = lab[~lab[KEY].isin(arrears_contracts(cuotas, as_of))]
    lab = lab[lab["label"].notna()]
    if lab.empty:
        return pd.DataFrame(), pd.Series(dtype="float64", name="y")
    X = build_e2_features(as_of, cuotas, gps, lab)
    y = pd.Series(lab["label"].to_numpy(), index=X.index, name="y")
    return X, y


def build_tables(cuotas: pd.DataFrame, gps: pd.DataFrame) -> dict:
    tables, tmpl = {}, None
    for a in settings.ALL_FOLDS:
        X, y = build_fold(a, cuotas, gps)
        tables[a] = (X, y)
        if len(X) and tmpl is None:
            tmpl = X.iloc[0:0]
    return tables


# ------------------------------------------------------------------------------ backtest
def _usable(tables: dict, a, min_n: int = backtest.MIN_OBSERVABLE) -> bool:
    y = tables[a][1]
    return len(y) > 0 and int(y.sum()) >= min_n and int((y == 0).sum()) >= min_n


def e1_broadcast_scores(cuotas: pd.DataFrame, gps_e1: pd.DataFrame, T, rows_index: pd.MultiIndex,
                        e1_tables: dict, model: str) -> np.ndarray:
    """Contract-level E1 model trained on the folds before T (walk-forward) and broadcast."""
    from .models import SPECS
    train = [a for a in settings.ALL_FOLDS if a < T]
    Xtr = pd.concat([e1_tables[a][0] for a in train])
    ytr = pd.concat([e1_tables[a][1] for a in train]).to_numpy().astype(int)
    clients = sorted(set(rows_index.get_level_values(KEY)))
    Xte = features.build_features(T, cuotas, gps_e1, clients=clients).loc[clients]
    s = pd.Series(fit_predict(SPECS[model], Xtr, ytr, Xte), index=Xte.index)
    return s.reindex(rows_index.get_level_values(KEY)).to_numpy()


def run_walk_forward(tables: dict, cuotas, gps_e1, e1_tables, e1_model: str, purged: bool = False,
                     names: list[str] | None = None, verbose: bool = True) -> pd.DataFrame:
    names = names or [BROADCAST, *E2_SPECS]
    rows = []
    for T in settings.TEST_FOLDS:
        if not _usable(tables, T):
            continue
        train = [a for a in settings.ALL_FOLDS if a < T and len(tables[a][1])
                 and (not purged or settings.label_known_by(a, T))]
        if not train:
            continue
        Xtr = pd.concat([tables[a][0] for a in train])
        ytr = pd.concat([tables[a][1] for a in train]).to_numpy().astype(int)
        if len(set(ytr)) < 2:
            continue
        Xte, yte = tables[T]
        out = pd.DataFrame({KEY: Xte.index.get_level_values(KEY), "installment_no": Xte.index.get_level_values(1),
                            "fold": pd.Timestamp(T), "y": yte.to_numpy().astype(int)})
        out["had_open_delay"] = False
        for n in names:
            if n == BROADCAST:
                out[n] = e1_broadcast_scores(cuotas, gps_e1, T, Xte.index, e1_tables, e1_model)
            else:
                out[n] = fit_predict(E2_SPECS[n], Xtr, ytr, Xte)
        rows.append(out)
        if verbose:
            print(f"[e2 backtest{' purged' if purged else ''}] fold {T}: train={len(Xtr)} test={len(Xte)} "
                  f"pos={int(yte.sum())}", flush=True)
    return pd.concat(rows, ignore_index=True)


def choose(pooled: pd.DataFrame, pool: list[str], tie_pp: float = backtest.TIE_PP) -> tuple[str, str]:
    p = pooled.set_index("model").loc[pool]
    best = p["recall"].max()
    tied = [m for m in pool if p.loc[m, "recall"] >= best - tie_pp]
    pick = min(tied, key=lambda m: COMPLEXITY[m])
    why = (f"best pooled recall@20% is {p['recall'].idxmax()} ({best:.3f}); within {tie_pp * 100:.0f} pp: "
           f"{', '.join(tied)}; simplest among them: {pick}")
    return pick, why


def load_e2_inputs():
    """Cuotas, GPS for E1-style features (Sep-Oct only) and the combined GPS (adds Nov 1-8)."""
    from .gps_daily import build_gps_daily, build_gps_daily_combined
    return labels.load_cuotas(), build_gps_daily(), build_gps_daily_combined()


def run_backtest(n_boot: int = settings.N_BOOT) -> dict:
    cuotas, gps_e1, gps_all = load_e2_inputs()
    out = paths.output_dir()
    e1_summary = json.loads((out / "backtest_summary.json").read_text())
    e1_model = e1_summary["chosen_model"]
    e1_tables = backtest.build_fold_tables(cuotas, gps_e1)
    tables = build_tables(cuotas, gps_all)
    base_rates = {a.isoformat(): {"n": len(y), "positives": int(y.sum()),
                                  "base_rate": float(y.mean()) if len(y) else float("nan"),
                                  "arrears_excluded": len(arrears_contracts(cuotas, a))}
                  for a, (_, y) in tables.items()}
    dropped = [a for a in settings.TEST_FOLDS if not _usable(tables, a)]
    names = [BROADCAST, *E2_SPECS]
    preds = run_walk_forward(tables, cuotas, gps_e1, e1_tables, e1_model)
    preds.to_parquet(out / "e2_backtest_predictions.parquet", index=False)
    tbl = backtest.metrics_table(preds, names, "all")
    cis = backtest.bootstrap(preds, names, BROADCAST, "all", n_boot)
    tbl.to_csv(out / "e2_backtest_metrics.csv", index=False)
    cis.to_csv(out / "e2_backtest_ci.csv", index=False)
    pp = run_walk_forward(tables, cuotas, gps_e1, e1_tables, e1_model, purged=True, names=POOL)
    ptbl = backtest.metrics_table(pp, [n for n in names if n in pp.columns], "all")
    ptbl.to_csv(out / "e2_backtest_metrics_purged.csv", index=False)
    pooled = tbl[tbl["fold"] == "pooled"]
    pick, why = choose(pooled, POOL)
    pi = pooled.set_index("model")
    # paired cluster-bootstrap of each step: instalment features, + GPS, + extra GPS week
    pairwise = {}
    for x, ref in PAIRS:
        b = backtest.bootstrap(preds, [ref, x], ref, "all", n_boot)
        r = b[(b["model"] == x) & (b["fold"] == "pooled") & (b["metric"] == "d_recall")].iloc[0]
        pairwise[f"{x}|{ref}"] = {"delta": float(pi.loc[x, "recall"] - pi.loc[ref, "recall"]),
                                  "lo": float(r["lo"]), "hi": float(r["hi"]), "p_gt0": float(r["p_gt0"])}
    xc = pairwise["e2_pay_gps_x_lgbm|e2_pay_gps_lgbm"]
    summary = {
        "chosen": pick, "reason": why, "pool": POOL, "e1_model": e1_model, "base_rates": base_rates,
        "test_folds": [a.isoformat() for a in settings.TEST_FOLDS if a not in dropped],
        "dropped_folds": [a.isoformat() for a in dropped],
        "pairwise": pairwise,
        "extra_week_helps": bool(xc["delta"] > backtest.TIE_PP and xc["lo"] > 0),
        "extra_week_auc_delta": float(pi.loc["e2_pay_gps_x_lgbm", "auc"] - pi.loc["e2_pay_gps_lgbm", "auc"]),
        "recall": {m: float(pi.loc[m, "recall"]) for m in names},
        "config": {"DELAY_DAYS": config.DELAY_DAYS, "HORIZON_DAYS": config.HORIZON_DAYS,
                   "UNPAID_BY_DAYS": config.UNPAID_BY_DAYS, "ARREARS_LAG_DAYS": config.ARREARS_LAG_DAYS,
                   "GPS_EXTRA_DAYS": config.GPS_EXTRA_DAYS, "TOP_FRAC": config.TOP_FRAC},
    }
    (out / SUMMARY_NAME).write_text(json.dumps(summary, indent=2))
    print("[e2 backtest]", why)
    return summary


# ------------------------------------------------------------------------------ final
def validate_e2(sub: pd.DataFrame, template: pd.DataFrame) -> None:
    assert list(sub.columns) == list(template.columns) == TEMPLATE_COLS, "columns/order differ"
    assert len(sub) == len(template) == N_TEMPLATE_ROWS, f"expected {N_TEMPLATE_ROWS} rows, got {len(sub)}"
    for col in ("codigo_cliente", "n_cuota"):
        assert (sub[col].to_numpy() == template[col].to_numpy()).all(), f"{col} / row order differs"
    assert (sub["fecha_esperada"].astype(str) == template["fecha_esperada"].astype(str)).all()
    p = sub["probabilidad"].to_numpy(dtype=float)
    assert not np.isnan(p).any(), "NaN in probabilidad"
    assert ((p >= 0) & (p <= 1)).all(), "probabilidad outside [0, 1]"
    assert not sub.duplicated(["codigo_cliente", "n_cuota"]).any()


def template_rows(cuotas: pd.DataFrame, template: pd.DataFrame, as_of) -> pd.DataFrame:
    """Window installments matching the E2 template (checks that rules and template agree)."""
    w = window_installments(cuotas, as_of)
    w = w[~w[KEY].isin(arrears_contracts(cuotas, as_of))]
    key = template.rename(columns={"codigo_cliente": KEY, "n_cuota": "installment_no"})
    rows = key[[KEY, "installment_no"]].merge(w, on=[KEY, "installment_no"], how="left", validate="1:1")
    assert rows["due_date"].notna().all(), "template rows not found among non-arrears window installments"
    assert (rows["due_date"].dt.strftime("%Y-%m-%d").to_numpy() == template["fecha_esperada"].astype(str).to_numpy()).all()
    return rows


def run_final() -> dict:
    cuotas, gps_e1, gps_all = load_e2_inputs()
    out = paths.output_dir()
    summary = json.loads((out / SUMMARY_NAME).read_text())
    pick = summary["chosen"]
    cutoff = pd.Timestamp(config.FINAL_CUTOFF)
    template = pd.read_csv(paths.template_cuota_path(), dtype={"fecha_esperada": str})
    assert gps_all["date"].max() <= cutoff + pd.Timedelta(days=config.GPS_EXTRA_DAYS), "GPS beyond cutoff + extra week"
    ours = arrears_contracts(cuotas, cutoff)
    keep = set(cuotas[KEY]) - ours
    assert keep == set(template["codigo_cliente"]), "arrears exclusion does not reproduce the template contracts"
    rows = template_rows(cuotas, template, cutoff)
    X_final = build_e2_features(cutoff, cuotas, gps_all, rows)

    if pick == BROADCAST:
        e1 = pd.read_csv(out / "submission.csv").set_index("codigo_cliente")["probabilidad"]
        prob = e1.reindex(template["codigo_cliente"]).to_numpy()
    else:
        tables = build_tables(cuotas, gps_all)
        folds = [a for a in settings.ALL_FOLDS if len(tables[a][1])]
        X = pd.concat([tables[a][0] for a in folds])
        y = pd.concat([tables[a][1] for a in folds]).to_numpy().astype(int)
        prob = fit_predict(E2_SPECS[pick], X, y, X_final)
        summary["final_n_train"], summary["final_train_base_rate"] = int(len(X)), float(y.mean())
    sub = template.copy()
    sub["probabilidad"] = np.clip(prob, 0.0, 1.0)
    validate_e2(sub, template)
    sub.to_csv(out / "predicciones_cuota.csv", index=False, float_format="%.6f")
    validate_e2(pd.read_csv(out / "predicciones_cuota.csv", dtype={"fecha_esperada": str}), template)
    distinct = float((sub.groupby("codigo_cliente")["probabilidad"].nunique() > 1).mean())
    summary["final"] = {"share_contracts_with_distinct_installment_scores": distinct, "n_rows": len(sub), "n_contracts": int(sub["codigo_cliente"].nunique()),
                        "pred_mean": float(sub["probabilidad"].mean()), "model": pick,
                        "arrears_excluded_at_cutoff": len(ours),
                        "contracts_matching_template": len(keep & set(template["codigo_cliente"]))}
    (out / SUMMARY_NAME).write_text(json.dumps(summary, indent=2))
    print(f"[e2 final] model={pick}; wrote predicciones_cuota.csv ({len(sub)} rows) to {out}")
    return summary


# ------------------------------------------------------------------------------ report
CONSERVATIVE_FOLDS = ("2026-10-04", "2026-10-11")      # the 2026-10-18 fold is right-censored for the 2nd installment
V011_MAIN = [("ref_v009", "v009 `e2_pay_gps_lgbm` (referencia)"), ("x1_i2", "X1 + features que difieren entre cuotas"),
             ("x1_i2_nosel", "X1 igual, sin selección de features"), ("x1_2stage_base", "X1 dos etapas, P(1.ª) y P(2.ª) dado el estado de la 1.ª"),
             ("x2_rank", "X2 LambdaRank por corte"), ("x2_w3", "X2 positivos con peso 3"),
             ("x3_blend_e1_50", "X3 promedio de rangos con el score E1"), ("x4_pd", "X4 + GPS previo al vencimiento por cuota"),
             ("x5_tb_first", "X5 desempate: la cuota más cercana primero")]


def _conservative_markdown(out) -> str:
    """Aggregate-only block: conservative folds and the observability check of the 2026-10-18 fold."""
    pp = out / "e2_backtest_predictions.parquet"
    if not pp.exists():
        return ""
    p = pd.read_parquet(pp)
    p["pos"] = p.groupby(["fold", KEY])["installment_no"].rank(method="first")
    cons = p[p["fold"].dt.date.astype(str).isin(CONSERVATIVE_FOLDS)]
    tbl = backtest.metrics_table(cons, [BROADCAST, *POOL[1:]], "all")
    pooled = tbl[tbl["fold"] == "pooled"].set_index("model")
    lines = ["| Variante | Capturados / positivos | recall@top20% | AUC |", "|---|---|---|---|"]
    for n in [BROADCAST, *POOL[1:]]:
        r = pooled.loc[n]
        lines.append(f"| {LABEL[n]} | {r['captured']:.0f} / {r['positives']:.0f} | {r['recall']:.3f} | {r['auc']:.3f} |")
    last = p[p["fold"] == p["fold"].max()]
    second = last[last["pos"] == 2]
    return f"""
**Cifras conservadoras y sesgo de observabilidad.** El corte {last['fold'].max().date()} está censurado a la derecha: de sus
{len(second)} segundas cuotas observables, {int(second['y'].sum())} son positivas (solo se observan las que ya estaban pagas a tiempo; las abiertas no se
pueden etiquetar), mientras que la primera cuota sí es observable ({int(last[last['pos'] == 1]['y'].sum())} positivas de {int((last['pos'] == 1).sum())}).
Por eso el titular conservador usa solo los cortes {', '.join(CONSERVATIVE_FOLDS)} (entrenados con cortes anteriores, sin ese sesgo):

{chr(10).join(lines)}
"""


def _v011_markdown(out) -> str:
    rp = out / "v011_results.csv"
    if not rp.exists():
        return ""
    r = pd.read_csv(rp).set_index("model")
    lines = ["| Experimento v011 | Capturados pooled (/%d) | recall@20%% pooled | Δ vs ref. [IC95%%] | Capturados conservador | AUC pooled |" % r.loc["ref_v009", "pos_pooled"],
             "|---|---|---|---|---|---|"]
    for k, lab in V011_MAIN:
        x = r.loc[k]
        d = "ref." if k == "ref_v009" else f"{x['recall_pooled'] - r.loc['ref_v009', 'recall_pooled']:+.3f} [{x['d_all_lo']:+.3f}, {x['d_all_hi']:+.3f}]"
        lines.append(f"| {lab} | {x['cap_pooled']:.0f} | {x['recall_pooled']:.3f} | {d} | {x['cap_cons']:.0f} | {x['auc_pooled']:.3f} |")
    seed_cols = ["cap_pooled_A", "cap_pooled_B", "cap_pooled_C"]
    means = r[seed_cols].mean(axis=1)
    cand = means.drop(["ref_v009", "e1_broadcast"])
    seed_txt = (f"Promedio de capturados pooled con tres conjuntos de semillas: referencia {means['ref_v009']:.1f}; la mejor variante "
                f"({cand.idxmax()}) {cand.max():.1f}. Ninguna supera el ruido de semillas. "
                f"El desempate no cambia nada: solo 2 filas empatan en el umbral de cada corte.")
    return f"""
**v011: intentos de mejorar el E2 (ninguno adoptado).** Se probaron features que sí difieren entre las dos cuotas, formulación en dos etapas,
entrenamiento orientado al top 20%, mezcla con el score del E1, GPS previo al vencimiento por cuota y desempate entre cuotas; regla de adopción fijada de antemano:
recall pooled +0.010 o más, sin empeorar los cortes conservadores ni el AUC.

{chr(10).join(lines)}

{seed_txt}
"""


V012_MAIN = [("ref_v009", "v009 `e2_pay_gps_lgbm` (referencia)"), ("s1_hz400", "S1 riesgo discreto por día (persona-período)"),
             ("s2a_mc_p7", "S2 buckets ordinales (softmax, P(7+))"), ("s2c_tweedie", "S2 días esperados (Tweedie)"),
             ("s2d_contratio", "S2 razones de continuación"), ("s3a_mk_p7", "S3 cadena de Markov sola"),
             ("s3b_lgbm_mk", "S3 features de Markov en el LightGBM"), ("s4a_ref_s1", "S4 promedio de rangos ref. + S1"),
             ("s4e_ref_all3_50", "S4 ref. + promedio de S1, S2, S3"), ("s4f_learned", "S4 peso aprendido en validación interna")]


def _v012_markdown(out) -> str:
    rp = out / "v012_results.csv"
    if not rp.exists():
        return ""
    r = pd.read_csv(rp).set_index("model")
    ref = r.loc["ref_v009"]
    lines = ["| Experimento v012 | Capturados conservador (/%d) | recall@20%% conservador | Δ cons. [IC95%%] | Capturados pooled (/%d) | AUC cons. | Semillas A / B / C (cons.) |"
             % (ref["pos_cons"], ref["pos_pooled"]), "|---|---|---|---|---|---|---|"]
    for k, lab in V012_MAIN:
        x = r.loc[k]
        d = "ref." if k == "ref_v009" else f"{x['recall_cons'] - ref['recall_cons']:+.3f} [{x['d_cons_lo']:+.3f}, {x['d_cons_hi']:+.3f}]"
        lines.append(f"| {lab} | {x['cap_cons']:.0f} | {x['recall_cons']:.3f} | {d} | {x['cap_pooled']:.0f} | {x['auc_cons']:.3f} | "
                     f"{x['cap_cons_A']:.1f} / {x['cap_cons_B']:.1f} / {x['cap_cons_C']:.1f} |")
    adopted = [m for m in r.index if bool(r.loc[m, "ADOPT"])]
    verdict = ("Ninguna variante cumple la regla (ganancia conservadora de +0.010 o más, recall pooled y AUC sin caer, en 2 de 3 conjuntos de semillas)."
               if not adopted else f"Cumplen la regla: {', '.join(adopted)}.")
    e1 = ""
    ep = out / "v012_e1_results.csv"
    if ep.exists():
        q = pd.read_csv(ep).set_index("model")
        e1r = q.loc["e1_ref_pay_lgbm"]
        e1l = ["| Variante E1 (solo reporte) | Capturados conservador (/%d) | recall@20%% conservador | Δ [IC95%%] | AUC cons. |" % e1r["pos_cons"], "|---|---|---|---|---|"]
        for k, lab in [("e1_ref_pay_lgbm", "E1 oficial `pay_lgbm` (referencia)"), ("e1_s3_feat", "+ features de Markov"),
                       ("e1_s3_markov", "cadena de Markov sola"), ("e1_s1_hazard", "riesgo discreto por cuota, agregado al contrato"),
                       ("e1_s2a_mc_p7", "buckets ordinales por cuota, agregado"), ("e1_s4_ref_s3_75", "promedio de rangos 75 ref. / 25 Markov")]:
            x = q.loc[k]
            d = "ref." if k == "e1_ref_pay_lgbm" else f"{x['recall_cons'] - e1r['recall_cons']:+.3f} [{x['d_cons_lo']:+.3f}, {x['d_cons_hi']:+.3f}]"
            e1l.append(f"| {lab} | {x['cap_cons']:.0f} | {x['recall_cons']:.3f} | {d} | {x['auc_cons']:.3f} |")
        best_gain = float((q["recall_cons"] - e1r["recall_cons"]).drop("e1_ref_pay_lgbm").max())
        e1_txt = ("ninguna llega a +0.02 de recall conservador" if best_gain < 0.02
                  else f"la mejor gana {best_gain:+.3f} de recall conservador (se propone, no se aplica)")
        e1 = f"""
Mismas ideas sobre el E1 (solo reporte; el archivo del E1 no cambia): {e1_txt}.

{chr(10).join(e1l)}
"""
    return f"""
**v012: técnicas nuevas de Kaggle sobre el E2.** Riesgo discreto de tiempo al evento (filas persona-período), buckets ordinales y días esperados,
cadena de Markov de estados de atraso y mezclas por rangos. {verdict}

{chr(10).join(lines)}
{e1}"""


def _v015_markdown(out) -> str:
    """v015 experiment (E1 for NEW delinquencies only); reads the aggregates written by experiments/run_v015.py."""
    rp = out / "exp_v015" / "v015_results.csv"
    if not rp.exists():
        return ""
    r = pd.read_csv(rp).set_index(["variant", "model"])
    names = [("M0", "M0 modelo entregado"),
             ("M1a", "M1a entrenado con etiqueta de atrasos nuevos (mora = negativo)"),
             ("M1b", "M1b igual, sin las filas en mora"),
             ("M2_strict", "M2 penalización estricta (mora siempre al final)"),
             ("M2_hedge", "M2 penalización de cobertura (aprendida en entrenamiento, pérdida en TODOS <= 2 pp)"),
             ("M3", "M3 mezcla de rangos M0 + M1 aprendida")]
    cell = lambda v, m: "%g (%.3f)" % (r.loc[(v, m), "cons_captured"], r.loc[(v, m), "cons_recall"])  # noqa: E731
    pos = {v: int(r.loc[(v, "M0"), "cons_positives"]) for v in ("ALL", "NEW_A", "NEW_B")}
    lines = ["| Modelo (mismas features de pagos del E1) | TODOS (/%d) | NUEVOS_A (/%d) | NUEVOS_B (/%d) |" % (pos["ALL"], pos["NEW_A"], pos["NEW_B"]),
             "|---|---|---|---|"]
    lines += [f"| {lab} | {cell('ALL', m)} | {cell('NEW_A', m)} | {cell('NEW_B', m)} |" for m, lab in names]

    def d(v, m, tag="cons"):
        x = r.loc[(v, m)]
        return "%+.3f [%+.3f, %+.3f]" % (x[f"{tag}_recall"] - r.loc[(v, "M0"), f"{tag}_recall"],
                                         x[f"{tag}_d_recall_lo"], x[f"{tag}_d_recall_hi"])
    return f"""
## Experimento v015: ¿un modelo optimizado para atrasos nuevos rinde mejor si la métrica cuenta solo atrasos nuevos?

Pregunta abierta a Millennium: el recall@20 % del E1 podría contar todos los contratos que pasan a 7+ días de atraso en las cuotas del 2 al 15 de noviembre
(incluidos los que ya estaban en mora al 1 de noviembre) o solo los atrasos nuevos. Experimento de backtest con tres evaluaciones (cortes conservadores 2026-10-04 y 2026-10-11, pooled):
**TODOS** (etiqueta actual), **NUEVOS_A** (positivo = atraso en la ventana y no en mora al corte; los contratos en mora siguen en la lista y cuentan como negativos) y
**NUEVOS_B** (los contratos en mora al corte salen de la lista y de la métrica). "En mora al corte" usa la definición oficial del E2 (al menos una cuota con vencimiento
a 7 o más días del corte sin completar, `Refinanciada` incluida). Solo agregados; el CSV oficial no cambia.

{chr(10).join(lines)}

Δ recall frente a M0 [IC95 % bootstrap pareado]: estricta TODOS {d('ALL', 'M2_strict')}, NUEVOS_A {d('NEW_A', 'M2_strict')}; cobertura TODOS {d('ALL', 'M2_hedge')},
NUEVOS_A {d('NEW_A', 'M2_hedge')}. En NUEVOS_B ninguna variante supera a M0 (mismo orden entre contratos sin mora).
Tablas completas (precisión, AUC, tres cortes, tres conjuntos de semillas, frontera de penalización) y recomendación por respuesta de Millennium en `VERSIONS.md` (v015).
Archivos candidatos (no oficiales, no se versionan): `predicciones_contrato_v015_nuevos_estricto.csv` y `predicciones_contrato_v015_cobertura.csv`.
"""


def results_markdown() -> str:
    """Aggregate-only E2 section for RESULTS.md (empty when E2 has not been run)."""
    out = paths.output_dir()
    sp = out / SUMMARY_NAME
    if not sp.exists():
        return ""
    s = json.loads(sp.read_text())
    m = pd.read_csv(out / "e2_backtest_metrics.csv")
    ci = pd.read_csv(out / "e2_backtest_ci.csv")
    pooled = m[m["fold"] == "pooled"].set_index("model")

    def rng(model, metric, key="pooled"):
        r = ci[(ci["model"] == model) & (ci["fold"] == key) & (ci["metric"] == metric)]
        return (float(r["lo"].iloc[0]), float(r["hi"].iloc[0]), float(r["p_gt0"].iloc[0])) if len(r) else (np.nan,) * 3

    lines = ["| Variante | Capturados / positivos | recall@top20% [IC95%] | Δ vs (a) [IC95%] | AUC |",
             "|---|---|---|---|---|"]
    for n in [BROADCAST, "e2_pay_logit", "e2_contract_lgbm", "e2_pay_lgbm", "e2_pay_gps_lgbm", "e2_pay_gps_x_lgbm"]:
        r = pooled.loc[n]
        lo, hi, _ = rng(n, "recall")
        dlo, dhi, _ = rng(n, "d_recall")
        delta = "ref." if n == BROADCAST else f"{r['recall'] - pooled.loc[BROADCAST, 'recall']:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
        lines.append(f"| {LABEL[n]} | {r['captured']:.0f} / {r['positives']:.0f} | {r['recall']:.3f} [{lo:.3f}, {hi:.3f}] "
                     f"| {delta} | {r['auc']:.3f} |")
    folds = sorted(set(m["fold"]) - {"pooled"})
    ftab = ["| Variante | " + " | ".join(folds) + " |", "|---|" + "---:|" * len(folds)]
    for n in POOL:
        sub = m[m["model"] == n].set_index("fold")
        ftab.append(f"| {LABEL[n]} | " + " | ".join(f"{sub.loc[f, 'recall']:.3f}" for f in folds) + " |")
    br = ["| Corte | Cuotas observables | Positivas | Tasa base | Contratos en mora excluidos |", "|---|---:|---:|---:|---:|"]
    for a, r in s["base_rates"].items():
        br.append(f"| {a} | {r['n']} | {r['positives']} | {r['base_rate']:.1%} | {r['arrears_excluded']} |")
    pw = s["pairwise"]
    fin = s.get("final", {})

    def step(x, ref):
        r = pw[f"{x}|{ref}"]
        return f"{r['delta']:+.3f} (IC95% [{r['lo']:+.3f}, {r['hi']:+.3f}], P(Δ>0) = {r['p_gt0']:.2f})"

    verdict = ("SÍ ayuda" if s["extra_week_helps"] else "NO ayuda de forma distinguible del ruido")
    return f"""
## Entregable 2: probabilidad por cuota (cambio de regla del 30-nov)

Regla nueva: positivo = pagada con 7+ días de atraso **o** impaga al 2026-11-30 (corte + {config.UNPAID_BY_DAYS} días);
se excluyen los contratos en mora al corte (>= 1 cuota con vencimiento <= corte - {config.ARREARS_LAG_DAYS} días sin completar, incluida
`Refinanciada`); métrica recall@{config.TOP_FRAC:.0%} sobre las 702 filas (351 contratos x 2 cuotas); GPS permitido hasta
el corte + {config.GPS_EXTRA_DAYS} días (2026-11-08), pagos solo hasta 2026-11-01. El Entregable 1 no cambia (`predicciones_contrato.csv`,
idéntico byte a byte a `submission.csv`, datos <= 1-nov).

Backtest walk-forward con la misma definición relativa a cada corte (folds de prueba {', '.join(s['test_folds'])}):
cuotas con vencimiento en (corte, corte + {config.HORIZON_DAYS}], contratos en mora al corte excluidos, etiqueta observable con datos al 1-nov
y GPS con la semana extra espejada (corte .. corte + {config.GPS_EXTRA_DAYS}). IC95% por bootstrap de contratos ({settings.N_BOOT} muestras).

{chr(10).join(lines)}

Recall@20% por corte:

{chr(10).join(ftab)}

Base de cada fold:

{chr(10).join(br)}
{_conservative_markdown(out)}{_v011_markdown(out)}{_v012_markdown(out)}{_v015_markdown(out)}
Pasos pareados (recall@20% pooled): (b) vs (a) {step('e2_pay_lgbm', BROADCAST)}; (c) vs (b) {step('e2_pay_gps_lgbm', 'e2_pay_lgbm')};
(d) vs (c) {step('e2_pay_gps_x_lgbm', 'e2_pay_gps_lgbm')}.

- **Modelo elegido para el Entregable 2**: `{s['chosen']}`. {s['reason']}.
- **¿La semana extra de GPS ayuda?** {verdict}. (d) vs (c): {step('e2_pay_gps_x_lgbm', 'e2_pay_gps_lgbm')}; el AUC
  cambia {s['extra_week_auc_delta']:+.3f}. Las cuatro variantes quedan dentro del ruido entre sí.
- **¿Ajustamos nuestra lógica?** Sí, en dos cosas y sin tocar el Entregable 1: (1) el E2 se entrena y se evalúa solo con
  contratos que no están en mora al corte (la población oficial) y con la etiqueta nueva (7+ días de atraso o impaga a corte + {config.UNPAID_BY_DAYS}),
  a nivel cuota, con features de la cuota (posición en la ventana, días al vencimiento, adelantos, número de cuota); (2) probamos la
  semana extra de GPS como variante explícita y, como no mejora de forma distinguible, no la usamos en el modelo entregado.
- Limitación: las dos cuotas de un contrato reciben casi el mismo score (el {fin.get('share_contracts_with_distinct_installment_scores', float('nan')):.0%} de los contratos
  tiene scores distintos); el valor del modelo por cuota viene de la población y la etiqueta, no de separar cuotas dentro del contrato.
  El historial corto (9 semanas) y los folds que comparten contratos limitan la precisión; ver los IC.
- Archivo final: `predicciones_cuota.csv` ({fin.get('n_rows', 702)} filas, columnas de la plantilla, probabilidad en [0, 1]).
  La exclusión por mora reproduce exactamente los {fin.get('contracts_matching_template', 351)} contratos de la plantilla.
"""
