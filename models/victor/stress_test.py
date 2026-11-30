"""Robustness harness: rerun the walk-forward backtest under changed business rules.

Millennium announced that "a rule about the dynamics" will change during the event. This script
answers, on the real data, "does the pipeline still work if it changes?": for each scenario it
patches ``eval.config`` (and the fold dates derived from it) in memory, rebuilds labels, features
and folds, refits the model zoo and compares the delivered payment-only LightGBM against the
deterministic payment-only rule and against the payments + GPS variant.

Nothing is written inside the repo and the official ``backtest_*``/``submission.csv`` files are
never touched: results go to ``$OUTPUT_DIR/stress/`` (aggregates only, no client codes).

Usage (from the repo root)::

    uv run python -m models.victor.stress_test --list
    uv run python -m models.victor.stress_test                       # all built-in scenarios
    uv run python -m models.victor.stress_test --scenarios delay_10,top_0.30
    uv run python -m models.victor.stress_test --set "mine:DELAY_DAYS=10,HORIZON_DAYS=21"
    uv run python -m models.victor.stress_test --scenarios-file my_scenarios.json

A scenario is ``{"group", "desc", "overrides": {KEY: value}}``. Allowed keys: the business rules in
``eval/config.py`` (``DELAY_DAYS``, ``HORIZON_DAYS``, ``TOP_FRAC``, ``REFINANCED_AS_UNPAID``,
``PARTIAL_AS_LATE``, ``MIN_HISTORY_INSTALLMENTS``) plus the pseudo key ``CUTOFF_SHIFT_DAYS``
(moves every backtest cutoff by that many days, e.g. -7 = one week earlier). Unknown keys are
rejected, and the config is always restored, even when a scenario crashes.

Folds adapt automatically: the fold dates come from ``settings.rebuild_folds()``; a test fold whose
labels are not observable under the new rule (fewer than ``--min-pos`` positives or negatives, e.g.
the last fold when the threshold exceeds what the data snapshot can show) is dropped and reported.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
import warnings
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from eval import config

warnings.filterwarnings("ignore")

REF, PAY, GPS_VARIANT = "rule_baseline", "pay_lgbm", "pay_gps_lgbm"
MODELS = [REF, "pay_logit", PAY, "pay_gpschg_lgbm", GPS_VARIANT]
CONFIG_KEYS = ("DELAY_DAYS", "HORIZON_DAYS", "TOP_FRAC", "REFINANCED_AS_UNPAID", "PARTIAL_AS_LATE",
               "MIN_HISTORY_INSTALLMENTS")
SHIFT_KEY = "CUTOFF_SHIFT_DAYS"
MIN_POS_DEFAULT = 20


def _s(name: str, group: str, desc: str, **overrides) -> tuple[str, dict]:
    return name, {"group": group, "desc": desc, "overrides": overrides}


SCENARIOS: dict[str, dict] = dict([
    _s("ref", "referencia", "reglas actuales (7 dias, 14 dias, top 20%)"),
    _s("delay_5", "DELAY_DAYS", "umbral de atraso 5 dias", DELAY_DAYS=5),
    _s("delay_10", "DELAY_DAYS", "umbral de atraso 10 dias", DELAY_DAYS=10),
    _s("delay_14", "DELAY_DAYS", "umbral de atraso 14 dias", DELAY_DAYS=14),
    _s("horizon_7", "HORIZON_DAYS", "horizonte 7 dias", HORIZON_DAYS=7),
    _s("horizon_21", "HORIZON_DAYS", "horizonte 21 dias", HORIZON_DAYS=21),
    _s("top_0.10", "TOP_FRAC", "se gestiona el 10% de contratos", TOP_FRAC=0.10),
    _s("top_0.15", "TOP_FRAC", "se gestiona el 15% de contratos", TOP_FRAC=0.15),
    _s("top_0.25", "TOP_FRAC", "se gestiona el 25% de contratos", TOP_FRAC=0.25),
    _s("top_0.30", "TOP_FRAC", "se gestiona el 30% de contratos", TOP_FRAC=0.30),
    _s("combo_5d_14d", "combinado", "umbral 5 dias y horizonte 14 dias", DELAY_DAYS=5, HORIZON_DAYS=14),
    _s("combo_7d_21d", "combinado", "umbral 7 dias y horizonte 21 dias", DELAY_DAYS=7, HORIZON_DAYS=21),
    _s("refinanced_unpaid", "dinamica de datos", "Refinanciada cuenta como impaga",
       REFINANCED_AS_UNPAID=True),
    _s("partial_late", "dinamica de datos", "pago parcial (fraccionada en curso) cuenta como atraso",
       PARTIAL_AS_LATE=True),
    _s("min_hist_4", "dinamica de datos", "se excluyen contratos con menos de 4 cuotas de historial",
       MIN_HISTORY_INSTALLMENTS=4),
    _s("cutoff_minus_7d", "dinamica de datos", "todos los cortes una semana antes", **{SHIFT_KEY: -7}),
])

# What the harness needed beyond editing ``eval/config.py`` (documented per scenario in the CSV).
CODE_CHANGE = {
    "dinamica de datos": "una sola vez (v003 expone el interruptor en eval/config.py); luego solo config",
}


# ------------------------------------------------------------------------------ patching
@contextmanager
def patched_rules(overrides: dict):
    """Apply ``overrides`` to ``eval.config`` (and the derived fold dates); always restore."""
    from . import settings
    unknown = set(overrides) - set(CONFIG_KEYS) - {SHIFT_KEY}
    if unknown:
        raise KeyError(f"unknown rule key(s) {sorted(unknown)}; allowed: {[*CONFIG_KEYS, SHIFT_KEY]}")
    saved = {k: getattr(config, k) for k in (*CONFIG_KEYS, "BACKTEST_CUTOFF", "EXTRA_BACKTEST_CUTOFFS")}
    try:
        for k in CONFIG_KEYS:
            if k in overrides:
                setattr(config, k, overrides[k])
        shift = timedelta(days=int(overrides.get(SHIFT_KEY, 0)))
        if shift:
            config.BACKTEST_CUTOFF = saved["BACKTEST_CUTOFF"] + shift
            config.EXTRA_BACKTEST_CUTOFFS = tuple(d + shift for d in saved["EXTRA_BACKTEST_CUTOFFS"])
        settings.rebuild_folds()
        yield
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
        settings.rebuild_folds()


# ------------------------------------------------------------------------------ one scenario
def _fold_tables(cuotas, gps):
    """Like ``backtest.build_fold_tables`` but tolerant of folds with no labelled contract."""
    from . import labels, settings
    from .features import build_features
    tables, diag, template = {}, [], None
    for as_of in settings.ALL_FOLDS:
        y = labels.contract_labels(cuotas, as_of)
        inst = labels.installment_labels(cuotas, as_of)
        diag.append({
            "fold": as_of.isoformat(), "role": "test" if as_of in settings.TEST_FOLDS else "train",
            "window_installments": len(inst),
            "unknown_installment_share": float(inst["label"].isna().mean()) if len(inst) else np.nan,
            "n": len(y), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
            "base_rate": float(y.mean()) if len(y) else np.nan,
        })
        if len(y):
            X = build_features(as_of, cuotas, gps, clients=list(y.index)).loc[y.index]
            template = template if template is not None else X.iloc[0:0]
            tables[as_of] = (X, y)
    for as_of in settings.ALL_FOLDS:
        if as_of not in tables:
            tables[as_of] = (template.copy(), pd.Series(dtype="float64"))
    return tables, pd.DataFrame(diag)


def _metric_rows(preds, variant, scenario):
    from . import backtest
    tbl = backtest.metrics_table(preds, MODELS, variant)
    tbl.insert(0, "scenario", scenario)
    return tbl


def run_scenario(name: str, spec: dict, cuotas, gps, n_boot: int, min_pos: int) -> dict:
    """Run one scenario. Never raises: failures come back as ``status == 'BROKE'``."""
    from . import backtest, settings
    t0 = time.time()
    out = {"scenario": name, "group": spec["group"], "desc": spec["desc"],
           "overrides": json.dumps(spec["overrides"], sort_keys=True), "status": "OK", "flags": []}
    try:
        with patched_rules(spec["overrides"]):
            out.update(delay=config.DELAY_DAYS, horizon=config.HORIZON_DAYS, top_frac=config.TOP_FRAC)
            tables, diag = _fold_tables(cuotas, gps)
            diag.insert(0, "scenario", name)
            usable = [a for a in settings.TEST_FOLDS
                      if int(tables[a][1].sum()) >= min_pos and int((tables[a][1] == 0).sum()) >= min_pos]
            dropped = [a for a in settings.TEST_FOLDS if a not in usable]
            out["test_folds_used"] = ";".join(a.isoformat() for a in usable)
            out["test_folds_dropped"] = ";".join(a.isoformat() for a in dropped)
            out["train_folds"] = ";".join(a.isoformat() for a in settings.ALL_FOLDS if a not in settings.TEST_FOLDS)
            if dropped:
                out["flags"].append("FOLDS_UNOBSERVABLE:" + ",".join(a.isoformat() for a in dropped))
            if not usable:
                raise RuntimeError("no observable test fold under this rule")
            n_train_pos = sum(int(tables[a][1].sum()) for a in settings.ALL_FOLDS if a < usable[0])
            if n_train_pos < 2 * min_pos:
                raise RuntimeError(f"too few training positives before the first test fold ({n_train_pos})")
            saved_folds = settings.TEST_FOLDS
            settings.TEST_FOLDS = tuple(usable)          # restricted for the walk-forward only
            try:
                preds = backtest.run_walk_forward(tables, MODELS, verbose=False)
                purged = backtest.run_walk_forward(tables, [REF, PAY, GPS_VARIANT], purged=True, verbose=False)
            finally:
                settings.TEST_FOLDS = saved_folds
            frames = [_metric_rows(preds, v, name).assign(variant=v) for v in ("all", "new")]
            folds = pd.concat(frames, ignore_index=True)
            cis = {}
            for v in ("all", "new"):
                ci = backtest.bootstrap(preds, [REF, PAY, GPS_VARIANT], REF, v, n_boot)
                cg = backtest.bootstrap(preds, [PAY, GPS_VARIANT], PAY, v, n_boot)
                cis[v] = (ci, cg)
            out["folds"], out["diag"] = folds, diag
            pool = folds[(folds["variant"] == "all") & (folds["fold"] == "pooled")]
            pick, _ = backtest.choose_model(pool, [n for n in backtest.FINAL_POOL if n in MODELS])
            out["chosen_model"] = pick
            if pick != PAY:
                out["flags"].append(f"MODEL_SWITCH:{pick}")
            out.update(_purged_summary(purged))
            out.update(_summarise(folds, cis, out))
    except Exception as exc:  # noqa: BLE001 - the harness must report, not die
        out["status"] = "BROKE"
        out["flags"].append(f"BROKE:{type(exc).__name__}:{str(exc)[:120]}")
        out["trace"] = traceback.format_exc(limit=3)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _purged_summary(purged: pd.DataFrame) -> dict:
    """Sensitivity: train only on folds whose labels were fully known at each test as-of."""
    from . import backtest
    empty = {"purged_folds": "", "purged_positives": 0}
    if purged.empty:
        return empty
    t = backtest.metrics_table(purged, [REF, PAY, GPS_VARIANT], "all")
    pooled = t[t["fold"] == "pooled"].set_index("model")
    if pooled.empty:
        return empty
    return {"purged_folds": ";".join(sorted(purged["fold"].dt.date.astype(str).unique())),
            "purged_positives": int(pooled.loc[PAY, "positives"]),
            "purged_captured_pay": float(pooled.loc[PAY, "captured"]),
            "purged_recall_pay": float(pooled.loc[PAY, "recall"]),
            "purged_recall_base": float(pooled.loc[REF, "recall"]),
            "purged_recall_gps": float(pooled.loc[GPS_VARIANT, "recall"]),
            "purged_d_recall_pay_vs_base": float(pooled.loc[PAY, "recall"] - pooled.loc[REF, "recall"])}


def _pooled(folds, variant, model):
    r = folds[(folds["variant"] == variant) & (folds["model"] == model) & (folds["fold"] == "pooled")]
    return r.iloc[0] if len(r) else None


def _ci(df, model, metric, key="pooled"):
    r = df[(df["model"] == model) & (df["fold"] == key) & (df["metric"] == metric)]
    return (float(r["lo"].iloc[0]), float(r["hi"].iloc[0]), float(r["p_gt0"].iloc[0])) if len(r) else (np.nan,) * 3


def _summarise(folds, cis, out) -> dict:
    s: dict = {}
    for v in ("all", "new"):
        b, m, g = (_pooled(folds, v, x) for x in (REF, PAY, GPS_VARIANT))
        ci, cg = cis[v]
        lo, hi, p = _ci(ci, PAY, "d_recall")
        glo, ghi, gp = _ci(cg, GPS_VARIANT, "d_recall")
        alo, ahi, _ = _ci(ci, PAY, "d_auc")
        tag = "" if v == "all" else "new_"
        if v == "all":
            s.update(n=int(m["n"]), positives=int(m["positives"]), base_rate=m["base_rate"], k=int(m["k"]),
                     ceiling_captured=int(round(m["max_recall"] * m["positives"])), ceiling=m["max_recall"])
        else:
            s.update(new_n=int(m["n"]), new_positives=int(m["positives"]))
        s.update({
            f"{tag}captured_base": float(b["captured"]), f"{tag}recall_base": b["recall"],
            f"{tag}captured_pay": float(m["captured"]), f"{tag}recall_pay": m["recall"],
            f"{tag}precision_pay": m["precision"], f"{tag}lift_pay": m["lift"],
            f"{tag}captured_gps": float(g["captured"]), f"{tag}recall_gps": g["recall"],
            f"{tag}auc_base": b["auc"], f"{tag}auc_pay": m["auc"], f"{tag}auc_gps": g["auc"],
            f"{tag}d_recall_pay_vs_base": m["recall"] - b["recall"], f"{tag}d_recall_pay_ci_lo": lo,
            f"{tag}d_recall_pay_ci_hi": hi, f"{tag}p_pay_beats_base": p,
            f"{tag}lift_vs_base": m["recall"] / b["recall"] if b["recall"] else np.nan,
            f"{tag}d_auc_pay_vs_base": m["auc"] - b["auc"], f"{tag}d_auc_ci_lo": alo, f"{tag}d_auc_ci_hi": ahi,
            f"{tag}d_recall_gps_vs_pay": g["recall"] - m["recall"],
            f"{tag}d_recall_gps_ci_lo": glo, f"{tag}d_recall_gps_ci_hi": ghi, f"{tag}p_gps_beats_pay": gp,
        })
    flags = out["flags"]
    for v, tag in (("all", ""), ("new", "new_")):
        d, lo, hi = s[f"{tag}d_recall_pay_vs_base"], s[f"{tag}d_recall_pay_ci_lo"], s[f"{tag}d_recall_pay_ci_hi"]
        suffix = "" if v == "all" else "_new"
        if d <= 0:
            flags.append(f"LOSES_TO_BASELINE{suffix}")
        elif lo <= 0:
            flags.append(f"NOT_SIGNIFICANT_VS_BASELINE{suffix}")
    if s["d_recall_gps_ci_lo"] > 0:
        flags.append("GPS_VARIANT_BETTER")
    if s["positives"] < 100:
        flags.append("FEW_POSITIVES")
    if any(f.startswith("LOSES") for f in flags):
        s["status"] = "LOSES"
    return s


# ------------------------------------------------------------------------------ reporting
def _fmt_rec(cap, pos, rec):
    return f"{rec:.3f} ({cap:.0f}/{pos})"


def results_frame(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        row = {k: v for k, v in r.items() if k not in ("folds", "diag", "trace", "flags")}
        row["flags"] = "; ".join(r["flags"])
        row["code_change_needed"] = CODE_CHANGE.get(r["group"], "no (solo config)")
        row["edit_plus_rerun_s"] = row.get("seconds")
        rows.append(row)
    return pd.DataFrame(rows)


def write_summary_md(results: list[dict], path: Path, ref_check: str, n_boot: int, min_pos: int) -> None:
    ok = [r for r in results if "folds" in r]
    L = ["# Robustez ante cambios de regla (stress test)", "",
         "Resumen generado por `models/victor/stress_test.py` sobre los datos reales (solo agregados; sin codigos de",
         "cliente ni filas). Cada escenario reconstruye etiquetas, features y folds con la regla cambiada y vuelve a",
         "entrenar con el backtest walk-forward (entrena solo con cortes anteriores). Modelo entregado = pagos LightGBM;",
         "baseline = regla determinista de pagos; variante GPS = pagos + GPS LightGBM.", "",
         f"- Reproduccion de la referencia: {ref_check}",
         f"- Bootstrap: {n_boot} remuestreos por contrato. Un fold de prueba se descarta si tiene menos de {min_pos} "
         "positivos o negativos observables.",
         "- `recall@top-k`: capturados/positivos; `techo` = max recall posible con ese k (min(k, positivos)/positivos).",
         "- `Δ vs base` = recall del modelo menos recall de la regla; entre corchetes IC95% pareado.", ""]
    L += ["## Tabla de escenarios (pooled, todos los atrasos)", "",
          "| Escenario | Folds usados | Positivos | k | Techo | Modelo pagos recall@k | Baseline | Δ vs base [IC95%] | Lift vs base | Variante GPS | Δ GPS-pagos [IC95%] | AUC modelo / base | Estado | s |",
          "|---|---|---:|---:|---:|---|---|---|---:|---|---|---|---|---:|"]
    for r in results:
        if "folds" not in r:
            L.append(f"| {r['scenario']} | n/d | | | | | | | | | | | **ROTO**: {'; '.join(r['flags'])} | {r['seconds']} |")
            continue
        folds = r["test_folds_used"].replace("2026-", "").replace(";", ", ")
        st = r["status"] if r["status"] != "OK" else ("ok" if not r["flags"] else "ok*")
        L.append(
            f"| {r['scenario']} | {folds} | {r['positives']} | {r['k']} | {r['ceiling']:.3f} | "
            f"{_fmt_rec(r['captured_pay'], r['positives'], r['recall_pay'])} | "
            f"{_fmt_rec(r['captured_base'], r['positives'], r['recall_base'])} | "
            f"{r['d_recall_pay_vs_base']:+.3f} [{r['d_recall_pay_ci_lo']:+.3f}, {r['d_recall_pay_ci_hi']:+.3f}] | "
            f"{r['lift_vs_base']:.2f}x | "
            f"{_fmt_rec(r['captured_gps'], r['positives'], r['recall_gps'])} | "
            f"{r['d_recall_gps_vs_pay']:+.3f} [{r['d_recall_gps_ci_lo']:+.3f}, {r['d_recall_gps_ci_hi']:+.3f}] | "
            f"{r['auc_pay']:.3f} / {r['auc_base']:.3f} | {st} | {r['seconds']:.0f} |")
    L += ["", "## Variante \"solo atrasos nuevos\" (excluye contratos que ya tenian 7+ dias abiertos al corte)", "",
          "| Escenario | Positivos | Modelo pagos | Baseline | Δ vs base [IC95%] | Variante GPS | AUC modelo / base |",
          "|---|---:|---|---|---|---|---|"]
    for r in ok:
        L.append(
            f"| {r['scenario']} | {r['new_positives']} | "
            f"{_fmt_rec(r['new_captured_pay'], r['new_positives'], r['new_recall_pay'])} | "
            f"{_fmt_rec(r['new_captured_base'], r['new_positives'], r['new_recall_base'])} | "
            f"{r['new_d_recall_pay_vs_base']:+.3f} [{r['new_d_recall_pay_ci_lo']:+.3f}, {r['new_d_recall_pay_ci_hi']:+.3f}] | "
            f"{_fmt_rec(r['new_captured_gps'], r['new_positives'], r['new_recall_gps'])} | "
            f"{r['new_auc_pay']:.3f} / {r['new_auc_base']:.3f} |")
    L += ["", "## Sensibilidad purgada y modelo elegido automaticamente", "",
          "Purgado = solo entrena con cortes cuyas etiquetas ya se conocian en el corte de prueba (sin informacion del",
          "futuro). El modelo elegido es el que `backtest.choose_model` entregaria con esa regla (mayor recall pooled",
          "entre los LightGBM; empates dentro de 1 pp gana el mas simple).", "",
          "| Escenario | Modelo elegido | Folds purgados | Positivos | Modelo pagos | Baseline | Variante GPS | Δ pagos vs base |",
          "|---|---|---|---:|---|---|---|---|"]
    for r in ok:
        if r["purged_folds"]:
            n = r["purged_positives"]
            L.append(f"| {r['scenario']} | {r['chosen_model']} | {r['purged_folds'].replace('2026-', '').replace(';', ', ')} | {n} | "
                     f"{r['purged_recall_pay']:.3f} ({r['purged_recall_pay'] * n:.0f}/{n}) | "
                     f"{r['purged_recall_base']:.3f} ({r['purged_recall_base'] * n:.0f}/{n}) | "
                     f"{r['purged_recall_gps']:.3f} ({r['purged_recall_gps'] * n:.0f}/{n}) | "
                     f"{r['purged_d_recall_pay_vs_base']:+.3f} |")
        else:
            L.append(f"| {r['scenario']} | {r['chosen_model']} | ninguno observable | 0 | | | | |")
    L += ["", "## Folds walk-forward por escenario (variante todos; modelo pagos vs baseline)", "",
          "| Escenario | Corte | Rol | Etiquetados | Positivos | % cuotas sin etiqueta | Modelo pagos | Baseline | Variante GPS | Nota |",
          "|---|---|---|---:|---:|---:|---|---|---|---|"]
    for r in ok:
        f, d = r["folds"], r["diag"]
        for _, dr in d.iterrows():
            cell = {"pay": "", "base": "", "gps": ""}
            note = ""
            if dr["role"] == "test":
                if dr["fold"] not in r["test_folds_used"].split(";"):
                    note = "**no observable: descartado**"
                else:
                    for key, mod in (("pay", PAY), ("base", REF), ("gps", GPS_VARIANT)):
                        x = f[(f["variant"] == "all") & (f["model"] == mod) & (f["fold"] == dr["fold"])]
                        if len(x):
                            x = x.iloc[0]
                            cell[key] = _fmt_rec(x["captured"], x["positives"], x["recall"])
            L.append(f"| {r['scenario']} | {dr['fold'][5:]} | {dr['role']} | {dr['n']} | {dr['positives']} | "
                     f"{100 * (dr['unknown_installment_share'] if dr['unknown_installment_share'] == dr['unknown_installment_share'] else 0):.0f}% | "
                     f"{cell['pay']} | {cell['base']} | {cell['gps']} | {note} |")
    flagged = [r for r in results if r["flags"]]
    L += ["", "## Banderas", ""]
    L += ([f"- `{r['scenario']}`: {'; '.join(r['flags'])}" for r in flagged] or ["- ninguna"])
    L += ["", "## Tiempo de adaptacion y cambios de codigo", "",
          "| Escenario | Que se edita | Recalculo (s) | Cambio de codigo |", "|---|---|---:|---|"]
    for r in results:
        L.append(f"| {r['scenario']} | `{r['overrides']}` | {r['seconds']:.0f} | "
                 f"{CODE_CHANGE.get(r['group'], 'no (solo config)')} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------ CLI
def parse_set(text: str) -> tuple[str, dict]:
    name, _, body = text.partition(":")
    ov = {}
    for item in filter(None, body.split(",")):
        k, _, v = item.partition("=")
        ov[k.strip()] = json.loads(v.strip().lower() if v.strip().lower() in ("true", "false") else v.strip())
    return name.strip(), {"group": "custom", "desc": body, "overrides": ov}


def check_reference(res: dict, out_dir: Path) -> str:
    """Compare the ``ref`` scenario with the official ``backtest_metrics.csv`` (if present)."""
    official = out_dir.parent / "backtest_metrics.csv"
    if "folds" not in res or not official.exists():
        return "no verificada (falta `ref` u `backtest_metrics.csv`)"
    o = pd.read_csv(official)
    o = o[(o["fold"] == "pooled") & (o["variant"] == "all")].set_index("model")
    diffs = [abs(float(o.loc[m, "captured"]) - float(_pooled(res["folds"], "all", m)["captured"]))
             for m in (REF, PAY, GPS_VARIANT)]
    return ("identica a `backtest_metrics.csv` oficial (capturados iguales)" if max(diffs) < 1e-6
            else f"difiere del oficial en capturados (max {max(diffs):.2f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", action="store_true", help="list built-in scenarios and exit")
    ap.add_argument("--scenarios", default="all", help="comma-separated names or 'all'")
    ap.add_argument("--set", action="append", default=[], metavar="NAME:KEY=VAL,...",
                    help="ad-hoc scenario, e.g. 'mine:DELAY_DAYS=10,HORIZON_DAYS=21'")
    ap.add_argument("--scenarios-file", help="JSON file {name: {group, desc, overrides}} (adds to built-ins)")
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--min-pos", type=int, default=MIN_POS_DEFAULT)
    ap.add_argument("--data-dir")
    ap.add_argument("--out", help="default: $OUTPUT_DIR/stress")
    args = ap.parse_args()
    if args.data_dir:
        os.environ["DATA_DIR"] = args.data_dir
    catalog = dict(SCENARIOS)
    if args.scenarios_file:
        catalog.update(json.loads(Path(args.scenarios_file).read_text()))
    for text in args.set:
        n, sp = parse_set(text)
        catalog[n] = sp
    if args.list:
        for n, sp in catalog.items():
            print(f"{n:20s} {sp['group']:18s} {sp['overrides']}  {sp['desc']}")
        return
    if args.scenarios != "all":
        names = [n.strip() for n in args.scenarios.split(",")]
    elif args.set:
        names = [parse_set(t)[0] for t in args.set]       # --set alone runs only the ad-hoc scenarios
    else:
        names = list(catalog)
    missing = [n for n in names if n not in catalog]
    if missing:
        raise SystemExit(f"unknown scenario(s): {missing}; use --list")

    from . import labels, paths
    from .gps_daily import build_gps_daily
    out_dir = Path(args.out) if args.out else paths.output_dir() / "stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    cuotas, gps = labels.load_cuotas(), build_gps_daily()
    results = []
    for n in names:
        r = run_scenario(n, catalog[n], cuotas, gps, args.n_boot, args.min_pos)
        results.append(r)
        msg = (f"pay={r['recall_pay']:.3f} base={r['recall_base']:.3f} gps={r['recall_gps']:.3f} "
               f"d={r['d_recall_pay_vs_base']:+.3f}" if "folds" in r else "BROKE")
        print(f"[stress] {n:18s} {msg} flags={r['flags']} {r['seconds']}s", flush=True)
    res_df = results_frame(results)
    res_df.to_csv(out_dir / "stress_results.csv", index=False)
    pd.concat([r["folds"] for r in results if "folds" in r]).to_csv(out_dir / "stress_folds.csv", index=False)
    pd.concat([r["diag"] for r in results if "diag" in r]).to_csv(out_dir / "stress_fold_diag.csv", index=False)
    ref = next((r for r in results if r["scenario"] == "ref"), {})
    write_summary_md(results, out_dir / "stress_summary.md", check_reference(ref, out_dir), args.n_boot,
                     args.min_pos)
    print(f"[stress] wrote {out_dir}")


if __name__ == "__main__":
    main()
