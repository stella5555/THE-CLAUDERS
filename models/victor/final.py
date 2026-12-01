"""Final fit on every observable fold, prediction at the real cutoff, submission and alerts.

* The shipped model comes from ``backtest_summary.json`` (see ``backtest.choose_model``): highest
  pooled recall@20% inside the LightGBM pool (per-contract explanations use SHAP
  ``TreeExplainer``), ties within 1 pp go to the simpler model.
* ``submission.csv`` (also written, byte-identical, as ``predicciones_contrato.csv``) matches the organisers' template exactly. A second file with the
  payments + GPS model is written as ``submission_alt_pay_gps.csv`` for reference.
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd

from eval import config

from . import explain, paths, settings
from .backtest import build_fold_tables, load_inputs
from .features import build_features
from .models import SPECS, fit_predict

KEY = "client_code"
TEMPLATE_COLS = ["codigo_cliente", "fecha_corte", "probabilidad"]


def pick_final_model() -> tuple[str, str]:
    """The decision is taken once, in backtest.run_all, and stored in backtest_summary.json."""
    summary = json.loads((paths.output_dir() / "backtest_summary.json").read_text())
    return summary["chosen_model"], "LightGBM pool (SHAP TreeExplainer): " + summary["choice_reason"]


def validate_submission(sub: pd.DataFrame, template: pd.DataFrame) -> None:
    assert list(sub.columns) == list(template.columns) == TEMPLATE_COLS, "columns/order differ"
    assert len(sub) == len(template) == 492, f"expected 492 rows, got {len(sub)}"
    assert (sub["codigo_cliente"].to_numpy() == template["codigo_cliente"].to_numpy()).all(), "row order differs"
    assert (sub["fecha_corte"].astype(str) == template["fecha_corte"].astype(str)).all(), "fecha_corte differs"
    p = sub["probabilidad"].to_numpy(dtype=float)
    assert not np.isnan(p).any(), "NaN in probabilidad"
    assert ((p >= 0) & (p <= 1)).all(), "probabilidad outside [0, 1]"
    assert sub["codigo_cliente"].is_unique


def _fit_all(model_name: str, tables: dict, X_final: pd.DataFrame):
    X = pd.concat([tables[a][0] for a in settings.ALL_FOLDS])
    y = pd.concat([tables[a][1] for a in settings.ALL_FOLDS]).to_numpy().astype(int)
    pred, models, keep = fit_predict(SPECS[model_name], X, y, X_final, return_models=True)
    return pred, models, keep, len(X), float(y.mean())


def run_final() -> dict:
    out = paths.output_dir()
    cuotas, gps = load_inputs()
    tables = build_fold_tables(cuotas, gps)
    template = pd.read_csv(paths.template_path(), dtype={"fecha_corte": str})
    clients = list(template["codigo_cliente"])
    cutoff = pd.Timestamp(config.FINAL_CUTOFF)
    assert gps["date"].max() < cutoff, "GPS rows on or after the cutoff would leak"
    X_final = build_features(cutoff, cuotas, gps, clients=clients).loc[clients]

    pick, why = pick_final_model()
    pred, models, keep, n_train, base = _fit_all(pick, tables, X_final)
    prob = pd.Series(np.clip(pred, 0.0, 1.0), index=X_final.index)

    sub = template.copy()
    sub["probabilidad"] = prob.reindex(sub["codigo_cliente"]).to_numpy()
    validate_submission(sub, template)
    sub.to_csv(out / "submission.csv", index=False, float_format="%.6f")
    check = pd.read_csv(out / "submission.csv", dtype={"fecha_corte": str})
    validate_submission(check, template)
    # Entregable 1 under its official name (rule change 2026-11-30): same bytes as submission.csv.
    shutil.copyfile(out / "submission.csv", out / "predicciones_contrato.csv")

    alt_name = "pay_gps_lgbm"
    alt_pred, *_ = _fit_all(alt_name, tables, X_final)
    alt = template.copy()
    alt["probabilidad"] = np.clip(alt_pred, 0, 1)
    validate_submission(alt, template)
    alt.to_csv(out / "submission_alt_pay_gps.csv", index=False, float_format="%.6f")

    # explanations (SHAP on the shipped model)
    sv = explain.mean_shap(models, X_final[keep])
    alerts, long = explain.build_alerts(X_final, sv, keep, prob, config.TOP_FRAC)
    alerts.to_csv(out / "alertas.csv", index=False)
    explain.rule_table().to_csv(out / "reglas_motivo_accion.csv", index=False)
    long.to_csv(out / "motivos_largo.csv", index=False)

    imp = pd.Series(np.abs(sv).mean(axis=0), index=keep).sort_values(ascending=False)
    info = {
        "model": pick, "reason": why, "n_train": n_train, "train_base_rate": base,
        "features_kept": keep, "mean_abs_shap": imp.round(4).to_dict(),
        "n_pred": len(sub), "pred_mean": float(prob.mean()),
        "n_alto": int((alerts["tier"] == "alto").sum()),
        "family_top1_share": (long[long["rank"] == 1]["familia"].value_counts(normalize=True)
                              .round(3).to_dict()),
        "family_any_share": (long[long["origen"] == "score"].groupby("familia")["codigo_cliente"].nunique()
                             / len(sub)).round(3).to_dict(),
        "gps_context_share": (long[long["origen"] == "contexto_gps"].groupby("familia")["codigo_cliente"].nunique()
                              / len(sub)).round(3).to_dict(),
        "tier_counts": alerts["tier"].value_counts().to_dict(),
        "reason_family_by_tier": {t: g[g["origen"] == "score"]["familia"].value_counts().to_dict()
                                  for t, g in long.groupby("tier")},
        "alt_corr": float(np.corrcoef(prob.to_numpy(), alt["probabilidad"].to_numpy())[0, 1]),
        "alt_top20_overlap": float(len(set(prob.nlargest(99).index) &
                                       set(pd.Series(alt["probabilidad"].to_numpy(), index=prob.index).nlargest(99).index)) / 99),
    }
    (out / "final_summary.json").write_text(json.dumps(info, indent=2))
    print(f"[final] model={pick}; trained on {n_train} rows; wrote submission/alertas to {out}")
    return info
