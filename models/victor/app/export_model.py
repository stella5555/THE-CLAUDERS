"""Persist the shipped payment-only LightGBM model so the demo app can score without retraining.

Run once, locally, with the confidential data available::

    uv run python -m models.victor.app.export_model

It reuses the final-fit code of the pipeline (``models.victor.final``): same model choice
(``backtest_summary.json``), same training folds, same in-fold feature selection. The artifact
is written to ``$OUTPUT_DIR`` (default ``$DATA_DIR/outputs/demo_model.joblib``), i.e. OUTSIDE the
repository, and contains only trees (no client rows). Load it only from a path you control: it is
a pickle.
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

ARTIFACT_NAME = "demo_model.joblib"


def main() -> None:
    import joblib
    import numpy as np
    import pandas as pd

    from eval import config
    from models.victor import final, paths, settings
    from models.victor.backtest import build_fold_tables, load_inputs
    from models.victor.features import build_features

    cuotas, gps = load_inputs()
    tables = build_fold_tables(cuotas, gps)
    template = pd.read_csv(paths.template_path(), dtype={"fecha_corte": str})
    clients = list(template["codigo_cliente"])
    X_final = build_features(pd.Timestamp(config.FINAL_CUTOFF), cuotas, gps, clients=clients).loc[clients]

    name, why = final.pick_final_model()
    pred, models, keep, n_train, base = final._fit_all(name, tables, X_final)
    bundle = {
        "model_name": name,
        "why": why,
        "models": models,
        "keep": keep,
        "n_train": n_train,
        "train_base_rate": base,
        "delay_days": config.DELAY_DAYS,
        "horizon_days": config.HORIZON_DAYS,
        "top_frac": config.TOP_FRAC,
        "cutoff": str(config.FINAL_CUTOFF),
        "folds": [str(f) for f in settings.ALL_FOLDS],
        "mean_pred_final": float(np.mean(pred)),
    }
    out = paths.output_dir() / ARTIFACT_NAME
    joblib.dump(bundle, out)
    print(f"[export_model] {name}: {len(models)} boosters, {len(keep)} features -> {out}")


if __name__ == "__main__":
    main()
