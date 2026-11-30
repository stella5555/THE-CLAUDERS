# models/victor

Victor's pipeline (branch `victor`): GPS + payment history model for the Millennium challenge.

## Run everything

```bash
cp .env.example .env          # then set DATA_DIR=<folder with parquet/ and plantilla_predicciones.csv>
uv run python -m models.victor.run_all            # add --rebuild-gps if the GPS aggregation changed
```

Everything confidential (daily GPS cache, backtest tables, `submission.csv`, `alertas.csv`,
`findings.md`) is written to `$OUTPUT_DIR` (default `$DATA_DIR/outputs`), never inside the repo.
`RESULTS.md` is regenerated in this folder and contains aggregates only.

Business rules (7-day threshold, 14-day horizon, top 20%, cutoffs) are read from `eval/config.py`:
change one line there and rerun.

## Modules

| File | Role |
|---|---|
| `gps_daily.py` | DuckDB aggregation of the 237M GPS points to one row per unit-day (cached) |
| `labels.py` | contract labels per as-of date (censoring, `Refinanciada`, config-driven thresholds) |
| `features.py` | `build_features(as_of, ...)`: payment features censored at as-of + GPS windows 7/14/28 |
| `models.py` | rule baseline, LightGBM and logistic models, in-fold feature selection |
| `backtest.py` | walk-forward folds, metrics with bootstrap CIs, model choice |
| `final.py` | final fit, `submission.csv`, SHAP alerts |
| `explain.py` | SHAP -> Spanish reason codes -> recommended collections action |
| `findings.py`, `report.py` | hypothesis tests, bonus finding, `findings.md` and `RESULTS.md` |

Tests: `uv run pytest -q` (leakage guards in `tests/test_victor_leakage.py`).
