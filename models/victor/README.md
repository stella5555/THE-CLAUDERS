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

## Demo app (Streamlit, `models/victor/app/`)

"Solución agéntica" demo: collections inbox, contract sheet (SHAP drivers, installment history, GPS context),
a collections agent (explanation + WhatsApp/call drafts), a business-rule simulator and the aggregate findings.

```bash
uv run streamlit run models/victor/app/app.py      # http://localhost:8501
cloudflared tunnel --url http://localhost:8501     # public URL (fictitious data only)
```

- **Data**: ~150 FICTITIOUS contracts (`DEMO0001`...) from the deterministic generator `app/fake_data.py`. Real
  data is never shown by default, so the public tunnel is safe. Local-only opt-in:
  `DEMO_REAL_DATA=1 DATA_DIR=<folder> uv run streamlit run ...` (red banner, LLM agent disabled; do NOT tunnel it).
- **Scoring**: the pipeline's own code (`features.build_features`, LightGBM models, `explain.build_alerts`). The final
  model is exported once with `uv run python -m models.victor.app.export_model` to
  `$OUTPUT_DIR/demo_model.joblib` (outside the repo, trees only). If it is missing, the app runs a training run of
  the same model spec on a fictitious population (about 15 s).
- **Agent**: with `ANTHROPIC_API_KEY` set it uses the Anthropic SDK (`claude-sonnet-5-5`) and sends ONLY the selected
  fictitious contract's features, reasons and action. Without a key (or on any error) it falls back to a
  deterministic Spanish template, so the demo always works.
- **Cambio de regla**: sliders for `DELAY_DAYS`, `HORIZON_DAYS` and `TOP_FRAC` from `eval/config.py`. The top
  fraction recomputes tiers instantly; threshold/horizon change the labels, so the pipeline is retrained on the
  fictitious population.
- **cloudflared** is not installed by the repo: `brew install cloudflared` (macOS) or download the binary from
  the Cloudflare releases page into `~/.local/bin` (no sudo needed).

Tests: `uv run pytest -q tests/test_victor_app.py`.
