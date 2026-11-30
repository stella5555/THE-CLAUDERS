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

## Versioning workflow

`victor` is this member's main branch. Every change ships as a numbered version branch cut from it:

| Step | Command / rule |
|---|---|
| 1. Start a version | `git switch victor && git pull && git switch -c victor-v00N` (next free number: v001, v002, ...) |
| 2. Work | Small conventional commits on `victor-v00N` only |
| 3. Review | Tests green (`uv run pytest -q`), leakage and secret checks, no data or outputs committed |
| 4. Integrate | Open a PR `victor-v00N` -> `victor`; merge with a merge commit once reviewed |
| 5. Release to Kaggle | After the merge, from the repo root: `uv run python scripts/kaggle_release.py victor-v00N --wait 40`, then commit the notebook pin (see below) |
| 6. Keep history | Do not delete version branches; each one documents what that version changed (see table below) |

### Release to Kaggle

`notebooks/victor/runner.ipynb` is a **thin runner**: it runs this repo at a pinned ref/SHA, installs the
locked dependencies (`uv sync --frozen`), links the private dataset into the layout the pipeline expects
(`DATA_DIR/parquet/` + `plantilla_predicciones.csv`), runs `python -m models.victor.run_all --rebuild-gps`,
validates `submission.csv` against the template (492 rows, columns, `[0, 1]`) and prints aggregate backtest
metrics only. No pipeline logic lives in the notebook.

`scripts/kaggle_release.py <branch>` resolves the SHA of `origin/<branch>` (the branch must be pushed),
rewrites `REPO_REF` / `REPO_SHA` in the notebook's config cell and runs `kaggle kernels push -p notebooks/victor`
(`--wait MINUTES` polls `kaggle kernels status`; `--no-push` only rewrites the pin; `KAGGLE_BIN` overrides the CLI path).
Then commit the pin: `chore(victor): pin runner to victor-v00N @ <sha7>`.

- The pin is the exact commit SHA, so what runs on Kaggle is reproducible even if the branch moves.
- The GitHub repo is private, so Kaggle cannot clone it anonymously: the release script ships the exact commit
  (`git archive`) as the private dataset `victor123456789/the-clauders-code` (one dataset version per release, message
  `<branch> @ <sha7>`) and the notebook checks its manifest against the pinned SHA. If the repo is ever made public
  and that dataset is detached from the kernel, the notebook falls back to `git clone` at the same SHA.
- The kernel (`victor123456789/the-clauders-victor-pipeline`) is private, needs Internet ON (phone-verified Kaggle
  account, for PyPI) and the datasets `victor123456789/the-clauders-millennium-hackcis` (data) and
  `victor123456789/the-clauders-code` (code). Outputs go to `/kaggle/working/outputs`
  and `/kaggle/working/submission_<version>.csv` and contain row-level data: keep the notebook private.
- The Kaggle CLI has no kernel version-message option; the pinned SHA is visible in the config cell and the run log.
- Never commit outputs: the notebook is stored without outputs (`uv run nbstripout notebooks/victor/runner.ipynb`).

Git cannot hold both `victor` and `victor/v001` (ref conflict), so versions use a hyphen: `victor-v001`.

| Version | Content |
|---|---|
| v001 | Delinquency pipeline (payments + GPS features, walk-forward backtest, final payment-only LightGBM, SHAP reasons and actions), RESULTS, Streamlit demo with fictitious clients |
| v002 | Kaggle runner notebook pinned to repo versions (`notebooks/victor/`, `scripts/kaggle_release.py`) |
| v004 | Experiments E1-E6 (Day-4, hazard, monotone/tuning, ensemble, robust GPS, calibration) with no adopted change; see `VERSIONS.md` and `uv run python -m models.victor.experiments.run_v004` |

Every experiment, adopted or rejected, is logged in `VERSIONS.md`.
