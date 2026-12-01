# models/victor

Victor's pipeline (branch `victor`): GPS + payment history model for the Millennium challenge.

## Run everything

```bash
cp .env.example .env          # then set DATA_DIR=<folder with parquet/ and plantilla_predicciones.csv>
uv run python -m models.victor.run_all            # add --rebuild-gps if the GPS aggregation changed
uv run python -m models.victor.run_all --deliverable e1   # only predicciones_contrato.csv (data <= 2026-11-01); e2 needs parquet_nov/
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
| `final.py` | final fit, `submission.csv` (= `predicciones_contrato.csv`), SHAP alerts |
| `installment.py` | Entregable 2: per-installment labels, arrears exclusion, features, backtest, final `predicciones_cuota.csv` |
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

- **v005 pages** (6-9): playbook day 1-7, flexible-fee simulator, rising-risk watchlist, pilot and fairness (see `VERSIONS.md`).
- **v013 page** (10): "Impacto en cobranza", business-impact calculator. Capture rates are real backtest aggregates; S/ figures appear only from assumptions the user enters (`app/impact.py`).
- **Jury Q&A**: `PREGUNTAS_JURADO.md` (preparation guide with evidence for the final).

Tests: `uv run pytest -q tests/test_victor_app.py tests/test_victor_playbook.py tests/test_victor_impact.py`.

## Robustez ante cambios de regla

`uv run python -m models.victor.stress_test` (`--list`, `--scenarios delay_10,top_0.30`, `--set "mi:DELAY_DAYS=10,HORIZON_DAYS=21"`)
reejecuta el backtest con la regla cambiada en memoria (no toca `eval/config.py` ni los archivos oficiales) y escribe
`$OUTPUT_DIR/stress/` (`stress_results.csv`, `stress_folds.csv`, `stress_summary.md`; solo agregados).

**Plan de respuesta al cambio de regla.** Cuando se anuncie la regla: (1) edita la linea correspondiente de `eval/config.py`
(`DELAY_DAYS`, `HORIZON_DAYS`, `TOP_FRAC`, o los interruptores `REFINANCED_AS_UNPAID`, `PARTIAL_AS_LATE`,
`MIN_HISTORY_INSTALLMENTS`; para mover cortes, `BACKTEST_CUTOFF` y `EXTRA_BACKTEST_CUTOFFS`); si la regla es nueva, primero
pruebala con `stress_test --set` y agrega el interruptor en `labels.py`/`features.py`; (2) ejecuta
`uv run python -m models.victor.run_all` (cerca de 1 minuto con el GPS en cache): los cortes que ya no son observables se
descartan solos y el modelo se vuelve a elegir; (3) valida: el `RESULTS.md` regenerado debe mostrar mejora positiva sobre
la regla de pagos, positivos suficientes por corte y el aviso de cortes excluidos; el script ya comprueba que
`submission.csv` tenga 492 filas, columnas del template y probabilidades en [0, 1]; (4) crea una rama `victor-v00N`,
commit convencional con el cambio de config y PR hacia `victor`; (5) tras el merge, vuelve a publicar con
`uv run python scripts/kaggle_release.py victor-v00N --wait 40`, descarga `submission_<version>.csv` y súbelo.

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
| v003 | Rule-change robustness: `stress_test.py` harness (16 scenarios on real data), data-dynamics switches in `eval/config.py` (`REFINANCED_AS_UNPAID`, `PARTIAL_AS_LATE`, `MIN_HISTORY_INSTALLMENTS`), automatic exclusion of unobservable folds, robustness section in RESULTS |
| v004 | Experiments E1-E6 (Day-4, hazard, monotone/tuning, ensemble, robust GPS, calibration) with no adopted change; see `VERSIONS.md` and `uv run python -m models.victor.experiments.run_v004` |
| v005 | Streamlit "aportes extra" from Mexican comparables: day 1-7 playbook, flexible-fee simulator, WhatsApp templates, rising-risk watchlist, pilot and fairness page |
| v006 | Polish (UI/docs only): conservative headline figures on the Hallazgos page, rule-change robustness block, page 9 caption fix |
| v007 | Master project log in Spanish (`BITACORA.md`): challenge, data, dated decisions, results, versions, deliverables and risks (docs only) |
| v008 | BITACORA fix: jury weights and pre-review rubric confirmed against the official rules page |
| v009 | Rule change (2026-11-30): Entregable 2 `predicciones_cuota.csv` (per installment, arrears excluded, extra GPS week) + Entregable 1 as `predicciones_contrato.csv` (unchanged); `--deliverable e1|e2|both` |
| v010 | Team starter notebook updated for the rule change (Nov GPS week, per-installment template, exclusion check) |
| v011 | Entregable 2 experiments X1-X5 (installment differentiation, rank-aware training, E1 blend, pre-due GPS, tie-breaks): none beats v009 beyond noise, official model and CSVs unchanged; conservative E2 recall 166/229 = 0.725; right-censoring of the 2026-10-18 second installments documented |
| v012 | Techniques from public Kaggle notebooks (discrete-time hazard / survival, ordinal buckets and expected lateness, roll-rate Markov chain, rank blends) tested on E2 and, report-only, on E1: none meets the pre-set rule (best E2 conservative 167/229 vs 166, E1 169-173/289 vs 172); official models and CSVs unchanged |
| v013 | Jury Q&A guide (`PREGUNTAS_JURADO.md`, 44 questions with evidence) and Streamlit page 10 "Impacto en cobranza" (real backtest capture rates, money only from user assumptions); docs/UI only, official models and CSVs unchanged |
| v014 | BITACORA: version statuses updated and log of independent reviews per version |
| v015 | Experiment: E1 model for NEW delinquencies only vs ALL (variants ALL / NEW_A / NEW_B, M0-M4): putting arrears contracts last gives NEW_A recall 0.705 vs 0.385 but ALL 0.381 vs 0.595; a hedge penalty keeps ALL within noise (170 vs 172 of 289) and reaches 0.532 on NEW_A; candidate CSVs per Millennium's answer, official CSV unchanged |

Every experiment, adopted or rejected, is logged in `VERSIONS.md`.
