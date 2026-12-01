# Versions log: Victor / Millennium delinquency model

One section per version branch (`victor-v00N`, cut from `victor`). Every experiment is logged here, adopted or
rejected, with aggregate numbers only (no contract codes, no row-level data). The workflow is in `README.md`.

Primary metric everywhere: recall in the top 20% of contracts per fold (absolute counts shown), pooled over folds
as the micro-average of the per-fold top-20% selections. Walk-forward only (train on earlier as-of folds).

## v001 (branch `victor-v001`, 2026-11-29)

- Goal: first end-to-end pipeline for the 2-week / 7-day delinquency target.
- Changes: leakage-safe features (payments censored at the as-of date, GPS windows 7/14/28 days with explicit
  no-signal modelling), contract labels with right-censoring and `Refinanciada` handling, walk-forward backtest with
  bootstrap CIs, final payment-only LightGBM (14 in-fold-selected features, 5 seeds), SHAP reasons and actions,
  Streamlit demo with fictitious clients.
- Result (conservative folds 2026-10-04 and 2026-10-11): recall@20% 0.595 (172/289), AUC 0.880; rule baseline 0.401 (116/289).
  Pooled with the right-censored fold 2026-10-18: 0.607 (252/415), AUC 0.904 (see `RESULTS.md`).
- Decision: adopted (the first official model). GPS adds no incremental value on top of payments.

## v002 (branch `victor-v002`, 2026-11-29)

- Goal: reproducible Kaggle execution.
- Changes: thin runner notebook pinned to a repo SHA and `scripts/kaggle_release.py`; no model change.
- Decision: adopted (infrastructure only).

## v003 (branch `victor-v003`, 2026-11-30)

- Goal: be ready for the announced rule change (Millennium said one rule of the dynamics would change during the event).
- Changes: `models/victor/stress_test.py` re-runs the full backtest (labels, features, folds, models) under 16 changed
  rules on the real data (delay 5/7/10/14 days, horizon 7/14/21, managed share 10-30%, combinations, `Refinanciada`
  as unpaid, partial payment as late, minimum history, cutoffs one week earlier). New switches in `eval/config.py`, all
  off by default: `REFINANCED_AS_UNPAID`, `PARTIAL_AS_LATE`, `MIN_HISTORY_INSTALLMENTS`. Test folds whose labels are no
  longer observable under the new rule (under 20 positives or negatives) are dropped automatically and also left out of
  the final training set; empty folds no longer crash the pipeline. README has the rule-change response plan.
- Result (scenario comparison, pooled over the test folds that remain observable in each scenario; NOT the headline):
  the payment model beats the payment rule in 16 of 16 scenarios, delta recall +0.097 to +0.270 (paired 95% CI excludes 0
  in all). The conservative headline is unchanged: folds 2026-10-04 and 2026-10-11, recall@20% about 0.60 vs about 0.40
  for the rule. With default settings `submission.csv` is byte-identical to the official one.
- Decision: adopted as tooling. No change to the delivered model or its default behavior.

## v004 (branch `victor-v004`, 2026-11-30)

**Goal.** Try to improve the final payment-only LightGBM with small, leakage-safe experiments, each measured on the
same folds with the same metric and a paired bootstrap against the current model.

**Protocol.**
- Decision folds ("conservative"): 2026-10-04 (142 positives) and 2026-10-11 (147 positives), 289 positives and 996
  contract-folds in total. Ceiling of recall@20% on these folds is 200/289 = 0.692.
  Fold 2026-10-18 is right-censored: reported in the last column, never used for decisions.
- Training: all earlier as-of folds (same as `backtest.py`). Everything learned (feature selection, hyperparameters,
  hazard tables, calibrators, stackers) is fitted inside the training folds; nested/inner validation is an inner
  walk-forward over those folds only.
- CIs: paired cluster bootstrap over contracts (1000 draws, a contract carries all its fold rows) of the difference
  against the reference `pay_lgbm` (identical to the v001 final model; it reproduces 83/142, 89/147 and 80/126 exactly).
- Decision rule (set before running): adopt only if pooled recall@20% improves by at least +0.010 (about 3 of 289
  positives), the CI of the difference is not clearly negative (lower bound above -0.02), AUC does not drop, and
  neither fold loses captures; or recall is equal with a simpler model or measurably better calibration.
- Reproduce: `uv run python -m models.victor.experiments.run_v004` (about 2 minutes, writes to `$OUTPUT_DIR`).

**Experiments.**

| Id | What | Code |
|---|---|---|
| E1 | Day-4 features: count/share of installments 4-6 days late, count/share at 4+ days, last installment 4+ late, open installments aged 4+ (and aged 4-6) at the cutoff, longest and current streaks of 4+ and of any late | `experiments/extra_features.py` (`d4_*`) |
| E2 | Hazard features: empirical P(next installment 7+ days late given the bucket of the previous one, and of the previous two), fitted on the history visible at each as-of date (outcomes known at that date only); applied to the last bucket, mean over the last 4, and the oldest open installment | `HazardTable`, `haz_*` |
| E3 | Monotone constraints in LightGBM (business direction per feature) and nested hyperparameter search (18 configs, inner walk-forward, recall + AUC score) | `experiments/variants.py` |
| E4 | Rank-average (and probability-average) of LightGBM and L2 logistic regression | `ensemble_fitter` |
| E5 | Robust GPS only: no-signal share, worked-days rate 7d vs 28d, sudden stop (3+ trailing days with signal and under 20 km after an active period), alone, as interactions with payment risk, and as a stacker on top of the payment score | `gx_*`, `gxi_*`, `stack_fitter` |
| E6 | Platt and isotonic calibration fitted on inner out-of-fold scores | `calibrated_fitter` |
| extra | Number of selected features (8, 10, 20, all) as a simplicity check | `x_*` |

**Results (conservative folds; captured positives in the top 20%).**

| Variant | 10-04 (/142) | 10-11 (/147) | Pooled (/289) | Recall@20% | Δ recall [95% CI] | AUC | Δ AUC [95% CI] | Brier | 10-18 (/126), report only |
|---|---|---|---|---|---|---|---|---|---|
| rule baseline | 59 | 57 | 116 | 0.401 | -0.194 [-0.266, -0.137] | 0.8076 | -0.0723 [-0.102, -0.045] |  | 46 |
| **pay_lgbm (v001 final, reference)** | 83 | 89 | 172 | 0.595 | ref. | 0.8799 | ref. | 0.1066 | 80 |
| pay logistic L2 | 82 | 90 | 172 | 0.595 | +0.000 [-0.022, +0.023] | 0.8800 | +0.0001 [-0.013, +0.012] | 0.1066 | 79 |
| E1 +Day-4, LightGBM | 83 | 89 | 172 | 0.595 | +0.000 [-0.007, +0.006] | 0.8794 | -0.0005 [-0.002, +0.000] | 0.1067 | 80 |
| E1 +Day-4, logistic | 82 | 90 | 172 | 0.595 | +0.000 [-0.022, +0.023] | 0.8800 | +0.0001 [-0.013, +0.012] | 0.1066 | 79 |
| E2 +hazard, LightGBM | 84 | 89 | 173 | 0.599 | +0.003 [-0.012, +0.007] | 0.8774 | -0.0025 [-0.009, +0.003] | 0.1071 | 80 |
| E2 +hazard, logistic | 83 | 90 | 173 | 0.599 | +0.003 [-0.016, +0.022] | 0.8770 | -0.0029 [-0.016, +0.009] | 0.1065 | 80 |
| E1+E2, LightGBM | 84 | 87 | 171 | 0.592 | -0.003 [-0.016, +0.007] | 0.8777 | -0.0023 [-0.008, +0.003] | 0.1071 | 80 |
| E1 +Day-4, no feature selection | 83 | 88 | 171 | 0.592 | -0.003 [-0.011, +0.007] | 0.8797 | -0.0002 [-0.004, +0.003] | 0.1062 | 81 |
| E2 +hazard, no feature selection | 83 | 88 | 171 | 0.592 | -0.003 [-0.016, +0.007] | 0.8795 | -0.0004 [-0.006, +0.005] | 0.1067 | 80 |
| E1+E2, no feature selection | 83 | 88 | 171 | 0.592 | -0.003 [-0.014, +0.007] | 0.8790 | -0.0010 [-0.007, +0.005] | 0.1067 | 80 |
| E3 monotone | 84 | 88 | 172 | 0.595 | +0.000 [-0.011, +0.012] | 0.8769 | -0.0030 [-0.009, +0.003] | 0.1062 | 80 |
| E3 nested tuning | 82 | 89 | 171 | 0.592 | -0.003 [-0.014, +0.008] | 0.8787 | -0.0012 [-0.007, +0.006] | 0.1083 | 81 |
| E3 monotone + tuning | 83 | 89 | 172 | 0.595 | +0.000 [-0.010, +0.014] | 0.8790 | -0.0009 [-0.007, +0.005] | 0.1068 | 80 |
| E4 rank-avg LGBM+logit | 82 | 89 | 171 | 0.592 | -0.003 [-0.017, +0.018] | 0.8849 | +0.0050 [-0.002, +0.012] |  | 80 |
| E4 prob-avg LGBM+logit | 82 | 89 | 171 | 0.592 | -0.003 [-0.017, +0.018] | 0.8829 | +0.0029 [-0.008, +0.012] | 0.1056 | 79 |
| E4 rank-avg with Day-4 | 82 | 89 | 171 | 0.592 | -0.003 [-0.017, +0.018] | 0.8845 | +0.0046 [-0.002, +0.011] |  | 80 |
| E5 +robust GPS | 83 | 89 | 172 | 0.595 | +0.000 [-0.010, +0.010] | 0.8812 | +0.0012 [-0.001, +0.004] | 0.1068 | 80 |
| E5 +GPS and interactions | 83 | 88 | 171 | 0.592 | -0.003 [-0.010, +0.010] | 0.8817 | +0.0017 [-0.003, +0.006] | 0.1065 | 80 |
| E5 interactions only | 83 | 88 | 171 | 0.592 | -0.003 [-0.011, +0.006] | 0.8793 | -0.0006 [-0.003, +0.002] | 0.1067 | 81 |
| E5 stacker with 3 GPS flags | 83 | 89 | 172 | 0.595 | +0.000 [+0.000, +0.007] | 0.8807 | +0.0008 [-0.002, +0.004] | 0.1065 | 80 |
| extra: 8 features | 83 | 88 | 171 | 0.592 | -0.003 [-0.011, +0.010] | 0.8789 | -0.0011 [-0.005, +0.003] | 0.1074 | 81 |
| extra: 10 features | 82 | 88 | 170 | 0.588 | -0.007 [-0.014, +0.010] | 0.8814 | +0.0014 [-0.001, +0.005] | 0.1071 | 81 |
| extra: 20 features | 83 | 88 | 171 | 0.592 | -0.003 [-0.011, +0.006] | 0.8787 | -0.0012 [-0.005, +0.002] | 0.1066 | 80 |
| extra: all payment features | 83 | 89 | 172 | 0.595 | +0.000 [-0.007, +0.004] | 0.8794 | -0.0005 [-0.004, +0.003] | 0.1064 | 81 |
| E6 Platt | 83 | 89 | 172 | 0.595 | +0.000 [+0.000, +0.000] | 0.8801 | +0.0001 [-0.000, +0.000] | 0.1064 | 80 |
| E6 isotonic | 82.4 | 89.5 | 171.9 | 0.595 | -0.000 [-0.011, +0.015] | 0.8751 | -0.0048 [-0.011, +0.001] | 0.1066 | 80.8 |

Brier and AUC are pooled over the two conservative folds; rank-averaged scores are not probabilities, so they have no Brier.

**Noise floor.** Re-running with three disjoint seed sets moves the reference between 171 and 172 of 289, and the
variants between 170 and 173: every difference in the table above is within seed noise. Of the 26 variants none
reaches +3 captures, none improves both folds, and the best single result (E2, +1 capture) loses 0.0025 AUC.
Purged sensitivity (train only on folds whose labels were fully known at the test date; one conservative fold,
2026-10-11, 147 positives): reference 90/147, every variant 89-91/147.

**Findings by experiment.**

- **E1 Day-4: rejected.** Same 172/289, AUC -0.0005. The new features are individually strong (share of installments
  4+ days late has univariate AUC 0.867) but redundant with the existing lateness features: the in-fold top-14
  selection picks none of them for the two conservative folds, and without any selection the result is 171/289
  (-1, AUC -0.0002).
- **E2 Hazard: rejected.** 173/289 (+1, not significant), AUC -0.0025. The mean hazard over the last 4 installments is
  the best single feature (univariate AUC 0.875), selected in every fold, but it is a transformation of information
  the trees already use. E1+E2 together: 171/289; without feature selection E2 gives 171/289 and E1+E2 171/289.
- **E3 Monotone / tuning: rejected.** Monotone constraints keep recall (172/289) and Brier (0.1062, -0.0005, CI
  [-0.0016, +0.0005]) but AUC drops 0.003, so there is no measurable benefit besides the guaranteed risk direction.
  Nested tuning loses one capture and worsens Brier by +0.0016 (CI [+0.0006, +0.0027]); the search picks different
  configurations in every inner split (3 to 6 leaves, 100 to 260 trees), a sign that there is nothing stable to tune
  with about 1000 to 2000 training rows. The current hand-set regularised configuration stays.
- **E4 Ensemble: rejected.** 171/289 (-1), AUC +0.005 (CI [-0.002, +0.012]) for rank-average, +0.003 for probability-average
  (Brier -0.0010, CI [-0.0028, +0.0009]). Better ranking overall but not in the top-20% region that matters, and it
  doubles the models to maintain (and SHAP explains only the LightGBM part).
- **E5 GPS revisit: rejected, honest null.** Robust GPS features and their interactions give 171-172/289 (AUC +0.001 to
  +0.002, inside noise). Flag coverage is tiny: 18 to 23 of 996 contract-folds per flag, and the no-signal share is
  0.4% on average. Positive rate with the flag "worked share fell by at least 0.3 (7d vs 28d)": 65% (23 contract-folds) against 28% without;
  controlling for the payment score the flag coefficient is +1.56 (CI [+0.47, +2.89]), so there is a hint of
  incremental information, but only 7 flagged contract-folds sit in the boundary band (ranks 10% to 30%), all positive,
  and the stacker with the three pre-specified flags (a multiplicity of 3) captures exactly the same 172/289. Not
  actionable with about 8 weeks of GPS history; worth re-testing when more weeks exist.
- **E6 Calibration: rejected (cosmetic).** The reference is already well calibrated (ECE 0.013 with 5 quantile
  bins; bins from 0.07 predicted vs 0.065 observed to 0.84 vs 0.86). Platt does not change the ranking (172/289, same
  AUC) and reduces ECE to 0.003 and Brier by 0.0003 (CI [-0.0009, +0.0005]), inside noise; isotonic creates ties and
  worsens ECE to 0.032 and AUC by 0.005. Not worth an extra out-of-fold fitting stage that, for the earliest fold,
  would be trained on a single inner fold.
- **Extra, number of features: no effect.** 8, 10, 20 or all payment features give 170-172/289; the 14-feature
  selection is not driving anything.

**Decision: no change adopted.** No variant meets the rule: none gains +0.010 recall, none improves both folds, and
none has a calibration gain beyond noise. The v001 final model (payment-only LightGBM) remains the model used by
`run_all`; `models/victor/final.py` and the submission are unchanged and **no new submission was generated**.
`models/victor/RESULTS.md` is unchanged (it is generated by `run_all` and no aggregate it reports changed).

**Interpretation.** The payment-only model sits on a plateau: the top 20% is already 86% precise (172 of 200 slots),
so the remaining headroom to the 0.692 ceiling is in 28 slots. Of the 117 positives outside the top 20%, 106 have
some visible lateness (83 reached 4+ days) and only 11 have a clean history: they lose the competition for 100 slots
per fold against more extreme contracts rather than being invisible. Better features of the same payment history, other learners, tuning and
calibration cannot create information that is not there. A lever that might matter, untested here (hypothesis), is more history: each additional week of payments adds
training folds and richer lateness history.

**Code changes.**
- `features.py`: the censoring block of `_payment_features` is now `censor_history()` so the experimental features
  reuse exactly the same censored view (behaviour-preserving: v001 numbers reproduced exactly).
- `experiments/` (new): `extra_features.py`, `variants.py`, `run_v004.py`. None of the experimental columns is part of
  the base feature table (prefixes `d4_`, `haz_`, `gx_`, `gxi_`, never `pay_`/`gps_`), so v001 specs cannot pick them up.
- Tests: `tests/test_victor_leakage.py` extended (hand-computed Day-4 features, open-installment censoring, hazard fit
  only on outcomes known at the as-of date and independent of which contracts have a label, features invariant to
  every payment and GPS fact after the as-of date, robust GPS sudden-stop semantics, inner folds strictly later than
  their training folds, monotone map names real features).

**Official submission.** The official `submission.csv` is untouched. Promoting any future candidate to official needs
the team's approval.

## v005: "aportes extra" from the Mexican comparables research

Adds four sections to the Streamlit demo (fictitious clients only) and WhatsApp templates in the agent page.
Everything is a proposal to validate in a pilot: no effect of contact or flexibility on delinquency is measured.

| Piece | Where |
|---|---|
| A. Playbook day 1-7: stickiness curve (3.9 / 7.3 / 29.1 / 68.3%), daily ladder ordered by model score, "if I can only contact N contracts" capture curve (model vs payment rule vs random; conservative real backtest, folds Oct 4 and 11: 0.595 vs 0.401 at top 20%; pooled 3 folds 0.607 vs 0.390 is secondary) | page 6 |
| B. Reason -> action map from observable signals only; unobservable causes as an "ask in the contact" checklist | page 6 |
| C. Flexible-fee simulator with break-even formula `delta* = S*d*w / L` (delay cost is an editable assumption) | page 7 |
| D. Three WhatsApp templates (day 1-3, day 4, offer), filled per fictitious contract | agent page, page 6 |
| E. Weekly rising-risk watchlist (previous week re-scored at cutoff - 7 days with the same pipeline) | page 8 |
| F. Fairness guardrail: feature audit + segment-performance placeholder | page 9 |
| G. Randomized pilot card (day-4 human contact vs automated message, 8 weeks) with sample-size calculator | page 9 |

Code: `app/playbook.py` (logic), `app/pages_v005.py` (pages), `app/charts_playbook.py`; `scoring.predict` factored out of
`scoring.score`. Tests: `tests/test_victor_playbook.py`.

## v006: polish (Hallazgos page, robustness block)

UI and docs only: the pipeline, `eval/config.py` and the official `submission.csv` are untouched.

| Change | Where |
|---|---|
| Page 5 headline is now the conservative backtest (folds Oct 4 and 11): recall@20% 0.595 (172/289) vs 0.401 (116/289) for the payment rule, AUC 0.878-0.886, precision@20% 0.83-0.89. Pooled 0.607 / 0.390 / AUC 0.904 stays as a secondary line ("promedio 3 cortes (el del 18 oct es optimista)") | `app/app.py`, `app/findings_data.py` (reuses `playbook.conservative_top20()`) |
| New block "Robustez ante cambios de regla" on page 5: model beats the payment rule in 16 of 16 stress scenarios, delta recall +0.10 to +0.27 (CI excludes 0), adaptation 16-30 s (config edit) / under 80 s full pipeline, compact per-scenario table | `app/app.py`, `app/findings_data.py` |
| Page 9 caption no longer repeats "alargar el plazo" | `app/pages_v005.py` |
| Tests: headline values on page 5, robustness numbers must match `RESULTS.md` | `tests/test_victor_app.py` |

## v007: master project log (bitácora)

Docs only (2026-11-30): the pipeline, `eval/config.py`, `RESULTS.md` and the official `submission.csv` are untouched.

| Change | Where |
|---|---|
| New dated master document in Spanish: challenge and rules, data windows and quality findings, chronology of decisions, results (per-fold and pooled backtest, conservative figures 0.595 vs 0.401, GPS verdict, day-4 finding, 16/16 robustness, v004 interpretation), versions v001-v007, deliverables, pending items and risks, update procedure | `models/victor/BITACORA.md` |
| Versions table row for v007 | `models/victor/README.md` |

Every number in the log is copied from `RESULTS.md` and this file; aggregates only. From now on each version appends a dated entry to section 9 of the log.

## v008 (branch `victor-v008`, 2026-11-30)

- Docs fix: jury weights (50/20/20/5/5) and pre-review rubric (20/25/20/20/15) confirmed against the official hackathon rules page; BITACORA section 1.4 and risks table updated.

## v009 (branch `victor-v009`, 2026-11-30)

- Goal: implement Millennium's announced rule change (Entregable 2: probability per installment) without touching Entregable 1.
- Rule (official, 2026-11-30): positive = paid with 7+ days late OR still unpaid at 2026-11-30 (cutoff + 29 days); contracts in
  arrears at the cutoff are excluded (>= 1 installment due <= 2026-10-25 not completed, `Refinanciada` included); recall@20% over the
  702 template rows (351 contracts x 2 installments); payments end 2026-11-01, GPS may use the extra week through 2026-11-08.
- Changes:
  - `eval/config.py`: `UNPAID_BY_DAYS=29`, `ARREARS_LAG_DAYS=7`, `GPS_EXTRA_DAYS=7`, `E2_REFINANCED_AS_UNPAID`.
  - `ingest/download_gps.py`: CLI (`--start/--end/--span-days/--template/--codes-file/--out/--data-dir`), defaults unchanged;
    `ingest/build_parquet.py`: `--raw/--out/--date-min/--date-max` (same schemas, skips the cuotas phase).
    Extra week downloaded only for the 351 template units (daily requests, 351 units x 8 days, all OK, no gaps).
  - `gps_daily.py`: separate extra-week cache and a combined cache (Sep-Oct + Nov 1-8); Entregable 1 never reads them.
  - `installment.py` (new): E2 labels, arrears rule, installment features (position in window, days to due, weekday, installment number,
    advance payments, GPS pre-due window, extra-week GPS), walk-forward backtest, final fit, template validation, RESULTS section.
  - `run_all --deliverable e1|e2|both` (default both); `final.py` also writes `predicciones_contrato.csv` (same bytes as `submission.csv`).
  - Tests `tests/test_victor_e2.py` (arrears rule, labels, no payment after as-of, no GPS beyond as-of + 7, pre-due window, template reproduction).
  - Runner notebook produces and validates both CSVs; the Kaggle dataset gets `parquet_nov/` and the installment template.
- Verification on real data: the arrears rule applied at 2026-11-01 reproduces exactly the 351 contracts of the template (147 excluded, 0 mismatches);
  Entregable 1 regenerated from the cached GPS table and from a rebuilt one is byte-identical to the official `submission.csv`.
- Backtest (3 test folds, 288 positives out of 2,138 observable installments, recall@20% pooled): (a) E1 score broadcast 0.715,
  (b) installment model payments only 0.733, (c) + GPS before the cutoff 0.743, (d) + extra GPS week 0.736.
  Paired steps: (b)-(a) +0.017 [-0.012, +0.036], (c)-(b) +0.010 [-0.025, +0.036], (d)-(c) -0.007 [-0.020, +0.031].
- Decision: model (c) `e2_pay_gps_lgbm` for Entregable 2 (best recall, ties within 1 pp would go to the simpler one). The extra GPS week does NOT help
  distinguishably from noise (recall -0.007, AUC +0.013); all four variants are statistically equivalent. Entregable 1 unchanged.
- Caveat: the two installments of a contract get the same score for 86% of contracts; the installment model gains come from the population
  (no-arrears) and label, not from separating installments inside a contract. The odometer delta of the first point of 2026-11-01 is skipped
  because the two GPS halves are aggregated separately (a few km at most).
- Caveat 2: `gps_daily` rebuilds differ in 1-3 of 30,378 unit-days by 1 km (DuckDB tie order in the window function); the E1 CSV is unaffected (verified).

## v010 (branch `victor-v010`, 2026-11-30)

- Team starter notebook updated for the rule change: loads `parquet_nov/` (GPS 1-8 Nov) and `plantilla_predicciones_cuota.csv`, reproduces the official arrears exclusion (147 excluded, 351 kept = template), example writer for `predicciones_cuota.csv`, outputs renamed to the official file names. Kaggle starter kernel version 4 ran COMPLETE.

## v011 (branch `victor-v011`, 2026-12-01)

**Goal.** Improve the per-installment model (Entregable 2) beyond v009 with leakage-safe experiments, each measured on the same
folds with the same metric and a paired cluster bootstrap against the v009 model. Time-boxed (deadline 2026-12-02 4:00 p.m. Lima).

**Protocol.**
- Folds: walk-forward on the E2 folds (train on earlier as-of folds; test 2026-10-04, 10-11, 10-18), 2,138 observable installments,
  288 positives; recall@20% pooled as micro-average of per-fold top-20% selections, counts shown. The reference reproduces v009 exactly
  (85/118, 81/111, 48/59; pooled 214/288 = 0.743, AUC 0.870).
- Conservative figure: folds 2026-10-04 and 10-11 only (229 positives, 1,526 installments). Reason (observability check, see below): fold
  2026-10-18 is right-censored for the second installment.
- Decision rule (set before running): adopt only if pooled recall@20% improves by at least +0.010 AND the conservative folds do not get
  worse AND the AUC does not drop; prefer improvements visible in 2 or more folds. Seed noise: every variant is run with three disjoint seed
  sets (A = the production seeds, B, C; feature selection seeds change too). CIs: paired percentile cluster bootstrap over contracts, 1000 draws (percentile
  intervals of small paired differences need not contain the point estimate).
- Everything learned (feature selection, ranker, two-stage models, tie-break direction) is fitted in the training folds only.
- Reproduce: `uv run python -m models.victor.experiments.run_v011` (about 10 minutes, writes to `$OUTPUT_DIR`; the new features live in
  `models/victor/inst_features.py`, leakage tests in `tests/test_victor_inst_features.py`).

**Experiments.**

| Id | What |
|---|---|
| X1 | Installment differentiation. `i2_` features (payments only, censored at the as-of date): days to due, age the oldest open installment would have at each due date, sibling installment already paid in advance, lag-conditional lateness (share of installments 7+ days late 1 and 2 steps after a late / not-late one, smoothed), streak at due, same-vs-opposite installment-number parity lateness, habitual payment weekday vs the due weekday, calendar payday proxy (X1b only). Two-stage formulation: P(1st late) from first-installment rows, P(2nd late \| 1st-late flag) from second-installment rows, mixed with P(1st late) |
| X2 | Rank-aware training: LightGBM LambdaRank with one query per training fold (also truncated at 30%), and positive class weights 2 and 3 |
| X3 | Blend with the E1 contract model score (rank average, weights 50/50, 75/25, 25/75; also with X1a) |
| X4 | Pre-due GPS per installment: last 3 observable days before the due date (strictly before due, at most as-of + 7): signal days, no-signal flag, km vs the driver's own 28-day level, worked-day share, drop flag, days not observed before due |
| X5 | Tie-breaking between the two installments of a contract: earlier first, later first, direction learned in training folds, earlier first only for high-risk contracts |

**Results (captured positives in the top 20% of installments).**

| Variant | 10-04 (/118) | 10-11 (/111) | 10-18 (/59, censored) | Pooled (/288) | Recall@20% | Δ pooled [95% CI] | AUC | Conservative (/229) | Δ cons. [95% CI] | AUC cons. | Pooled captured, seed sets A / B / C |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v009 reference `e2_pay_gps_lgbm` | 85 | 81 | 48 | 214 | 0.743 | ref. | 0.870 | 166 | ref. | 0.861 | 214 / 214 / 211 |
| X1a + `i2_` features (top-22 selection) | 82 | 79 | 48 | 209 | 0.726 | -0.017 [-0.027, +0.013] | 0.867 | 161 | -0.022 [-0.031, +0.016] | 0.860 | 209 / 213 / 213 |
| X1b X1a + calendar payday proxy | 84 | 81 | 48 | 213 | 0.740 | -0.003 [-0.015, +0.020] | 0.869 | 165 | -0.004 [-0.020, +0.018] | 0.862 | 213 / 212.5 / 210 |
| X1c X1a, no feature selection | 83 | 82 | 48 | 213 | 0.740 | -0.003 [-0.014, +0.022] | 0.875 | 165 | -0.004 [-0.022, +0.019] | 0.866 | 213 / 212 / 215 |
| X1d two-stage: P(1st late), then P(2nd late) given the 1st-late flag (base features) | 84 | 78 | 47 | 209 | 0.726 | -0.017 [-0.039, +0.014] | 0.864 | 162 | -0.017 [-0.044, +0.017] | 0.861 | 209 / 208 / 210 |
| X1e two-stage + `i2_` features | 82 | 78 | 49 | 209 | 0.726 | -0.017 [-0.044, +0.011] | 0.861 | 160 | -0.026 [-0.048, +0.012] | 0.857 | 209 / 208 / 207 |
| X2a LambdaRank (one query per fold) | 82 | 76 | 44 | 202 | 0.701 | -0.042 [-0.074, +0.012] | 0.850 | 158 | -0.035 [-0.070, +0.019] | 0.840 | 202 / 202 / 203 |
| X2b LambdaRank, truncation level 30% | 82 | 81 | 46 | 209 | 0.726 | -0.017 [-0.044, +0.014] | 0.853 | 163 | -0.013 [-0.042, +0.024] | 0.849 | 209 / 209 / 209 |
| X2c positives weight 2 | 86 | 80 | 48 | 214 | 0.743 | +0.000 [-0.017, +0.019] | 0.872 | 166 | +0.000 [-0.019, +0.021] | 0.864 | 214 / 214.5 / 210 |
| X2d positives weight 3 | 86 | 80 | 48 | 214 | 0.743 | +0.000 [-0.017, +0.023] | 0.873 | 166 | +0.000 [-0.018, +0.025] | 0.865 | 214 / 215 / 211 |
| X3a rank average with the E1 score (50/50) | 84.3 | 78 | 48 | 210.3 | 0.730 | -0.013 [-0.027, +0.019] | 0.864 | 162.3 | -0.016 [-0.031, +0.021] | 0.859 | 210.3 / 213.5 / 214 |
| X3b rank average (75 E2 / 25 E1) | 84 | 78 | 48 | 210 | 0.729 | -0.014 [-0.019, +0.014] | 0.867 | 162 | -0.017 [-0.022, +0.016] | 0.861 | 210 / 213 / 211 |
| X3c rank average (25 E2 / 75 E1) | 86 | 78 | 47 | 211 | 0.733 | -0.010 [-0.040, +0.020] | 0.860 | 164 | -0.009 [-0.039, +0.024] | 0.855 | 211 / 211 / 211 |
| X3d X1a + E1 rank average | 84 | 78 | 47 | 209 | 0.726 | -0.017 [-0.034, +0.016] | 0.862 | 162 | -0.017 [-0.033, +0.018] | 0.858 | 209 / 211.7 / 209 |
| X4a + pre-due GPS per installment | 84 | 81 | 47 | 212 | 0.736 | -0.007 [-0.024, +0.016] | 0.876 | 165 | -0.004 [-0.024, +0.021] | 0.863 | 212 / 212 / 210 |
| X4b X4a + X1a | 83 | 80 | 47 | 210 | 0.729 | -0.014 [-0.026, +0.017] | 0.875 | 163 | -0.013 [-0.024, +0.019] | 0.863 | 210 / 214 / 211 |
| X5a tie-break: earlier installment first | 85 | 81 | 48 | 214 | 0.743 | +0.000 [-0.003, +0.004] | 0.870 | 166 | +0.000 [-0.004, +0.004] | 0.861 | 214 / 214 / 211 |
| X5b tie-break: later installment first | 85 | 81 | 48 | 214 | 0.743 | +0.000 [-0.004, +0.003] | 0.870 | 166 | +0.000 [-0.004, +0.004] | 0.861 | 214 / 214 / 211 |
| X5c tie-break direction learned in training folds | 85 | 81 | 48 | 214 | 0.743 | +0.000 [-0.005, +0.003] | 0.870 | 166 | +0.000 [-0.005, +0.002] | 0.861 | 214 / 214 / 211 |
| X5d earlier first only for high-risk contracts | 85 | 81 | 48 | 214 | 0.743 | +0.000 [-0.003, +0.004] | 0.870 | 166 | +0.000 [-0.002, +0.005] | 0.861 | 214 / 214 / 211 |
| (a) E1 contract score broadcast (v009 variant a) | 84 | 77 | 45 | 206 | 0.715 | -0.028 [-0.052, +0.019] | 0.857 | 161 | -0.022 [-0.052, +0.024] | 0.848 | 206 / 206 / 206 |

**Findings.**
- **Nothing passes the rule.** The best pooled capture of any variant is 214 (X2c/X2d, X5), equal to the reference; no variant gains +0.010 (about 3 of 288) pooled
  or in the conservative folds, and none improves 2 folds. Mean over the three seed sets: reference 213.0 of 288; the best variant (X1c, X2d) 213.3.
  The reference itself moves between 211 and 214 with the seed set.
- **X1 (differentiation) fails because the label is almost the same for both installments, not because the features are weak.** Within a contract the first and
  second installment have the same base rate in the unbiased folds (13% to 17% each) and are strongly dependent: P(2nd late | 1st late) is 0.53 to 0.72 against
  0.05 to 0.09 otherwise (folds 09-20 to 10-11), so a contract-level score already carries what the position could add. The two-stage model uses that stickiness explicitly and still loses 5 captures (209/288).
  Without feature selection X1c keeps recall (213) and gains AUC (+0.005, CI [-0.001, +0.012]); that is a better overall ranking, not a better top 20%.
- **X2 rank-aware: worse or equal.** LambdaRank loses 12 captures (202) with a lower AUC (0.850); class weights 2/3 reproduce the reference (214) with AUC +0.002/+0.003.
- **X3 blend: worse.** 210 to 211 of 288 (CIs include 0); the E1 contract score alone captures 206.
- **X4 pre-due GPS: AUC up, recall not.** AUC 0.876 (+0.006, CI [-0.004, +0.019]) but 212 captures (-2). Consistent with v009's finding about GPS: there is overall signal, not at the boundary
  that decides the top 20%. The no-signal flag is almost constant (silent unit-days are rare).
- **X5 tie-breaking: no effect.** The diagnosis behind it (86% of contracts get the same score in both installments) is true (only 14.6% of backtest contracts have two distinct scores), but only
  2 rows are tied at the top-20% threshold in each fold, so any tie-break leaves 214/288 unchanged (CI [-0.005, +0.004]).
- **Observability check (right censoring).** In fold 2026-10-18 the second installments (due 2026-10-26 to 11-01) can only be labelled when they were already paid on time: of the
  247 second-installment rows observed, 0 are positive, while the first installment (due 10-19 to 10-25) is fully observable (59 positives out of 365). Fold 10-18 is therefore biased for
  second installments (it inflates pooled recall and AUC slightly). Restricting every fold to installments with due date + 7 days within the data (all of 10-04 and 10-11, first installments of 10-18) the
  reference gets recall 0.719 and AUC 0.867. The conservative figure for the reference model is **166/229 = 0.725 (AUC 0.861)**, E1 broadcast 161/229 = 0.703 (AUC 0.848). Folds 10-04 and 10-11 are trained on
  earlier folds only, so they are not affected by the bias.
- **Training-sample sensitivity (not backtestable).** The final E2 fit uses fold 10-18 as a training fold, so it includes those 247 survivor-only second-installment rows. Dropping them changes the final scores little
  (Spearman 0.985, top-20% overlap 96.5%, same mean score by installment position 0.163 vs 0.163; the model does not use the position feature). It cannot be validated by a backtest (fold 10-18 is never a training
  fold in a walk-forward), so it is NOT applied; it would be the first thing to change if more data arrive.

**Decision: no change adopted; v009's model stays** (`e2_pay_gps_lgbm`, 22 selected features, payments + installment features + GPS before the as-of date, 5 seeds). `run_all` is unchanged for the model, the official
`predicciones_cuota.csv` is NOT modified (checksum before/after identical) and `predicciones_contrato.csv` stays byte-identical to `submission.csv`.
`installment.results_markdown` now also reports the conservative folds and the censoring check (aggregates only).

## v012 (branch `victor-v012`, 2026-12-01)

**Goal.** Look for modelling techniques that the project had not tried, taken from public Kaggle notebooks (survival analysis, ordinal /
auxiliary targets, roll-rate chains, blends), and test them on both models with the v011 protocol. Time-boxed (deadline 2026-12-02 4:00 p.m. Lima).

**Kaggle search (honest summary).** 30 queries with the Kaggle CLI (relevance order, then sorted by votes), 953 unique notebooks, 9 pulled and read. Useful sources:
a LightGBM "Poisson trick" discrete-time hazard tutorial (16 votes), a time-series survival-analysis series (210), a late-invoice-payment notebook that classifies
and then regresses days late (25), Tweedie-objective notebooks (13 and 17), a survival-vs-ML churn benchmark (34; logistic regression wins there), a Bayesian survival
notebook (15), the AMEX transformer (571; discarded, ~500 contracts is too little for a network). There is **no** public notebook for roll rate / delinquency transition
matrices, conformal ranking, collections uplift or sequence target encoding; the roll-rate chain was implemented from the standard credit-risk concept, not from a notebook.
The ideas, URLs and the reasoning for our data shape live in the team's research notes (outside this repo).

**Protocol (same as v011).**
- Walk-forward on the E2 folds (train on earlier as-of folds; test 2026-10-04, 10-11, 10-18). Reference = v009 `e2_pay_gps_lgbm`, reproduced exactly
  (85/118, 81/111, 48/59; pooled 214/288 = 0.743, AUC 0.870; conservative 166/229 = 0.725, AUC 0.861).
- Decision basis: conservative folds 2026-10-04 and 10-11 (the 10-18 fold is right-censored for the second installment, see v011).
- **Decision rule (fixed before running).** Adopt for E2 only if (1) conservative recall@20% improves by at least +0.010 (3 of 229 captures), AND (2) pooled captures do not drop,
  AND (3) pooled and conservative AUC do not drop, AND (4) the conservative gain of at least +0.010 repeats in 2 of 3 seed sets (each against the reference of the same seed set).
  For E1: report only, unless the conservative gain is at least +0.02, in which case it would be proposed, not applied.
- Three disjoint seed sets (A = production seeds, B, C; feature-selection seeds change too). CIs: paired percentile cluster bootstrap over contracts, 1000 draws.
- Everything learned (selection, hazards, ordinal models, Markov population matrix, blend weights) uses information visible at the training as-of dates only.
- Reproduce: `uv run python -m models.victor.experiments.run_v012` (about 7 minutes) and `... run_v012_e1` (about 4 minutes), both write to `$OUTPUT_DIR`.
  Features/learners live in `models/victor/markov_features.py` and `models/victor/experiments/hazard.py`; leakage and correctness tests in `tests/test_victor_v012.py`.

**Experiments (E2).**

| Id | What |
|---|---|
| S1 | Discrete-time hazard of "days until paid": person-period rows (installment x day k = 0..6 at risk, target 1 only on the payment day) with the v009 selected features + `k`, weekday of the day, days from the as-of date; score `P(unpaid by day 7) = prod_k (1 - h_k)`. 160 and 400 trees (400 added because 160 under-fits the pooled rows), and 400 trees with the Markov features |
| S2 | Ordinal / auxiliary targets: 4-bucket softmax (on time, 1-3, 4-6, 7+) scored by `P(7+)` (S2a) or by expected representative lateness (S2b, buckets fixed at 0/2/5/9 days); Tweedie regression on days late capped at 14 (S2c); continuation-ratio chain `P(>=1) P(>=4 | >=1) P(>=7 | >=4)` (S2d) |
| S3 | Roll-rate Markov chain: 4 lateness states per installment, population transition matrix from every contract's history visible at the as-of date, each contract's own transitions shrunk toward it (3 pseudo-counts), chain rolled forward 1 or 2 installments from the last state. Standalone score (S3a), population-only chain, and `mk_*` features added to the LightGBM with and without in-fold selection (S3b, S3c) |
| S4 | Rank-average blends with the reference: + S1, + S2a, + S2c, 75/25 with S3a, equal mix of S1/S2a/S3a, and a weight learned by an inner walk-forward inside the training folds (grid 1/0.75/0.5/0.25 for the reference; metric = mean of recall@20% and AUC). The inner validation has only 1 to 3 folds, so weights were not tuned on the test folds |

**Results E2 (captured positives in the top 20% of installments).**

| Variant | 10-04 (/118) | 10-11 (/111) | 10-18 (/59, censored) | Pooled (/288) | Δ pooled [95% CI] | AUC | Conservative (/229) | Δ cons. [95% CI] | AUC cons. | Cons. captured, seed sets A / B / C |
|---|---|---|---|---|---|---|---|---|---|---|
| v009 reference `e2_pay_gps_lgbm` | 85 | 81 | 48 | 214 | ref. | 0.870 | 166 | ref. | 0.861 | 166 / 166 / 163 |
| S1a hazard, 160 trees | 83 | 78 | 47 | 208 | -0.021 [-0.047, +0.008] | 0.857 | 161 | -0.022 [-0.049, +0.015] | 0.852 | 161 / 161 / 161 |
| S1b hazard, 400 trees | 87 | 80 | 48 | 215 | +0.003 [-0.033, +0.027] | 0.863 | 167 | +0.004 [-0.037, +0.035] | 0.859 | 167 / 165 / 167 |
| S1c hazard 400 trees + Markov features | 84 | 80 | 48 | 212 | -0.007 [-0.031, +0.024] | 0.863 | 164 | -0.009 [-0.035, +0.030] | 0.859 | 164 / 166 / 160 |
| S2a softmax buckets, P(7+) | 85 | 80 | 48 | 213 | -0.003 [-0.014, +0.026] | 0.868 | 165 | -0.004 [-0.016, +0.033] | 0.861 | 165 / 166.5 / 163 |
| S2b softmax buckets, expected days | 81 | 79 | 46 | 206 | -0.028 [-0.049, +0.016] | 0.854 | 160 | -0.026 [-0.051, +0.027] | 0.849 | 160 / 158 / 159 |
| S2c Tweedie days late | 80 | 76 | 46 | 202 | -0.042 [-0.065, +0.006] | 0.857 | 156 | -0.044 [-0.071, +0.019] | 0.852 | 156 / 155 / 157 |
| S2d continuation ratios | 83 | 80 | 47 | 210 | -0.014 [-0.038, +0.029] | 0.868 | 163 | -0.013 [-0.035, +0.033] | 0.861 | 163 / 162 / 162 |
| S3a Markov chain alone | 67.3 | 68.9 | 27 | 163.2 | -0.176 [-0.228, -0.088] | 0.801 | 136.2 | -0.130 [-0.187, -0.049] | 0.817 | deterministic |
| S3 population-only chain | 59.7 | 59.9 | 22 | 141.6 | -0.252 [-0.320, -0.160] | 0.757 | 119.6 | -0.203 [-0.268, -0.116] | 0.785 | deterministic |
| S3b + `mk_*` features (top-22 selection) | 83 | 81 | 49 | 213 | -0.003 [-0.020, +0.022] | 0.867 | 164 | -0.009 [-0.026, +0.025] | 0.861 | 164 / 165 / 164 |
| S3c + `mk_*` features, no selection | 84 | 80 | 49 | 213 | -0.003 [-0.018, +0.024] | 0.874 | 164 | -0.009 [-0.024, +0.023] | 0.867 | 164 / 165 / 163 |
| S4a rank avg ref. + S1b | 85 | 80 | 49 | 214 | +0.000 [-0.022, +0.025] | 0.867 | 165 | -0.004 [-0.024, +0.028] | 0.863 | 165 / 166 / 163.5 |
| S4b rank avg ref. + S2a | 85 | 80 | 48 | 213 | -0.003 [-0.011, +0.019] | 0.867 | 165 | -0.004 [-0.011, +0.023] | 0.862 | 165 / 166 / 163 |
| S4c rank avg 75 ref. / 25 S3a | 81 | 78 | 46 | 205 | -0.031 [-0.053, +0.015] | 0.865 | 159 | -0.031 [-0.046, +0.024] | 0.865 | 159 / 161 / 162 |
| S4d rank avg ref. + S2c | 84 | 77 | 47 | 208 | -0.021 [-0.046, +0.013] | 0.864 | 161 | -0.022 [-0.048, +0.021] | 0.859 | 161 / 161 / 161 |
| S4e ref. + mean rank of S1b, S2a, S3a (50/50) | 83 | 79 | 47 | 209 | -0.017 [-0.036, +0.017] | 0.867 | 162 | -0.017 [-0.034, +0.023] | 0.865 | 162 / 162 / 163 |
| S4f learned blend weight | 85 | 81 | 48 | 214 | +0.000 [+0.000, +0.000] | 0.867 | 166 | +0.000 [+0.000, +0.000] | 0.862 | 166 / 166 / 163 |

**Findings.**
- **Nothing passes the rule, and nothing comes close.** The best conservative capture is S1b with 167 of 229 (+1 capture, +0.004); the rule needs +3 and it repeats in only
  1 of 3 seed sets (167 / 165 / 167 against 166 / 166 / 163). Its pooled AUC (0.863) and conservative AUC (0.859) are below the reference, so it would fail criterion (3) anyway.
  The reference moves between 163 and 166 with the seed set.
- **S1 hazard: equal at best.** With 160 trees the person-period model under-fits (161/229, -5); with 400 it reaches the reference level (167/229) but not its AUC. A plausible reason (hypothesis, not tested separately): the label
  is "unpaid at day 7", the hazard reconstructs it from 7 conditional days, and the extra information of the payment day is about lateness inside the first week, which does not move who is above the top-20% threshold.
- **S2 ordinal / expected lateness: worse or equal.** The softmax P(7+) is the same as the reference (165, AUC 0.861); every score that mixes in severity (expected days, Tweedie) loses 5 to 10 captures: contracts with long, mild delays are not the ones that turn positive.
- **S3 Markov chain: informative, not additive.** Alone it reaches 136/229 = 0.595 with AUC 0.817 from a handful of numbers (state of the last installment and its shrunk transitions); the population-only chain gets 0.522 (AUC 0.785), so shrinking toward the contract's own transitions adds +0.073 recall and +0.032 AUC.
  But the LightGBM already encodes the same information (`mk_*` features: 164/229, -2; AUC +0.006 only without in-fold selection, the same pattern as v011 X1c: better overall ranking, not better top 20%).
- **S4 blends and the learned weight.** Every blend with a fixed weight loses captures or ties (159 to 166). The learned weight picked the reference alone (weight 1.0) in all 9 fold x seed-set combinations: the inner validation scored the reference best (for example 0.772 vs 0.764-0.768 for the blends at fold 10-04, seed set A), so the blend collapses to the reference.
  (Deviation from the brief: the weight is learned by an inner walk-forward on 1 to 3 training folds, grid of 4 values, not by a richer stacker; with 2 to 4 training folds there is nothing more reliable to fit.)

**Results E1 (report only; conservative folds, 289 positives).** Reference = official `pay_lgbm` (172/289, AUC 0.880, reproduced exactly). Installment-level learners are trained on the window installments (`Refinanciada` and unobservable installments excluded from training) and aggregated to the contract as `1 - prod(1 - p_i)`; the control is the plain installment-level LightGBM with the same aggregation.

| Variant | 10-04 (/142) | 10-11 (/147) | Conservative (/289) | Recall@20% | Δ [95% CI] | AUC cons. | Cons. captured, seed sets A / B / C |
|---|---|---|---|---|---|---|---|
| E1 reference `pay_lgbm` | 83 | 89 | 172 | 0.595 | ref. | 0.880 | 172 / 172 / 172 |
| + `mk_*` Markov features | 84 | 88 | 172 | 0.595 | +0.000 [-0.013, +0.010] | 0.881 | 172 / 172 / 172 |
| Markov chain alone | 62 | 61 | 123 | 0.426 | -0.170 [-0.230, -0.104] | 0.827 | deterministic |
| control: installment-level binary LightGBM, aggregated | 83 | 88 | 171 | 0.592 | -0.003 [-0.017, +0.022] | 0.881 | 171 / 172 / 170 |
| S1 hazard, aggregated | 83 | 88 | 171 | 0.592 | -0.003 [-0.018, +0.015] | 0.880 | 171 / 170 / 169 |
| S2a softmax P(7+), aggregated | 81 | 88 | 169 | 0.585 | -0.010 [-0.023, +0.022] | 0.882 | 169 / 170 / 169 |
| S2c Tweedie, aggregated | 85 | 86 | 171 | 0.592 | -0.003 [-0.019, +0.013] | 0.879 | 171 / 169 / 170 |
| rank avg 75 ref. / 25 Markov | 84 | 89 | 173 | 0.599 | +0.003 [-0.012, +0.031] | 0.883 | 173 / 173 / 173 |
| rank avg ref. + S1 | 83 | 87.5 | 170.5 | 0.590 | -0.003 [-0.013, +0.011] | 0.883 | 170.5 / 169.5 / 169 |
| rank avg ref. + S2a | 81 | 88 | 169 | 0.585 | -0.010 [-0.018, +0.014] | 0.884 | 169 / 170 / 168.5 |

E1 stays on the plateau already described in v004: all variants are within 169 to 173 of 289; the best (+1 capture) is nowhere near the +0.02 needed even to propose a change.

**Decision: no change adopted.** Neither E2 (rule above) nor E1 (+0.02) is met. `run_all`, `final.py` and `eval/config.py` are unchanged; the official `predicciones_cuota.csv`
(checksum before/after identical) and `predicciones_contrato.csv` (byte-identical to `submission.csv`) are NOT modified, and no new submission was generated. `installment.results_markdown`
now also prints the v012 aggregates (E2 table and the E1 report-only table) when `v012_results.csv` / `v012_e1_results.csv` are present.

**Interpretation.** Four different formulations of the same label (binary, time-to-event, ordinal, Markov chain) converge to 164-167 of 229 on the conservative folds when they are well regularised, and to
156-160 when they chase severity. That is the signature of an information ceiling in about 1,500 training rows of payment history, not of a modelling gap: the techniques re-express the same lateness
history. The Markov chain is a useful, explainable stand-alone baseline (0.595 conservative recall for E2 from one state per installment) but adds nothing on top of the LightGBM.

## v013 (branch `victor-v013`, 2026-12-01)

**Goal.** Prepare the team for the Q&A of the final (2 minutes after a 4-minute pitch) and make the business impact tangible without inventing numbers. Docs and UI only:
the pipeline, `eval/config.py`, `RESULTS.md` and the official CSVs are untouched.

| Piece | Where |
|---|---|
| A. Jury Q&A guide in Spanish: 44 likely questions in 12 groups, each with a spoken short answer, the evidence (exact number, source file/section, version/PR) and an optional follow-up; the 5 figures everybody must know, a 30-second closing answer and a table of claims we cannot back | `models/victor/PREGUNTAS_JURADO.md` |
| B. Streamlit page 10 "Impacto en cobranza": weekly contracts to manage (default 498), contact capacity (10-30%, default 20%), expected delinquencies reached per cut-off for the model, the payment rule and random, extra reached vs the rule, contacts needed to reach X% of delinquencies, precision (alerts that were real), and a money panel that shows S/ only when the user enters the assumptions (cost per contact, % of reached delinquencies prevented, cost of a 7+ delinquency), with the formulas visible and a break-even that assumes no effect | `app/impact.py` (logic), `app/pages_v013.py` (page), `app/charts_playbook.py` (curve), `app/app.py` |

**Numbers used (all from `RESULTS.md`).** Conservative top-20% capture, folds 2026-10-04 and 10-11: model 172/289 = 0.595, payment rule 116/289 = 0.401, random 0.200; base rate 289/996 = 0.290.
Other capacities (10, 15, 25, 30%) use the pooled 3-fold points of the stress test (`top_*` scenarios, 415 delinquencies: model 136, 198, 300, 330; rule 60, 109, 213, 263), which are secondary because the 10-18 fold is optimistic;
the curve is linearly interpolated between real points (flagged on the page) and nothing is extrapolated above 30% of contracts. Entregable 2 mode: 166/229 = 0.725 vs 161/229 = 0.703 at 20% only (conservative folds, 1,526 installments).
At the defaults (498 contracts, 20%): 100 contacts, 86.0 delinquencies reached vs 58.0 for the rule and 28.9 at random, precision 0.86 vs 0.58 vs 0.29 (`tests/test_victor_impact.py` checks these against the RESULTS tables).

**Evidence discipline.** The effect of a contact on delinquency is NOT measured (no contact log) and no comparable publishes it: the "% prevented" input defaults to 0 and is labelled "supuesto a validar en piloto";
with 0 or empty inputs no S/ figure is shown. Page 9 (pilot card) is the way to measure it. Tests: formulas by hand, break-even gives net 0, no NaN/inf over the input grid, numbers match the RESULTS tables, partial assumptions show only what they support.
`tests/test_victor_playbook.py` page-count check updated from 9 to 10 pages.

**Decision.** Adopted (docs/UI only). Official `predicciones_contrato.csv` (md5 `64ffbe4efa0043670307b6a700302412`) and `predicciones_cuota.csv` (md5 `b8cab98c4e59900f4f2e876c89a005df`) unchanged.

## v014 (branch `victor-v014`, 2026-12-01)

- Docs: BITACORA versions table statuses updated (v009, v011, v012, v013 integrated) and a log of the independent fresh-context reviews run before each merge.

## v015 (branch `victor-v015`, 2026-12-01)

**Question.** Millennium has not yet said whether the E1 Recall@20% counts every contract that goes 7+ days late on
the installments due 2-15 Nov (including contracts already in arrears at 1 Nov) or only NEW delinquencies (the web
text says "cuántos de los nuevos atrasos reales quedaron dentro"). Would an E1 model optimised for NEW delinquencies
rank better under a "new only" evaluation, without hurting the "all" evaluation too much? Experiment only: the
official `predicciones_contrato.csv` (md5 `64ffbe4efa0043670307b6a700302412`) is unchanged and `final.py` is untouched.

**Evaluation variants** (walk-forward, folds 2026-10-04 / 10-11 / 10-18, conservative = first two; `experiments/new_delinq.py`).
"In arrears at the as-of date" is the official E2 definition (`installment.arrears_contracts`: at least one installment due
on or before as_of - 7 days not completed by as_of, `Refinanciada` included). Arrears contracts per fold: 109 / 124 / 111 of 498 / 498 / 404 (positive rate 57-61% vs 20-21% for the rest).
- **ALL**: the current E1 label over every contract (as today).
- **NEW_A**: positive = ALL positive AND not in arrears at as_of. Arrears contracts stay in the ranked list and count as negatives, so they can occupy top-20% slots (mimics a "new only" evaluation on the full 492 list).
- **NEW_B**: arrears contracts removed from the list and from the metric (closest to the E2 population).

**Models** (E1 payment features unchanged, censored at as_of, in-fold top-14 selection, 5-seed LightGBM; `experiments/run_v015.py`).
M0 = shipped model (reproduces 83/89/80 per fold). M1a = trained on the NEW label with arrears rows as negatives; M1b = same with arrears rows dropped from training.
M2 = M0 plus a rank penalty on arrears contracts (score = percentile rank of M0 minus delta x in_arrears): strict (delta = 2, arrears always below the rest), soft (fixed 0.2), learned (delta from a grid, maximising NEW_A recall on inner out-of-fold scores) and hedge (largest grid delta whose inner out-of-fold ALL recall loss is at most 2 pp, the repo's "not clearly worse" bound).
M3 = rank blend of M0 and M1 (variant and weight learned on inner out-of-fold scores). M4 = M3 + learned penalty (extra).
Everything learned uses the training folds only, through an inner walk-forward (train on folds before j, score fold j); for the first test fold that is a single inner fold.
CIs: paired cluster bootstrap vs M0 (1000 draws, seed set A); last column shows the captured count under three disjoint seed sets.

**Results, conservative folds (10-04, 10-11): ALL**

| Model | Captured / positives | recall@20% | Δ recall vs M0 [95% CI] | precision@20% | AUC | Δ AUC vs M0 [95% CI] | Captured, seed sets A / B / C |
|---|---|---|---|---|---|---|---|
| M0 shipped (ALL label) | 172/289 | 0.595 | ref. | 0.860 | 0.880 | ref. | 172 / 172 / 172 |
| M1a NEW label, arrears as negatives | 114/289 | 0.394 | -0.201 [-0.287, -0.121] | 0.570 | 0.539 | -0.340 [-0.410, -0.279] | 114 / 114 / 114 |
| M1b NEW label, arrears dropped | 172/289 | 0.595 | +0.000 [-0.014, +0.015] | 0.860 | 0.879 | -0.001 [-0.005, +0.004] | 172 / 171 / 171 |
| M2 strict penalty on M0 | 110/289 | 0.381 | -0.215 [-0.303, -0.133] | 0.550 | 0.522 | -0.358 [-0.432, -0.290] | 110 / 111 / 110 |
| M2 soft penalty (0.2) on M0 | 153/289 | 0.529 | -0.066 [-0.101, -0.020] | 0.765 | 0.860 | -0.020 [-0.032, -0.009] | 153 / 154 / 153 |
| M2 learned penalty on M0 (NEW_A objective) | 110/289 | 0.381 | -0.215 [-0.303, -0.133] | 0.550 | 0.522 | -0.358 [-0.432, -0.290] | 110 / 111 / 110 |
| M2 hedge penalty on M0 (ALL loss <= 2 pp) | 170/289 | 0.588 | -0.007 [-0.044, +0.017] | 0.850 | 0.874 | -0.006 [-0.014, +0.001] | 170 / 167 / 169 |
| M3 learned rank blend M0+M1 | 114/289 | 0.394 | -0.201 [-0.287, -0.121] | 0.570 | 0.540 | -0.340 [-0.409, -0.277] | 114 / 114 / 114 |
| M4 blend + learned penalty | 110/289 | 0.381 | -0.215 [-0.302, -0.135] | 0.550 | 0.507 | -0.373 [-0.449, -0.304] | 110 / 111 / 111 |

**NEW_A, conservative folds (10-04, 10-11)**

| Model | Captured / positives | recall@20% | Δ recall vs M0 [95% CI] | precision@20% | AUC | Δ AUC vs M0 [95% CI] | Captured, seed sets A / B / C |
|---|---|---|---|---|---|---|---|
| M0 shipped (ALL label) | 60/156 | 0.385 | ref. | 0.300 | 0.708 | ref. | 60 / 60 / 60 |
| M1a NEW label, arrears as negatives | 110/156 | 0.705 | +0.321 [+0.217, +0.432] | 0.550 | 0.862 | +0.155 [+0.125, +0.186] | 110 / 110 / 110 |
| M1b NEW label, arrears dropped | 62/156 | 0.397 | +0.013 [-0.015, +0.036] | 0.310 | 0.707 | -0.001 [-0.006, +0.006] | 62 / 61 / 61 |
| M2 strict penalty on M0 | 110/156 | 0.705 | +0.321 [+0.215, +0.436] | 0.550 | 0.881 | +0.173 [+0.143, +0.207] | 110 / 111 / 110 |
| M2 soft penalty (0.2) on M0 | 91/156 | 0.583 | +0.199 [+0.114, +0.306] | 0.455 | 0.797 | +0.089 [+0.073, +0.109] | 91 / 91 / 92 |
| M2 learned penalty on M0 (NEW_A objective) | 110/156 | 0.705 | +0.321 [+0.215, +0.436] | 0.550 | 0.881 | +0.173 [+0.143, +0.207] | 110 / 111 / 110 |
| M2 hedge penalty on M0 (ALL loss <= 2 pp) | 83/156 | 0.532 | +0.147 [+0.071, +0.213] | 0.415 | 0.767 | +0.059 [+0.048, +0.072] | 83 / 87 / 83 |
| M3 learned rank blend M0+M1 | 110/156 | 0.705 | +0.321 [+0.217, +0.432] | 0.550 | 0.867 | +0.159 [+0.129, +0.191] | 110 / 110 / 110 |
| M4 blend + learned penalty | 110/156 | 0.705 | +0.321 [+0.213, +0.434] | 0.550 | 0.877 | +0.169 [+0.137, +0.204] | 110 / 111 / 111 |

**NEW_B, conservative folds (10-04, 10-11)**

| Model | Captured / positives | recall@20% | Δ recall vs M0 [95% CI] | precision@20% | AUC | Δ AUC vs M0 [95% CI] | Captured, seed sets A / B / C |
|---|---|---|---|---|---|---|---|
| M0 shipped (ALL label) | 99/156 | 0.635 | ref. | 0.647 | 0.830 | ref. | 99 / 98 / 100 |
| M1a NEW label, arrears as negatives | 99/156 | 0.635 | +0.000 [-0.026, +0.026] | 0.647 | 0.823 | -0.007 [-0.014, -0.001] | 99 / 99 / 98 |
| M1b NEW label, arrears dropped | 99/156 | 0.635 | +0.000 [-0.025, +0.021] | 0.647 | 0.831 | +0.001 [-0.007, +0.008] | 99 / 99 / 99 |
| M2 strict penalty on M0 | 99/156 | 0.635 | +0.000 [+0.000, +0.000] | 0.647 | 0.835 | +0.005 [-0.003, +0.012] | 99 / 98 / 100 |
| M2 soft penalty (0.2) on M0 | 99/156 | 0.635 | +0.000 [+0.000, +0.000] | 0.647 | 0.835 | +0.005 [-0.003, +0.012] | 99 / 98 / 100 |
| M2 learned penalty on M0 (NEW_A objective) | 99/156 | 0.635 | +0.000 [+0.000, +0.000] | 0.647 | 0.835 | +0.005 [-0.003, +0.012] | 99 / 98 / 100 |
| M2 hedge penalty on M0 (ALL loss <= 2 pp) | 99/156 | 0.635 | +0.000 [+0.000, +0.000] | 0.647 | 0.835 | +0.005 [-0.003, +0.012] | 99 / 98 / 100 |
| M3 learned rank blend M0+M1 | 99/156 | 0.635 | +0.000 [-0.026, +0.026] | 0.647 | 0.827 | -0.003 [-0.014, +0.009] | 99 / 99 / 98 |
| M4 blend + learned penalty | 99/156 | 0.635 | +0.000 [-0.021, +0.013] | 0.647 | 0.830 | -0.000 [-0.011, +0.012] | 99 / 97 / 99 |



Same comparison over the three folds (fold 10-18 is right-censored, report only):
**ALL, all three folds**

|---|---|---|---|---|---|---|---|
| M0 shipped (ALL label) | 252/415 | 0.607 | ref. | 0.897 | 0.904 | ref. | 252 / 253 / 252 |
| M2 strict penalty on M0 | 160/415 | 0.386 | -0.222 [-0.318, -0.145] | 0.569 | 0.518 | -0.386 [-0.459, -0.322] | 160 / 161 / 160 |
| M2 hedge penalty on M0 (ALL loss <= 2 pp) | 247/415 | 0.595 | -0.012 [-0.048, +0.007] | 0.879 | 0.892 | -0.011 [-0.020, -0.004] | 247 / 244 / 246 |

**NEW_A, all three folds**

|---|---|---|---|---|---|---|---|
| M0 shipped (ALL label) | 85/214 | 0.397 | ref. | 0.302 | 0.728 | ref. | 85 / 85 / 85 |
| M2 strict penalty on M0 | 160/214 | 0.748 | +0.350 [+0.246, +0.456] | 0.569 | 0.898 | +0.170 [+0.140, +0.203] | 160 / 161 / 160 |
| M2 hedge penalty on M0 (ALL loss <= 2 pp) | 122/214 | 0.570 | +0.173 [+0.097, +0.242] | 0.434 | 0.789 | +0.061 [+0.049, +0.075] | 122 / 126 / 122 |

**NEW_B, all three folds**

|---|---|---|---|---|---|---|---|
| M0 shipped (ALL label) | 143/214 | 0.668 | ref. | 0.675 | 0.856 | ref. | 143 / 142 / 144 |
| M2 strict penalty on M0 | 143/214 | 0.668 | +0.000 [+0.000, +0.000] | 0.675 | 0.856 | +0.000 [-0.008, +0.009] | 143 / 142 / 144 |
| M2 hedge penalty on M0 (ALL loss <= 2 pp) | 143/214 | 0.668 | +0.000 [+0.000, +0.000] | 0.675 | 0.856 | +0.000 [-0.008, +0.009] | 143 / 142 / 144 |


**Frontier: M0 with a fixed arrears penalty** (post-hoc diagnostic, mean over the 3 seed sets; not used to select anything except that the hedge tolerance of 2 pp was set after seeing it).
| Penalty δ | ALL cons (/289) | ALL recall | NEW_A cons (/156) | NEW_A recall | ALL 3 folds (/415) | NEW_A 3 folds (/214) |
|---|---|---|---|---|---|---|
| 0 | 172.0 | 0.595 | 60.0 | 0.385 | 252.3 | 85.0 |
| 0.02 | 172.3 | 0.596 | 62.3 | 0.400 | 253.3 | 89.0 |
| 0.05 | 173.7 | 0.601 | 68.0 | 0.436 | 254.0 | 97.0 |
| 0.1 | 170.7 | 0.591 | 78.3 | 0.502 | 250.0 | 113.7 |
| 0.15 | 167.7 | 0.580 | 87.3 | 0.560 | 244.7 | 126.3 |
| 0.2 | 153.3 | 0.531 | 91.3 | 0.585 | 225.0 | 132.3 |
| 0.25 | 142.2 | 0.492 | 99.7 | 0.639 | 208.9 | 143.4 |
| 0.3 | 132.5 | 0.459 | 108.0 | 0.692 | 194.9 | 153.3 |
| 0.4 | 110.3 | 0.382 | 110.3 | 0.707 | 161.0 | 160.3 |
| 2 | 110.3 | 0.382 | 110.3 | 0.707 | 160.3 | 160.3 |

**Findings.**
- **The whole effect is where the arrears contracts go.** At the cutoff 141 of the 492 contracts are in arrears and 65 of the 99 slots of the official top 20% are arrears contracts; in the backtest M0 puts 59 / 66 / 56 arrears contracts in its top-20% slots. Under NEW_A those slots count as misses (M0: 60/156 = 0.385 conservative); under ALL they are the best slots (57-61% of arrears contracts are positives).
- **Training on the NEW label is not a different ranking, it is the penalty learned implicitly.** M1a (arrears as negatives) gets 110/156 on NEW_A like the strict penalty, but its ALL recall collapses to 114/289 (AUC 0.54) and its non-arrears ordering is worse (NEW_A AUC 0.862 vs 0.881 for strict). M1b (arrears dropped) is statistically M0 (+2 captures on NEW_A, CI includes 0): without arrears labels the model still scores arrears contracts high by extrapolation. The learned blend M3 picks M1a with weight 1.0 in every fold, and M4 and the learned penalty pick the strict penalty in every fold: the learners converge to "arrears last".
- **Under NEW_B nothing changes**: every M2 variant has the same ordering of the non-arrears contracts as M0 (99/156, identical), M1 and M3 are within +-1 capture (AUC slightly lower). There is no model improvement hiding there, only a population change.
- **Trade-off (conservative folds).** Strict: NEW_A 110/156 (+0.321, CI [+0.215, +0.436]) vs ALL 110/289 (-0.215, CI [-0.303, -0.133]): it gains 50 captures under one answer and loses 62 under the other. Hedge: NEW_A 83/156 (+0.147, CI [+0.071, +0.213]) vs ALL 170/289 (-0.007, CI [-0.044, +0.017], i.e. inside seed noise: 167-170 across seed sets); over three folds ALL -0.012 [-0.048, +0.007]. The frontier is flat up to delta 0.05 and then trades roughly 1 ALL capture for 3 NEW_A captures until delta 0.15.
- **Break-even.** Strict beats hedge in expectation only if the probability of a NEW_A-style evaluation exceeds about 55% (gain +0.174 vs loss -0.208 in recall terms); below that the hedge dominates, and it is the only candidate that does not lose significantly under ALL.
- NEW_A positives at the 3 folds: 214 of 415 ALL positives (the 201 in arrears cannot be new).

**Candidate files** (template format, 492 rows, `codigo_cliente, fecha_corte, probabilidad`, validated with `final.validate_submission` and re-read from disk; written to `$OUTPUT_DIR/exp_v015/`, never committed; fitted on all observable folds, seed set A):

| File | Model | Spearman vs official | Top-20% overlap vs official (99 slots) | Arrears contracts in its top 20% |
|---|---|---|---|---|
| `predicciones_contrato_v015_nuevos_estricto.csv` | M2 strict (M0 probabilities for non-arrears contracts; arrears contracts scaled below all of them) | 0.177 | 0.343 (34 of 99) | 0 of 99 |
| `predicciones_contrato_v015_cobertura.csv` | M2 hedge (delta 0.15 chosen on the training folds; rank score scaled to [0, 1], not a calibrated probability) | 0.975 | 0.768 (76 of 99) | 42 of 99 |
| official `predicciones_contrato.csv` | M0 | 1 | 1 | 65 of 99 |

**Recommendation by Millennium's answer.**
1. **"All delinquencies" (arrears included):** submit the official file. Any penalty loses (strict -0.215, hedge -0.007 within noise but with no upside).
2. **"New delinquencies only", evaluated on the full list (NEW_A-like, arrears contracts stay in the 492):** submit `..._nuevos_estricto.csv`: expected conservative recall 0.705 (110/156) vs 0.385 (60/156) for the official file.
3. **"New delinquencies only", arrears contracts out of the list (NEW_B-like, the E2 population):** keep the official file; every variant ranks the non-arrears contracts the same way (99/156 for all M2 variants).
4. **No answer before the deadline:** submit `..._cobertura.csv` unless the team believes NEW_A is more likely than about 55%; it keeps ALL within noise of the official model (170 vs 172 of 289) and gains +0.147 under NEW_A. Under NEW_B it is identical to the official ranking.

**Caveats.** 3 test folds, 156-289 positives: the CIs are wide for anything below about 3 pp. Arrears is defined with the E2 rule (lag 7 days); if Millennium defines "new" differently (for example, no late open installment at all, or measured per installment) the numbers move. The strict result depends on 141 arrears contracts at the cutoff vs 109-124 in the folds. The training folds include the right-censored 10-18 fold, as in the shipped pipeline. Penalty values and the hedge tolerance were not tuned on the test folds, but the frontier was inspected before fixing the 2 pp tolerance.

**Code changes.** `experiments/new_delinq.py` (arrears flag, NEW label, evaluation frames), `experiments/run_v015.py` (walk-forward, learned parameters, bootstrap, frontier, candidate files), `tests/test_victor_v015.py` (7 tests: arrears boundary and late completion, flag invariant to every fact after as_of, NEW label only drops arrears positives, arrears that start inside the window do not flip a NEW positive, evaluation variants, penalty and blend primitives, `score_models` invariant to scrambled post-as_of facts). No change to `labels.py`, `final.py` or any shipped behavior.
Reproduce: `uv run python -m models.victor.experiments.run_v015` (about 2 minutes) and `write_candidates` for the files.

**Decision.** Experiment adopted as a candidate pair only. The official file stays until Millennium answers; the files above are ready under each possible answer. Nothing was promoted to official.
