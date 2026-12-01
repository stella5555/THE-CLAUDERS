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
