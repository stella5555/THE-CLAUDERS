# Victor app versions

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
