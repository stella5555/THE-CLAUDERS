# Victor app versions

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
