"""Aggregate backtest results shown in the "Hallazgos" section.

Copied from ``models/victor/RESULTS.md`` (aggregates only: no client codes, no rows). A test
(`tests/test_victor_app.py`) checks that every number below still appears in RESULTS.md, so the
page cannot silently drift from the report.
"""
from __future__ import annotations

import pandas as pd

# Pooled walk-forward backtest (3 test cutoffs), all delinquencies:
# (model, captured, positives, recall@20%, CI low, CI high, AUC)
POOLED = [
    ("Regla de pagos (eval/README)", 162, 415, 0.390, 0.327, 0.448, 0.814),
    ("Pagos, regresión logística", 251, 415, 0.605, 0.547, 0.669, 0.902),
    ("Pagos, LightGBM (entregado)", 252, 415, 0.607, 0.547, 0.672, 0.904),
    ("Solo GPS, regresión logística", 111, 415, 0.267, 0.225, 0.314, 0.633),
    ("Solo GPS, LightGBM", 140, 415, 0.337, 0.296, 0.386, 0.682),
    ("Pagos + GPS (cambio/cobertura), LightGBM", 251, 415, 0.605, 0.547, 0.669, 0.905),
    ("Pagos + GPS, regresión logística", 257, 415, 0.619, 0.547, 0.680, 0.906),
    ("Pagos + GPS, LightGBM", 252, 415, 0.607, 0.548, 0.674, 0.910),
]

# recall@top20%: shipped model vs team payment baseline, per test cutoff ("all delinquencies")
BY_FOLD = [
    ("2026-10-04", 0.585, 0.415, 0.878, 0.816),
    ("2026-10-11", 0.605, 0.388, 0.886, 0.799),
    ("2026-10-18", 0.635, 0.365, 0.951, 0.827),
    ("pooled", 0.607, 0.390, 0.904, 0.814),
]

# Bonus finding: P(next installment reaches 7+ days late | previous installment lateness)
STICKY = [
    ("A tiempo", 3.9),
    ("1-3 días", 7.3),
    ("4-6 días", 29.1),
    ("7+ días", 68.3),
]

RECALL_CEILING = 0.68          # recall@20% cannot exceed ~0.68 with a ~30% base rate
RANDOM_RECALL = 0.200

# Hypothesis: "GPS usage drops BEFORE the delay"
HYPOTHESIS = {
    "verdict": "Parcialmente respaldada, sin valor predictivo incremental",
    "usage_gap_week_before_pp": -11,
    "usage_gap_week_before_ci": (-22.1, 2.2),
    "usage_gap_due_week_pp": -16,
    "usage_gap_due_week_ci": (-32.2, -1.8),
    "univariate_auc_km_change": 0.474,
    "delta_recall_adding_gps": 0.000,
    "delta_recall_ci": (-0.008, 0.012),
    "delta_auc_adding_gps": 0.006,
    "gps_only_recall": 0.337,
    "gps_only_auc": 0.682,
}

NUMBERS_IN_RESULTS = [
    "0.607 (252/415)", "0.390 (162/415)", "0.904", "0.814", "3.9%", "7.3%", "29.1%", "68.3%",
    "0.474", "0.337", "0.682", "-0.008, 0.012",
]


def pooled_frame() -> pd.DataFrame:
    df = pd.DataFrame(POOLED, columns=["Modelo", "Capturados", "Positivos", "recall@20%", "IC inf", "IC sup", "AUC"])
    df["Capturados / positivos"] = df["Capturados"].astype(str) + " / " + df["Positivos"].astype(str)
    return df


def fold_frame() -> pd.DataFrame:
    return pd.DataFrame(BY_FOLD, columns=["Corte", "recall@20% modelo", "recall@20% regla de pagos",
                                          "AUC modelo", "AUC regla de pagos"])
