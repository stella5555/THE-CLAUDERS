"""v015: "new delinquencies only" label and evaluation variants for Entregable 1.

Open question to Millennium: does E1 Recall@20% count every contract that goes 7+ days late on the
installments due in the window (including contracts already in arrears at the cutoff) or only NEW
delinquencies? This module defines the variants without touching the shipped pipeline.

* ``ALL``    the current E1 label over all contracts (unchanged, ``labels.contract_labels``).
* ``NEW_A``  positive = ``ALL`` positive AND not in arrears at the as-of date; contracts in arrears stay
             in the ranked list and count as negatives (they can occupy top-20% slots).
* ``NEW_B``  contracts in arrears at the as-of date are removed from the list and from the metric.

"In arrears at the as-of date" is the official Entregable 2 definition (``installment.arrears_contracts``):
at least one installment due on or before ``as_of - ARREARS_LAG_DAYS`` not completed by ``as_of``
(a ``Refinanciada`` installment is never completed, so it counts). It reads only facts known at ``as_of``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import installment as inst

KEY = "client_code"
VARIANTS = ("ALL", "NEW_A", "NEW_B")


def arrears_flags(cuotas: pd.DataFrame, as_of, clients) -> np.ndarray:
    """Boolean array aligned with ``clients``: True when the contract is in arrears at ``as_of``."""
    arrears = inst.arrears_contracts(cuotas, as_of)
    return np.fromiter((c in arrears for c in clients), dtype=bool, count=len(clients))


def new_delinquency_labels(y: np.ndarray, arrears: np.ndarray) -> np.ndarray:
    """NEW-style 0/1 label: a delinquency counts only if the contract was not already in arrears."""
    y = np.asarray(y).astype(int)
    arrears = np.asarray(arrears).astype(bool)
    return np.where(arrears, 0, y)


def evaluation_frame(preds: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Return ``preds`` re-labelled for an evaluation variant (columns: ``y`` and ``arrears`` required).

    The result keeps the layout expected by ``backtest.metrics_table`` / ``backtest.bootstrap`` with
    ``had_open_delay`` forced to False so they use every row they are given.
    """
    if variant not in VARIANTS:
        raise ValueError(variant)
    df = preds.copy()
    if variant == "NEW_A":
        df["y"] = new_delinquency_labels(df["y"].to_numpy(), df["arrears"].to_numpy())
    elif variant == "NEW_B":
        df = df[~df["arrears"].astype(bool)].copy()
    df["had_open_delay"] = False
    return df.reset_index(drop=True)
