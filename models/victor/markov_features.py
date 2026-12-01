"""Roll-rate / Markov features for Entregable 2 (v012, experiment S3, see ``VERSIONS.md``).

Each installment is put in one of four lateness states (on time, 1-3, 4-6, 7+ days late). The population
transition matrix between consecutive installments is estimated on every contract's history visible at the
as-of date; each contract's own transitions are shrunk toward it (empirical Bayes, ``KAPPA`` pseudo-counts);
the chain is then rolled forward ``steps`` installments from the last known state.

Visibility rules (enforced here and by ``tests/test_victor_v012.py``): everything comes from
``features.censor_history`` (an installment is paid only if ``completed_date <= as_of``; open ones only
contribute their age at ``as_of``). A transition is counted only when BOTH installments have a final state
(paid by ``as_of`` or open for at least ``DELAY_DAYS`` days). Nothing dated after ``as_of`` is read.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from eval import config

from . import features

KEY = "client_code"
MK_PREFIX = "mk_"
N_STATES = 4
KAPPA = 3.0          # pseudo-observations that pull a contract's row toward the population row
POP_PRIOR = 0.5      # add-0.5 smoothing of the population counts
BINS = (1.0, 4.0, float(config.DELAY_DAYS))


def lateness_state(dpd: float) -> int:
    """0 on time or early, 1 = 1-3 days, 2 = 4-6 days, 3 = ``DELAY_DAYS`` or more (NaN -> -1)."""
    if dpd != dpd:
        return -1
    return int(np.searchsorted(BINS, dpd, side="right"))


def _chain(g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """States and 'final' flags of one contract's visible history, ordered by due date."""
    dpd = g["dpd"].to_numpy(dtype=float)
    final = (g["paid"].to_numpy() | (g["age"].to_numpy(dtype=float) >= config.DELAY_DAYS)) & ~np.isnan(dpd)
    return np.array([lateness_state(v) for v in dpd]), final


def _transitions(states: np.ndarray, final: np.ndarray) -> np.ndarray:
    t = np.zeros((N_STATES, N_STATES))
    for a, b, fa, fb in zip(states[:-1], states[1:], final[:-1], final[1:]):
        if fa and fb and a >= 0 and b >= 0:
            t[a, b] += 1.0
    return t


def population_matrix(chains: dict) -> np.ndarray:
    """Row-stochastic matrix from the pooled counts of all chains (add-``POP_PRIOR`` smoothing)."""
    t = np.full((N_STATES, N_STATES), POP_PRIOR)
    for states, final in chains.values():
        t += _transitions(states, final)
    return t / t.sum(axis=1, keepdims=True)


def contract_matrix(own: np.ndarray, pop: np.ndarray, kappa: float = KAPPA) -> np.ndarray:
    """Own counts shrunk toward the population row: (n_own + kappa * pop) / (sum_own + kappa)."""
    return (own + kappa * pop) / (own.sum(axis=1, keepdims=True) + kappa)


def build_mk_features(as_of, cuotas: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """One row per window installment in ``rows`` (columns: client_code, installment_no). Index =
    (client_code, installment_no). The population matrix uses ALL contracts in ``cuotas`` as seen at ``as_of``."""
    a = pd.Timestamp(as_of).normalize()
    hist = features.censor_history(cuotas, a)
    chains, last_no = {}, {}
    for client, g in hist.groupby(KEY, sort=False):
        g = g.sort_values("due_date")
        chains[client] = _chain(g)
        last_no[client] = int(g["installment_no"].iloc[-1])
    pop = population_matrix(chains)
    r = rows.reset_index(drop=True)
    out = []
    for client, no in zip(r[KEY], r["installment_no"]):
        f: dict[str, float] = {}
        ch = chains.get(client)
        if ch is not None and len(ch[0]) and ch[0][-1] >= 0:
            states, final = ch
            s0 = int(states[-1])
            steps = max(int(no) - last_no[client], 1)
            own = _transitions(states, final)
            m = contract_matrix(own, pop)
            mp = np.linalg.matrix_power(m, steps)
            pp = np.linalg.matrix_power(pop, steps)
            f[f"{MK_PREFIX}s0"] = float(s0)
            f[f"{MK_PREFIX}steps"] = float(steps)
            f[f"{MK_PREFIX}p7"] = float(mp[s0, N_STATES - 1])
            f[f"{MK_PREFIX}p_late"] = float(1.0 - mp[s0, 0])
            f[f"{MK_PREFIX}exp_state"] = float(mp[s0] @ np.arange(N_STATES))
            f[f"{MK_PREFIX}pop_p7"] = float(pp[s0, N_STATES - 1])
            f[f"{MK_PREFIX}p7_minus_pop"] = f[f"{MK_PREFIX}p7"] - f[f"{MK_PREFIX}pop_p7"]
            f[f"{MK_PREFIX}n_trans"] = float(own.sum())
            f[f"{MK_PREFIX}stay"] = float(m[s0, s0])
        out.append(f)
    df = pd.DataFrame(out, columns=[f"{MK_PREFIX}{c}" for c in (
        "s0", "steps", "p7", "p_late", "exp_state", "pop_p7", "p7_minus_pop", "n_trans", "stay")])
    df.index = pd.MultiIndex.from_arrays([r[KEY], r["installment_no"]], names=[KEY, "installment_no"])
    return df
