"""Deliverable 2: probability of delay per installment (stage 1, payment history only).

Rule change of 2026-11-30:
* one prediction per installment due in the two weeks after the cutoff;
* contracts already delinquent at the cutoff are excluded: any installment due on or before
  ``cutoff - DELAY_DAYS`` and not completed by the cutoff (refinanced ones included);
* positive = paid DELAY_DAYS+ late, or still unpaid at the evaluation date.

Reuses Victor's payment features (``models/victor/features.py``) and model code
(``models/victor/models.py``) without modifying them.

Backtest: at test cutoff T, training rows only use installments whose deadline had already
passed at T (``due_date + DELAY_DAYS <= T``), so no label comes from the future.

Run from the repo root:  uv run python -m models.andres.cuota
Row-level output goes to the git-ignored ``data_real/outputs/andres/``; only aggregates are printed.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from eval import config
from models.victor.features import _payment_features
from models.victor.models import Spec, fit_predict, rule_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_real"
OUT = DATA / "outputs" / "andres"
KEY = "client_code"
ROW = [KEY, "installment_no"]

FINAL = pd.Timestamp(config.FINAL_CUTOFF)
FOLDS = pd.date_range("2026-09-06", "2026-10-18", freq="7D")
# Only cutoffs whose whole 14-day window is observable with payments up to the final cutoff.
TEST_FOLDS = [pd.Timestamp(d) for d in ("2026-10-04", "2026-10-11")]

MODELS = {
    "cuota_lgbm": Spec("cuota_lgbm", "lgbm", ("pay_",), top_k=14),
    "cuota_logit": Spec("cuota_logit", "logit", ("pay_",), top_k=14),
}


def eligible_clients(cuotas: pd.DataFrame, as_of: pd.Timestamp) -> set:
    """Contracts with history and not delinquent at ``as_of``."""
    old = cuotas[cuotas["due_date"] <= as_of - pd.Timedelta(days=config.DELAY_DAYS)]
    unpaid = ~(old["completed_date"] <= as_of)
    history = cuotas.loc[cuotas["due_date"] <= as_of, KEY]
    return set(history) - set(old.loc[unpaid, KEY])


def window(cuotas: pd.DataFrame, as_of: pd.Timestamp, clients: set) -> pd.DataFrame:
    end = as_of + pd.Timedelta(days=config.HORIZON_DAYS)
    due = cuotas["due_date"]
    return cuotas[(due > as_of) & (due <= end) & cuotas[KEY].isin(clients)].sort_values(ROW)


def features(cuotas: pd.DataFrame, as_of: pd.Timestamp, rows: pd.DataFrame) -> pd.DataFrame:
    """One row per installment, using only what was known at ``as_of``."""
    base = _payment_features(cuotas[cuotas[KEY].isin(rows[KEY])], as_of)
    X = base.reindex(rows[KEY])
    X.index = pd.MultiIndex.from_frame(rows[ROW])
    ahead = (rows["due_date"] - as_of).dt.days.to_numpy()
    X["pay_inst_days_ahead"] = ahead
    X["pay_inst_second_week"] = (ahead > 7).astype(float)
    X["pay_inst_dow"] = rows["due_date"].dt.day_of_week.to_numpy()
    X["pay_inst_no"] = rows["installment_no"].to_numpy()
    X["pay_inst_started"] = (rows["first_payment_date"] <= as_of).astype(float).to_numpy()
    return X


def paid_in_time(rows: pd.DataFrame, as_of: pd.Timestamp) -> np.ndarray:
    """Installments already covered (and not late) at the cutoff: they cannot become positive."""
    late = (rows["completed_date"] - rows["due_date"]).dt.days
    return ((rows["completed_date"] <= as_of) & (late < config.DELAY_DAYS)).to_numpy()


def labels(rows: pd.DataFrame, known_at: pd.Timestamp) -> np.ndarray:
    """1/0 for outcomes knowable at ``known_at``; NaN when still undetermined."""
    deadline = rows["due_date"] + pd.Timedelta(days=config.DELAY_DAYS)
    done = rows["completed_date"] <= known_at
    late = (rows["completed_date"] - rows["due_date"]).dt.days >= config.DELAY_DAYS
    y = np.full(len(rows), np.nan)
    y[(done & late).to_numpy()] = 1
    y[(done & ~late).to_numpy()] = 0
    y[(~done & (deadline <= known_at)).to_numpy()] = 1
    y[rows["is_refinanced"].to_numpy(bool)] = 0     # never treated as unpaid
    return y


def training_set(cuotas: pd.DataFrame, cutoff: pd.Timestamp):
    """Stacked past folds (X, y, fold), restricted to deadlines already passed at ``cutoff``."""
    Xs, ys, folds = [], [], []
    for a in FOLDS[FOLDS < cutoff]:
        rows = window(cuotas, a, eligible_clients(cuotas, a))
        # Same maturity rule for positives and negatives, so early payers are not over-represented.
        rows = rows[rows["due_date"] + pd.Timedelta(days=config.DELAY_DAYS) <= cutoff]
        if rows.empty:
            continue
        y = labels(rows, cutoff)
        keep = ~np.isnan(y)
        Xs.append(features(cuotas, a, rows)[keep])
        ys.append(y[keep])
        folds.append(np.repeat(a, keep.sum()))
    return pd.concat(Xs), np.concatenate(ys).astype(int), np.concatenate(folds)


def contract_scores(cuotas: pd.DataFrame, cutoff: pd.Timestamp, rows: pd.DataFrame) -> np.ndarray:
    """Comparison: one score per contract (Victor's framing), repeated on both installments."""
    X, y, fold = training_set(cuotas, cutoff)
    key = [X.index.get_level_values(0), fold]
    Xc = X.drop(columns=[c for c in X if c.startswith("pay_inst_")]).groupby(key).first()
    yc = pd.Series(y, index=X.index).groupby(key).max()
    Xt = features(cuotas, cutoff, rows)[Xc.columns]
    return fit_predict(MODELS["cuota_lgbm"], Xc, yc.to_numpy(), Xt)


def score_all(cuotas: pd.DataFrame, cutoff: pd.Timestamp, rows: pd.DataFrame) -> dict:
    Xtr, ytr, _ = training_set(cuotas, cutoff)
    Xte = features(cuotas, cutoff, rows)
    out = {"regla_pagos": rule_score(Xte).astype(float),
           "contrato_lgbm": contract_scores(cuotas, cutoff, rows)}
    for name, spec in MODELS.items():
        out[name] = fit_predict(spec, Xtr, ytr, Xte)
    done = paid_in_time(rows, cutoff)
    for name, s in out.items():
        s[done] = -1.0 if name == "regla_pagos" else 0.0
    return out


def top_k(n: int) -> int:
    return math.ceil(round(config.TOP_FRAC * n, 9))


def captured(y: np.ndarray, s: np.ndarray) -> int:
    return int(y[np.argsort(-s, kind="stable")[:top_k(len(y))]].sum())


def backtest(cuotas: pd.DataFrame) -> pd.DataFrame:
    rec = []
    for T in TEST_FOLDS:
        rows = window(cuotas, T, eligible_clients(cuotas, T))
        y = labels(rows, FINAL)
        assert not np.isnan(y).any(), "test window not fully observable"
        for name, s in score_all(cuotas, T, rows).items():
            rec.append(dict(corte=str(T.date()), modelo=name, cuotas=len(y), atrasadas=int(y.sum()),
                            top=top_k(len(y)), capturadas=captured(y, s)))
    t = pd.DataFrame(rec)
    pooled = t.groupby("modelo")[["cuotas", "atrasadas", "top", "capturadas"]].sum().reset_index()
    t = pd.concat([t, pooled.assign(corte="ambos")], ignore_index=True)
    t["recall"] = (t["capturadas"] / t["atrasadas"]).round(3)
    t["precision"] = (t["capturadas"] / t["top"]).round(3)
    return t


def load_cuotas() -> pd.DataFrame:
    cuotas = pd.read_parquet(DATA / "parquet" / "cuotas.parquet")
    for c in ("due_date", "first_payment_date", "completed_date"):
        cuotas[c] = pd.to_datetime(cuotas[c])
    for c in ("days_late", "days_to_first_payment"):
        cuotas[c] = cuotas[c].astype("float64")
    return cuotas.sort_values([KEY, "due_date"]).reset_index(drop=True)


def main() -> None:
    cuotas = load_cuotas()
    OUT.mkdir(parents=True, exist_ok=True)

    template = pd.read_csv(DATA / "plantilla_predicciones_cuota.csv", encoding="utf-8-sig")
    rows = window(cuotas, FINAL, eligible_clients(cuotas, FINAL))
    ours = set(zip(rows[KEY], rows["installment_no"]))
    theirs = set(zip(template["codigo_cliente"], template["n_cuota"]))
    print(f"[plantilla] filas={len(theirs)} filtro propio={len(ours)} "
          f"faltan={len(theirs - ours)} sobran={len(ours - theirs)}")

    table = backtest(cuotas)
    table.to_csv(OUT / "backtest_cuota.csv", index=False)
    print(table.sort_values(["corte", "recall"], ascending=[True, False]).to_string(index=False))

    pooled = table[table["corte"] == "ambos"].set_index("modelo")["capturadas"]
    # Fixed before looking at results: highest pooled recall among the learned models.
    best = pooled.drop("regla_pagos").idxmax()

    # Score exactly the template rows, then restore the template order.
    target = template[["codigo_cliente", "n_cuota"]].set_axis(ROW, axis=1)
    target = target.merge(cuotas, on=ROW, how="left", validate="one_to_one")
    assert (target["due_date"] == pd.to_datetime(template["fecha_esperada"])).all()
    pred = score_all(cuotas, FINAL, target)[best]
    sub = template.copy()
    sub["probabilidad"] = np.clip(pred, 0, 1).round(6)
    assert len(sub) == 702 and sub["probabilidad"].notna().all()
    sub.to_csv(OUT / "predicciones_cuota.csv", index=False, encoding="utf-8-sig")
    X, y, _ = training_set(cuotas, FINAL)
    print(f"[final] modelo={best} filas_entrenamiento={len(X)} tasa_base={y.mean():.3f} "
          f"prob_media={sub['probabilidad'].mean():.3f} "
          f"ya_pagadas={int(paid_in_time(target, FINAL).sum())}")


if __name__ == "__main__":
    main()
