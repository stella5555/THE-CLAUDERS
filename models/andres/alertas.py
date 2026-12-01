"""Reason and collections action for each installment in the top ``TOP_FRAC`` (payments only).

Reasons come from a closed list of adverse payment facts. A reason is quoted only when the fact
is true for that contract; the model's contributions (logistic coefficient x standardised value)
decide the order. They describe what the model weighs, not why the customer pays late.

Run from the repo root:  uv run python -m models.andres.alertas
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval import config
from models.victor.models import Prep, fit_predict

from . import cuota

POLICY_PATH = Path(__file__).with_name("policy.json")
NO_FACT = "sin_atraso_visible"


def load_policy() -> dict:
    return json.loads(POLICY_PATH.read_text(encoding="utf-8"))


def _dias(v: float) -> str:
    n = int(round(v))
    return "1 día" if n == 1 else f"{n} días"


def _promedio(v: float) -> str:
    return f"{v:.1f} días"


# reason -> (is the fact true?, sentence, model features that express it)
REASONS = {
    "cuota_abierta": (
        lambda r: r.pay_max_open_age > 0,
        lambda r: f"Tiene una cuota sin completar, vencida hace {_dias(r.pay_max_open_age)}",
        ("pay_max_open_age", "pay_sum_open_age", "pay_n_open", "pay_n_open_late")),
    "pago_parcial": (
        lambda r: r.pay_n_partial_open > 0,
        lambda r: f"Tiene {int(r.pay_n_partial_open)} cuota(s) con pago parcial sin completar",
        ("pay_n_partial_open",)),
    "atrasos_recientes": (
        lambda r: r.pay_n_late_last4 >= 1,
        lambda r: f"{int(r.pay_n_late_last4)} de sus últimas 4 cuotas tuvieron atraso",
        ("pay_n_late_last4", "pay_dpd_last", "pay_dpd_mean_last3", "pay_settled_late_last",
         "pay_dpd_diff_last2", "pay_dpd_last_minus_mean", "pay_n_ge_delay_last4")),
    "atrasos_repetidos": (
        lambda r: r.pay_dpd_mean >= 1,
        lambda r: f"Su atraso promedio es de {_promedio(r.pay_dpd_mean)} por cuota",
        ("pay_dpd_mean", "pay_dpd_max", "pay_share_ge1", "pay_share_ge_delay",
         "pay_settled_late_mean", "pay_settled_late_max", "pay_settled_ontime_share",
         "pay_weeks_since_ontime", "pay_dpd_std")),
    "inicia_tarde": (
        lambda r: r.pay_d2fp_mean >= 1,
        lambda r: f"Suele empezar a pagar {_promedio(r.pay_d2fp_mean)} después del vencimiento",
        ("pay_d2fp_mean", "pay_d2fp_max", "pay_d2fp_last")),
}


def contributions(cuotas: pd.DataFrame, cutoff: pd.Timestamp, rows: pd.DataFrame):
    """Scores, features and per-feature log-odds contributions of the delivered logistic model."""
    Xtr, ytr, _ = cuota.training_set(cuotas, cutoff)
    X = cuota.features(cuotas, cutoff, rows)
    score, (clf,), keep = fit_predict(cuota.MODELS["cuota_logit"], Xtr, ytr, X, return_models=True)
    z = Prep.fit(Xtr[keep]).transform(X[keep])
    contrib = pd.DataFrame(z[:, :len(keep)] * clf.coef_[0][:len(keep)], index=X.index, columns=keep)
    score = np.where(cuota.paid_in_time(rows, cutoff), 0.0, score)
    return score, X, contrib


def reasons_for(row, contrib: pd.Series, limit: int) -> list[tuple[str, str]]:
    found = []
    for key, (is_true, text, feats) in REASONS.items():
        if is_true(row):                      # NaN comparisons are False
            weight = contrib.reindex(feats).clip(lower=0).sum()
            found.append((weight, key, text(row)))
    found.sort(key=lambda t: -t[0])           # stable: ties keep the order of REASONS
    out = [(k, t) for _, k, t in found[:limit]]
    return out or [(NO_FACT, "Sin atraso visible en sus pagos; el modelo lo prioriza por la "
                             "combinación de su historial")]


def build_alerts(cuotas: pd.DataFrame, cutoff: pd.Timestamp, rows: pd.DataFrame,
                 policy: dict | None = None) -> pd.DataFrame:
    policy = policy or load_policy()
    score, X, contrib = contributions(cuotas, cutoff, rows)
    k = cuota.top_k(len(rows))
    order = np.argsort(-score, kind="stable")[:k]
    out = []
    for rank, i in enumerate(order, 1):
        inst, feats = rows.iloc[i], X.iloc[i]
        reasons = reasons_for(feats, contrib.iloc[i], policy["max_motivos"])
        rule = policy["acciones"][reasons[0][0]]
        due = inst["due_date"]
        contact = max(due - pd.Timedelta(days=policy["dias_antes_del_vencimiento"]),
                      cutoff + pd.Timedelta(days=1))
        out.append({
            "alerta_id": f"{inst[cuota.KEY]}-{int(inst['installment_no'])}",
            "prioridad": rank,
            "codigo_cliente": inst[cuota.KEY],
            "n_cuota": int(inst["installment_no"]),
            "fecha_esperada": due.date().isoformat(),
            "probabilidad": round(float(score[i]), 4),
            "motivo_principal": reasons[0][0],
            "motivos": " | ".join(t for _, t in reasons),
            "canal": rule["canal"],
            "gestionar_desde": contact.date().isoformat(),
            "accion": rule["accion"],
            "alerta": f"{reasons[0][1]}. Vence el {due:%d/%m}. {rule['accion']} "
                      f"(desde el {contact:%d/%m}).",
        })
    return pd.DataFrame(out)


def template_rows(cuotas: pd.DataFrame) -> pd.DataFrame:
    template = pd.read_csv(cuota.DATA / "plantilla_predicciones_cuota.csv", encoding="utf-8-sig")
    target = template[["codigo_cliente", "n_cuota"]].set_axis(cuota.ROW, axis=1)
    return target.merge(cuotas, on=cuota.ROW, how="left", validate="one_to_one")


def main() -> None:
    cuotas = cuota.load_cuotas()
    alerts = build_alerts(cuotas, cuota.FINAL, template_rows(cuotas))
    cuota.OUT.mkdir(parents=True, exist_ok=True)
    alerts.to_csv(cuota.OUT / "alertas_cuota.csv", index=False, encoding="utf-8-sig")
    print(f"[alertas] {len(alerts)} de {config.TOP_FRAC:.0%} priorizado")
    print(alerts["motivo_principal"].value_counts().to_string())
    print(alerts["canal"].value_counts().to_string())


if __name__ == "__main__":
    main()
