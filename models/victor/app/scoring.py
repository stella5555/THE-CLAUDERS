"""Scoring for the demo: the REAL pipeline code applied to the demo portfolio.

Nothing of the modelling is re-implemented here:

* features    -> ``models.victor.features.build_features``
* model       -> the saved final model (``export_model``) or, if it is missing, a training run of
                 ``models.victor.models.fit_predict`` on a fictitious training population
* reasons     -> ``models.victor.explain`` (SHAP -> reason codes -> action, tiers)
* rules       -> ``eval.config`` (late threshold, horizon, top fraction)

``DEMO_REAL_DATA=1`` + ``DATA_DIR`` switches the portfolio to the confidential data (local use
only). The default is the fictitious portfolio from ``fake_data``.
"""
from __future__ import annotations

import contextlib
import os
import threading
import warnings
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from eval import config
from models.victor import explain, labels, settings
from models.victor.features import build_features
from models.victor.models import SPECS, fit_predict

from . import fake_data

warnings.filterwarnings("ignore")

ARTIFACT_NAME = "demo_model.joblib"
DEFAULT_DELAY = config.DELAY_DAYS
DEFAULT_HORIZON = config.HORIZON_DAYS
DEFAULT_TOP_FRAC = config.TOP_FRAC
SHIPPED_MODEL = "pay_lgbm"       # payment-only LightGBM (see models/victor/RESULTS.md)

_RULE_LOCK = threading.RLock()


# ----------------------------------------------------------------------------- modes
def real_mode_enabled() -> bool:
    """Real data only on explicit opt-in (env var set at launch, never from the UI)."""
    return os.environ.get("DEMO_REAL_DATA") == "1" and bool(os.environ.get("DATA_DIR"))


@contextlib.contextmanager
def business_rules(delay_days: int, horizon_days: int):
    """Temporarily set the rules in ``eval.config`` (the single source of truth the pipeline reads).

    Process-wide state: guarded by a lock and always restored."""
    with _RULE_LOCK:
        old = (config.DELAY_DAYS, config.HORIZON_DAYS)
        config.DELAY_DAYS, config.HORIZON_DAYS = int(delay_days), int(horizon_days)
        try:
            yield
        finally:
            config.DELAY_DAYS, config.HORIZON_DAYS = old


# ----------------------------------------------------------------------------- data
def load_demo_data(n: int = 150, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    return fake_data.generate_demo(n=n, seed=seed)


def load_real_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """CONFIDENTIAL. Only reachable with DEMO_REAL_DATA=1 and DATA_DIR."""
    if not real_mode_enabled():
        raise PermissionError("Real data requires DEMO_REAL_DATA=1 and DATA_DIR.")
    from models.victor import paths
    from models.victor.gps_daily import OUT_NAME

    cache = paths.output_dir() / OUT_NAME
    if not cache.exists():
        raise FileNotFoundError(f"{cache} not found: run `uv run python -m models.victor.run_all` first.")
    return labels.load_cuotas(), pd.read_parquet(cache)


# ----------------------------------------------------------------------------- model
@dataclass
class ModelBundle:
    models: list
    keep: list[str]
    origin: str                 # "saved" | "synthetic"
    description: str
    delay_days: int
    horizon_days: int
    extra: dict = field(default_factory=dict)


def _artifact_candidates() -> list[Path]:
    out: list[Path] = []
    if os.environ.get("DEMO_MODEL_PATH"):
        out.append(Path(os.environ["DEMO_MODEL_PATH"]).expanduser())
    try:
        from models.victor import paths
        out.append(Path(os.environ.get("OUTPUT_DIR") or paths.data_dir() / "outputs").expanduser() / ARTIFACT_NAME)
    except Exception:   # DATA_DIR not configured: perfectly fine for the demo
        pass
    return out


def load_saved_bundle() -> ModelBundle | None:
    """The shipped model exported by ``export_model`` (kept outside the repository)."""
    import joblib

    for path in _artifact_candidates():
        if path.is_file():
            raw = joblib.load(path)
            if (raw.get("delay_days"), raw.get("horizon_days")) != (DEFAULT_DELAY, DEFAULT_HORIZON):
                continue          # trained under other rules: do not mix
            return ModelBundle(
                models=raw["models"], keep=list(raw["keep"]), origin="saved",
                description=f"Modelo final guardado ({raw['model_name']}, {len(raw['models'])} semillas)",
                delay_days=raw["delay_days"], horizon_days=raw["horizon_days"],
                extra={"n_train": raw.get("n_train"), "train_base_rate": raw.get("train_base_rate")})
    return None


def _fold_tables(cuotas: pd.DataFrame, gps: pd.DataFrame) -> dict:
    tables = {}
    for as_of in settings.ALL_FOLDS:
        y = labels.contract_labels(cuotas, as_of)
        X = build_features(as_of, cuotas, gps, clients=list(y.index))
        tables[as_of] = (X.loc[y.index], y)
    return tables


@lru_cache(maxsize=8)
def train_synthetic_bundle(delay_days: int = DEFAULT_DELAY, horizon_days: int = DEFAULT_HORIZON) -> ModelBundle:
    """Training run of the pipeline's shipped spec (payments-only LightGBM, in-fold feature
    selection, 5 seeds) on a FICTITIOUS population, under the given business rules."""
    with business_rules(delay_days, horizon_days):
        cuotas, gps = fake_data.generate_training_population()
        tables = _fold_tables(cuotas, gps)
        X = pd.concat([tables[a][0] for a in settings.ALL_FOLDS])
        y = pd.concat([tables[a][1] for a in settings.ALL_FOLDS]).to_numpy().astype(int)
        _, models, keep = fit_predict(SPECS[SHIPPED_MODEL], X, y, X.iloc[:2], return_models=True)
    return ModelBundle(
        models=models, keep=keep, origin="synthetic",
        description=(f"Modelo de demostración reentrenado con datos ficticios "
                     f"(umbral {delay_days} d, horizonte {horizon_days} d)"),
        delay_days=delay_days, horizon_days=horizon_days,
        extra={"n_train": len(X), "train_base_rate": float(y.mean())})


def load_bundle() -> ModelBundle:
    """Saved final model if present, otherwise a training run (fictitious population)."""
    return load_saved_bundle() or train_synthetic_bundle(DEFAULT_DELAY, DEFAULT_HORIZON)


# ----------------------------------------------------------------------------- scoring
@dataclass
class Portfolio:
    cuotas: pd.DataFrame
    gps: pd.DataFrame
    X: pd.DataFrame                 # all pipeline features, index = client_code
    prob: pd.Series
    shap: np.ndarray                # (n_contracts, n_kept_features), log-odds
    keep: list[str]
    alerts: pd.DataFrame            # explain.build_alerts output, sorted by risk
    long: pd.DataFrame
    bundle: ModelBundle
    top_frac: float
    cutoff: pd.Timestamp
    real: bool = False

    def alert(self, code: str) -> pd.Series:
        return self.alerts.set_index("codigo_cliente").loc[code]

    def contributions(self, code: str) -> pd.DataFrame:
        """Top SHAP contributions for one contract, with human-readable text (pipeline wording)."""
        i = self.X.index.get_loc(code)
        row = self.X.iloc[i]
        out = []
        with business_rules(self.bundle.delay_days, self.bundle.horizon_days):
            for j, feat in enumerate(self.keep):
                fam, text = explain._family_and_text(feat, row[feat], row)
                out.append({"feature": feat, "familia": fam, "texto": text, "valor": row[feat],
                            "shap": float(self.shap[i, j])})
        return pd.DataFrame(out).sort_values("shap", key=np.abs, ascending=False).reset_index(drop=True)


def predict(cuotas: pd.DataFrame, gps: pd.DataFrame, bundle: ModelBundle,
            as_of=None) -> tuple[pd.DataFrame, pd.Series]:
    """Pipeline features and probability of delinquency at ``as_of`` (default: the final cutoff).

    Same code path as ``score``; also used to re-score the portfolio at earlier dates (weekly
    watchlist, capture curve). Payments are censored at ``as_of`` by ``build_features``."""
    as_of = pd.Timestamp(config.FINAL_CUTOFF if as_of is None else as_of)
    with business_rules(bundle.delay_days, bundle.horizon_days):
        X = build_features(as_of, cuotas, gps)
        prob = pd.Series(np.clip(np.mean([m.predict_proba(X[bundle.keep])[:, 1] for m in bundle.models], axis=0),
                                 0, 1), index=X.index)
    return X, prob


def score(cuotas: pd.DataFrame, gps: pd.DataFrame, bundle: ModelBundle,
          top_frac: float = DEFAULT_TOP_FRAC, real: bool = False) -> Portfolio:
    """Features -> probability -> SHAP -> reason codes -> tiers/actions, with the pipeline's code."""
    cutoff = pd.Timestamp(config.FINAL_CUTOFF)
    with business_rules(bundle.delay_days, bundle.horizon_days):
        X, prob = predict(cuotas, gps, bundle, cutoff)
        Xk = X[bundle.keep]
        sv = explain.mean_shap(bundle.models, Xk)
        alerts, long = explain.build_alerts(X, sv, bundle.keep, prob, top_frac)
    return Portfolio(cuotas=cuotas, gps=gps, X=X, prob=prob, shap=sv, keep=bundle.keep, alerts=alerts,
                     long=long, bundle=bundle, top_frac=top_frac, cutoff=cutoff, real=real)


def retier(p: Portfolio, top_frac: float) -> Portfolio:
    """Same probabilities and SHAP, new top fraction: tiers and actions recompute instantly."""
    with business_rules(p.bundle.delay_days, p.bundle.horizon_days):
        alerts, long = explain.build_alerts(p.X, p.shap, p.keep, p.prob, top_frac)
    return Portfolio(**{**p.__dict__, "alerts": alerts, "long": long, "top_frac": top_frac})


def build_portfolio(real: bool = False) -> Portfolio:
    cuotas, gps = load_real_data() if real else load_demo_data()
    return score(cuotas, gps, load_bundle(), real=real)


# ----------------------------------------------------------------------------- rule change
@dataclass
class RuleResult:
    portfolio: Portfolio
    reference: Portfolio
    changed: pd.DataFrame           # contracts whose tier differs from the reference
    pos_rate_train: float | None
    retrained: bool


def simulate_rules(base: Portfolio, delay_days: int, horizon_days: int, top_frac: float) -> RuleResult:
    """Recompute the portfolio under new business rules.

    * only ``top_frac`` changed -> same probabilities, tiers recomputed.
    * ``delay_days`` / ``horizon_days`` changed -> labels and features change meaning, so the
      pipeline is retrained (on the fictitious training population) and the demo portfolio is
      re-scored. The reference is retrained the same way under the default rules, so the
      comparison isolates the effect of the rule (not of the model family).
    """
    retrained = (delay_days, horizon_days) != (DEFAULT_DELAY, DEFAULT_HORIZON)
    if not retrained:
        new = retier(base, top_frac)
        ref = retier(base, DEFAULT_TOP_FRAC)
        pos = base.bundle.extra.get("train_base_rate")
    else:
        b_new = train_synthetic_bundle(int(delay_days), int(horizon_days))
        b_ref = train_synthetic_bundle(DEFAULT_DELAY, DEFAULT_HORIZON)
        new = score(base.cuotas, base.gps, b_new, top_frac, real=base.real)
        ref = score(base.cuotas, base.gps, b_ref, DEFAULT_TOP_FRAC, real=base.real)
        pos = b_new.extra.get("train_base_rate")
    t_new = new.alerts.set_index("codigo_cliente")["tier"]
    t_ref = ref.alerts.set_index("codigo_cliente")["tier"]
    diff = pd.DataFrame({"antes": t_ref, "despues": t_new.reindex(t_ref.index)})
    diff["prob_antes"], diff["prob_despues"] = ref.prob.reindex(diff.index), new.prob.reindex(diff.index)
    changed = diff[diff["antes"] != diff["despues"]].sort_values("prob_despues", ascending=False)
    return RuleResult(portfolio=new, reference=ref, changed=changed, pos_rate_train=pos, retrained=retrained)


def open_late_counts(p: Portfolio, delay_days: int) -> int:
    """Contracts with an open installment that already has >= ``delay_days`` days late (data-level
    view of the rule, independent of the model)."""
    return int((p.X["pay_max_open_age"].fillna(0) >= delay_days).sum())


def cutoff_date(p: Portfolio) -> date:
    return p.cutoff.date()
