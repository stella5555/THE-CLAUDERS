"""Business-impact calculator logic (v013): pure functions, no Streamlit.

What is MEASURED here are capture rates from the real walk-forward backtest (``RESULTS.md``, aggregates only).
What is ASSUMED is everything that carries money: cost per contact, share of contacted delinquencies that a
contact prevents, and cost of a 7+ day delinquency. Nothing in this module defaults those assumptions to a
value: no S/ result exists until the user types them, and the effect of a contact on delinquency has never been
measured (the history has no contact log; see ``BITACORA.md`` section 7 and the pilot card on page 9).

Capture-rate knots (share of contracts contacted -> share of delinquencies reached):

* 20%: the conservative headline, test folds 2026-10-04 and 2026-10-11 (289 delinquencies, 996 contract-folds).
* 10, 15, 25 and 30%: pooled over the 3 test folds (415 delinquencies) from the stress-test ``top_*`` scenarios.
  The pooled figures include the 2026-10-18 fold, which is right-censored and optimistic, and there is no
  conservative-only figure for those capacities in ``RESULTS.md``.
* 0%: nobody contacted, nobody reached (a fact, not an estimate).

Between knots the curve is linearly interpolated and flagged as such; above 30% there are no real points and the
module refuses to extrapolate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ----------------------------------------------------------------------------- real aggregates (RESULTS.md)
# Conservative headline, folds 2026-10-04 and 2026-10-11: captured / positives at the top 20%.
E1_CONS_MODEL = (83 + 89, 142 + 147)          # 172 / 289
E1_CONS_RULE = (59 + 57, 142 + 147)           # 116 / 289
E1_CONS_CONTRACT_FOLDS = 498 * 2              # 996 labelled contract-folds in those two folds
E1_CAPACITY_ANCHOR = 0.20

# Pooled 3 folds (415 delinquencies), stress-test "top_*" scenarios: capacity -> (model captured, rule captured).
E1_POOLED_POSITIVES = 415
E1_POOLED_KNOTS = {0.10: (136, 60), 0.15: (198, 109), 0.25: (300, 213), 0.30: (330, 263)}
E1_MAX_CAPACITY = 0.30                        # last real point: no extrapolation above it
E1_MIN_CAPACITY = 0.10                        # first real point (below it the curve comes from the origin)

# Entregable 2, conservative folds (2026-10-04 and 10-11): installments, top 20% only.
E2_CONS_MODEL = (166, 229)                    # e2_pay_gps_lgbm
E2_CONS_REFERENCE = (161, 229)                # E1 contract score replicated to both installments
E2_CONS_INSTALLMENTS = 778 + 748              # 1,526 observable installments
E2_CAPACITY = 0.20

KINDS = ("modelo", "referencia", "azar")


def _ratio(pair: tuple[int, int]) -> float:
    return pair[0] / pair[1]


def e1_base_rate() -> float:
    """Share of contract-folds with a 7+ day delinquency in the 14 days after the cut-off (conservative folds)."""
    return E1_CONS_MODEL[1] / E1_CONS_CONTRACT_FOLDS


def e2_base_rate() -> float:
    return E2_CONS_MODEL[1] / E2_CONS_INSTALLMENTS


def e1_knots() -> dict[str, np.ndarray]:
    """Capacity grid and the capture of the model and of the payment rule at each knot (origin included)."""
    xs = [0.0] + sorted(E1_POOLED_KNOTS) + [E1_CAPACITY_ANCHOR]
    xs = sorted(set(xs))
    model, rule = [], []
    for x in xs:
        if x == 0.0:
            model.append(0.0), rule.append(0.0)
        elif x == E1_CAPACITY_ANCHOR:
            model.append(_ratio(E1_CONS_MODEL)), rule.append(_ratio(E1_CONS_RULE))
        else:
            m, r = E1_POOLED_KNOTS[x]
            model.append(m / E1_POOLED_POSITIVES), rule.append(r / E1_POOLED_POSITIVES)
    return {"capacity": np.array(xs), "modelo": np.array(model), "referencia": np.array(rule)}


# ----------------------------------------------------------------------------- capture rates
@dataclass(frozen=True)
class Capture:
    rate: float
    source: str            # how the number was obtained, shown next to it


def _source_for(capacity: float) -> str:
    if math.isclose(capacity, E1_CAPACITY_ANCHOR, abs_tol=1e-9):
        return "cifra conservadora real (cortes 4 y 11 de octubre)"
    if any(math.isclose(capacity, k, abs_tol=1e-9) for k in E1_POOLED_KNOTS):
        return "punto real pooled de 3 cortes (el del 18 de octubre es optimista)"
    return "interpolación lineal entre puntos reales"


def check_capacity(capacity: float) -> None:
    if not (E1_MIN_CAPACITY - 1e-9 <= capacity <= E1_MAX_CAPACITY + 1e-9):
        raise ValueError(f"capacity must be in [{E1_MIN_CAPACITY}, {E1_MAX_CAPACITY}]: no real backtest points outside")


def e1_capture(capacity: float) -> dict[str, Capture]:
    """Share of delinquencies reached when the top ``capacity`` of contracts is contacted, E1 (per contract)."""
    check_capacity(capacity)
    k = e1_knots()
    src = _source_for(capacity)
    return {
        "modelo": Capture(float(np.interp(capacity, k["capacity"], k["modelo"])), src),
        "referencia": Capture(float(np.interp(capacity, k["capacity"], k["referencia"])), src),
        "azar": Capture(float(capacity), "esperanza matemática: contactar al azar alcanza la misma fracción"),
    }


def e2_capture() -> dict[str, Capture]:
    """Entregable 2 (per installment): only the 20% point exists."""
    src = "cifra conservadora real (cortes 4 y 11 de octubre)"
    return {"modelo": Capture(_ratio(E2_CONS_MODEL), src), "referencia": Capture(_ratio(E2_CONS_REFERENCE), src),
            "azar": Capture(E2_CAPACITY, "esperanza matemática: contactar al azar alcanza la misma fracción")}


def contacts_for(units: int, capacity: float) -> int:
    """Units contacted: ``ceil(capacity * units)`` as in ``eval/metrics.recall_at_top_k`` (float noise rounded away)."""
    if units < 1:
        raise ValueError("units must be >= 1")
    return int(math.ceil(round(capacity * units, 6)))


# ----------------------------------------------------------------------------- weekly reach
@dataclass(frozen=True)
class Reach:
    units: int
    capacity: float
    contacts: int
    base_rate: float
    expected_delinquencies: float
    capture: dict[str, Capture]
    reached: dict[str, float]            # expected delinquencies reached per cut-off
    precision: dict[str, float]          # reached / contacts: the alerts that were real
    extra_vs_reference: float            # model - reference
    ceiling_reached: float               # min(contacts, delinquencies): nobody can reach more

    @property
    def ceiling_rate(self) -> float:
        return self.ceiling_reached / self.expected_delinquencies if self.expected_delinquencies else float("nan")


def weekly_reach(units: int, capacity: float, base_rate: float, deliverable: str = "e1") -> Reach:
    """Expected delinquencies reached per weekly cut-off (the label window is 14 days: it is not a weekly count of
    new delinquencies). ``units`` = contracts (E1) or installments (E2) scored at the cut-off."""
    if not 0 < base_rate < 1:
        raise ValueError("base_rate must be in (0, 1)")
    if deliverable not in ("e1", "e2"):
        raise ValueError("deliverable must be 'e1' or 'e2'")
    if deliverable == "e2":
        capacity = E2_CAPACITY
        cap = e2_capture()
    else:
        cap = e1_capture(capacity)
    contacts = contacts_for(units, capacity)
    positives = units * base_rate
    reached = {k: cap[k].rate * positives for k in KINDS}
    precision = {k: reached[k] / contacts for k in KINDS}
    return Reach(units=units, capacity=capacity, contacts=contacts, base_rate=base_rate,
                 expected_delinquencies=positives, capture=cap, reached=reached, precision=precision,
                 extra_vs_reference=reached["modelo"] - reached["referencia"],
                 ceiling_reached=min(float(contacts), positives))


# ----------------------------------------------------------------------------- contacts needed to reach X%
def capacity_for(target: float, kind: str) -> float | None:
    """Smallest share of contracts to contact to reach ``target`` of the delinquencies (E1), by inverting the
    interpolated curve. None when ``target`` is above the last real point (no extrapolation)."""
    if not 0 < target <= 1:
        raise ValueError("target must be in (0, 1]")
    if kind == "azar":
        return target
    k = e1_knots()
    y = k[kind]
    if target > y[-1] + 1e-12:
        return None
    return float(np.interp(target, y, k["capacity"]))


def contacts_needed(units: int, target: float) -> dict[str, int | None]:
    """Contacts needed per criterion to reach ``target`` of the delinquencies (E1). None = beyond the real range."""
    out: dict[str, int | None] = {}
    for kind in KINDS:
        cap = capacity_for(target, kind)
        out[kind] = None if cap is None else contacts_for(units, cap)
    return out


def curve_max_target(kind: str) -> float:
    """Highest capture of ``kind`` backed by a real point (30% of contracts)."""
    return 1.0 if kind == "azar" else float(e1_knots()[kind][-1])


# ----------------------------------------------------------------------------- money (assumptions only)
@dataclass(frozen=True)
class Money:
    """Each field is None until the inputs it needs are given: no assumption, no number."""
    contact_cost: float | None                     # contacts * c
    prevented: dict[str, float] | None             # delinquencies prevented = reached * pct
    avoided_loss: dict[str, float] | None          # prevented * L
    net: dict[str, float] | None                   # avoided_loss - contact_cost
    incremental_vs_reference: float | None         # (reached_model - reached_reference) * pct * L
    break_even_pct: dict[str, float] | None        # c / (precision * L): prevention needed for net = 0


def money(reach: Reach, cost_per_contact: float | None, prevented_pct: float | None,
          delinquency_cost: float | None) -> Money:
    """Money panel. ``prevented_pct`` is a share in [0, 1]. Values <= 0 or None count as "not entered"."""
    for v in (cost_per_contact, prevented_pct, delinquency_cost):
        if v is not None and (math.isnan(v) or v < 0):
            raise ValueError("assumptions must be >= 0")
    if prevented_pct is not None and prevented_pct > 1:
        raise ValueError("prevented_pct must be a share in [0, 1]")
    c = cost_per_contact if cost_per_contact and cost_per_contact > 0 else None
    p = prevented_pct if prevented_pct and prevented_pct > 0 else None
    loss = delinquency_cost if delinquency_cost and delinquency_cost > 0 else None

    contact_cost = reach.contacts * c if c is not None else None
    prevented = {k: reach.reached[k] * p for k in KINDS} if p is not None else None
    avoided = ({k: prevented[k] * loss for k in KINDS} if prevented is not None and loss is not None else None)
    net = ({k: avoided[k] - contact_cost for k in KINDS} if avoided is not None and contact_cost is not None else None)
    incremental = (reach.extra_vs_reference * p * loss) if p is not None and loss is not None else None
    break_even = ({k: c / (reach.precision[k] * loss) for k in KINDS if reach.precision[k] > 0}
                  if c is not None and loss is not None else None)
    return Money(contact_cost=contact_cost, prevented=prevented, avoided_loss=avoided, net=net,
                 incremental_vs_reference=incremental, break_even_pct=break_even)


FORMULAS = (
    ("Contactos", "contactos = ceil(capacidad × contratos)"),
    ("Atrasos alcanzados", "alcanzados = tasa de captura × contratos × tasa base"),
    ("Precisión", "precisión = alcanzados / contactos"),
    ("Costo de contactar", "costo = contactos × costo por contacto (supuesto)"),
    ("Atrasos evitados", "evitados = alcanzados × % evitado (supuesto, no medido)"),
    ("Pérdida evitada", "pérdida evitada = evitados × costo de un atraso 7+ (supuesto)"),
    ("Resultado neto", "neto = pérdida evitada − costo de contactar"),
    ("Ventaja frente a la regla", "ventaja = (alcanzados modelo − alcanzados regla) × % evitado × costo de un atraso"),
    ("Punto de equilibrio", "% evitado mínimo = costo por contacto / (precisión × costo de un atraso)"),
)
