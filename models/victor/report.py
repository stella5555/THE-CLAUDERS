"""Markdown reports generated from the pipeline outputs.

* ``findings.md`` (confidential outputs folder, Spanish): team write-up.
* ``models/victor/RESULTS.md`` (committed): ONLY aggregate metrics and generic findings. No
  contract codes, no unit codes, no row-level data, no coordinates.
"""
from __future__ import annotations

import json
import re
import subprocess
from datetime import date

import pandas as pd

from eval import config

from . import explain, paths, settings
from .models import SPECS

ACCENTS = {
    "metricas": "métricas", "genericos": "genéricos", "codigos": "códigos", "ningun": "ningún",
    "hiperparametros": "hiperparámetros", "seleccion": "selección", "regresion": "regresión",
    "logistica": "logística", "logistico": "logístico", "agregacion": "agregación", "dia": "día",
    "dias": "días", "odometro": "odómetro", "fisicamente": "físicamente", "conduccion": "conducción",
    "validacion": "validación", "comparacion": "comparación", "explicacion": "explicación",
    "accion": "acción", "hipotesis": "hipótesis", "caida": "caída", "mas": "más",
    "simultanea": "simultánea", "decision": "decisión", "gestion": "gestión", "historico": "histórico",
    "informacion": "información", "antiguedad": "antigüedad", "vehiculo": "vehículo",
    "ralenti": "ralentí", "ultimo": "último", "ultimos": "últimos", "ultima": "última",
    "ultimas": "últimas", "maximo": "máximo", "maxima": "máxima", "tambien": "también",
    "confirmacion": "confirmación", "filtracion": "filtración", "sancion": "sanción",
    "revision": "revisión", "version": "versión", "prediccion": "predicción", "tecnico": "técnico",
    "cayo": "cayó", "tenia": "tenía", "venia": "venía", "podria": "podría", "numero": "número",
    "tardias": "tardías", "diaria": "diaria", "señal": "señal", "tamano": "tamaño",
    "pagos+GPS": "pagos+GPS", "distintas": "distintas", "minimo": "mínimo", "analisis": "análisis",
    "solo": "solo", "debil": "débil", "antelacion": "antelación", "segun": "según", "ademas": "además",
    "recomendacion": "recomendación", "calibracion": "calibración", "operacion": "operación",
    "correlacion": "correlación", "generica": "genérica", "codigo": "código", "unico": "único",
    "manipulacion": "manipulación", "dispositivo": "dispositivo",
}
_ACC_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, ACCENTS), key=len, reverse=True)) + r")\b",
                     re.IGNORECASE)


def accent(text: str) -> str:
    """Restore Spanish accents in generated prose (applied to the rendered markdown only)."""
    def fix(m: re.Match) -> str:
        w = m.group(0)
        out = ACCENTS.get(w.lower(), w)
        return out.capitalize() if w[0].isupper() and not w.isupper() else out
    text = _ACC_RE.sub(fix, text)
    text = text.replace("[x] si", "[x] sí").replace("precision@", "precisión@")
    return text


REPO_RESULTS = paths.REPO_ROOT / "models" / "victor" / "RESULTS.md"
RERUN = "uv run python -m models.victor.run_all"
MODEL_LABEL = {
    "rule_baseline": "Regla de pagos (eval/README)",
    "pay_logit": "Pagos, regresion logistica",
    "pay_lgbm": "Pagos, LightGBM",
    "gps_logit": "Solo GPS, regresion logistica",
    "gps_lgbm": "Solo GPS, LightGBM",
    "pay_gpschg_lgbm": "Pagos + GPS (solo cambio/cobertura), LightGBM",
    "pay_gps_logit": "Pagos + GPS, regresion logistica",
    "pay_gps_lgbm": "Pagos + GPS, LightGBM",
}


def _load() -> dict:
    out = paths.output_dir()
    d = {
        "metrics": pd.read_csv(out / "backtest_metrics.csv"),
        "ci": pd.read_csv(out / "backtest_ci.csv"),
        "purged": _read_optional(out / "backtest_metrics_purged.csv"),
        "summary": json.loads((out / "backtest_summary.json").read_text()),
        "final": json.loads((out / "final_summary.json").read_text()),
    }
    fp = out / "findings_numbers.json"
    d["findings"] = json.loads(fp.read_text()) if fp.exists() else None
    return d


def _ci(ci: pd.DataFrame, model, fold, metric, variant) -> tuple[float, float]:
    r = ci[(ci.model == model) & (ci.fold == fold) & (ci.metric == metric) & (ci.variant == variant)]
    return (float(r.lo.iloc[0]), float(r.hi.iloc[0])) if len(r) else (float("nan"), float("nan"))


def _read_optional(path) -> pd.DataFrame:
    """The purged sensitivity can be empty when a rule leaves no purged-observable fold."""
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=["model", "fold", "variant"])


def _m(m: pd.DataFrame, model, fold, variant) -> pd.Series:
    return m[(m.model == model) & (m.fold == fold) & (m.variant == variant)].iloc[0]


def _fmt_ci(lo, hi, nd=3) -> str:
    return f"[{lo:.{nd}f}, {hi:.{nd}f}]"


def _choice_text(d) -> str:
    sm = d["summary"]
    lab = MODEL_LABEL
    tied = ", ".join(lab[m] for m in sm["tied_models"])
    return (f"mayor recall@20% pooled entre los modelos LightGBM = {sm['pool_best_recall']:.3f}; empatan "
            f"(diferencia < {sm['tie_pp'] * 100:.0f} pp, unos 4 de 415 positivos): {tied}; gana el más simple: "
            f"{lab[sm['chosen_model']]}. Mejor modelo absoluto por recall (incluye logísticos): "
            f"{lab[sm['best_overall_model']]} ({sm['best_overall_recall']:.3f}), dentro del ruido (IC95% de la diferencia incluye 0)")


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=paths.REPO_ROOT,
                                       text=True).strip()
    except Exception:
        return "n/a"


def _pool_table(d, variant: str, models: list[str]) -> str:
    m, ci = d["metrics"], d["ci"]
    lines = ["| Modelo | Capturados / positivos | recall@top20% [IC95%] | precision@20% | lift@20% | AUC [IC95%] | "
             "Δ recall vs pagos-LightGBM [IC95%] |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name in models:
        r = _m(m, name, "pooled", variant)
        rlo, rhi = _ci(ci, name, "pooled", "recall", variant)
        alo, ahi = _ci(ci, name, "pooled", "auc", variant)
        dlo, dhi = _ci(ci, name, "pooled", "d_recall", variant)
        delta = "ref." if name == "pay_lgbm" else f"{r.recall - _m(m, 'pay_lgbm', 'pooled', variant).recall:+.3f} {_fmt_ci(dlo, dhi)}"
        lines.append(f"| {MODEL_LABEL[name]} | {r.captured:.0f} / {r.positives:.0f} | {r.recall:.3f} {_fmt_ci(rlo, rhi)} | "
                     f"{r.precision:.3f} | {r.lift:.2f} | {r.auc:.3f} {_fmt_ci(alo, ahi)} | {delta} |")
    return "\n".join(lines)


def _fold_table(d, variant: str, models: list[str], metric: str = "recall") -> str:
    m = d["metrics"]
    folds = [*(x for x in d["summary"]["test_folds"]), "pooled"]
    head = "| Modelo | " + " | ".join(folds) + " |"
    lines = [head, "|---|" + "---:|" * len(folds)]
    for name in models:
        cells = []
        for f in folds:
            r = _m(m, name, f, variant)
            if metric == "recall":
                cells.append(f"{r.recall:.3f} ({r.captured:.0f}/{r.positives:.0f})")
            else:
                cells.append(f"{r.auc:.3f}")
        lines.append(f"| {MODEL_LABEL[name]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _base_rate_table(d) -> str:
    m = d["metrics"]
    lines = ["| Corte (as-of) | Rol | Contratos con etiqueta | Positivos | Tasa base | recall@20% maximo posible |",
             "|---|---|---:|---:|---:|---:|"]
    for a, v in d["summary"]["base_rates"].items():
        role = ("prueba" if a in d["summary"]["test_folds"] else
                "excluido (no observable)" if a in d["summary"].get("dropped_folds", []) else "solo entrenamiento")
        mx = ""
        if role == "prueba":
            r = _m(m, "pay_lgbm", a, "all")
            mx = f"{r.max_recall:.3f}"
        lines.append(f"| {a} | {role} | {v['n']} | {v['positives']} | {v['base_rate']:.3f} | {mx} |")
    return "\n".join(lines)


def _template_table(d, chosen: str) -> str:
    m = d["metrics"]
    lines = ["| Corte | Variante | recall@top20% modelo | recall@top20% baseline pagos (regla) | Mejora | "
             "AUC modelo | AUC baseline |", "|---|---|---:|---:|---:|---:|---:|"]
    order = [(f.isoformat(), var, label) for f in reversed(settings.TEST_FOLDS)
             for var, label in (("all", "todos"), ("new", "solo atrasos nuevos"))]
    order += [("pooled", "all", "todos"), ("pooled", "new", "solo atrasos nuevos")]
    for fold, var, label in order:
        a, b = _m(m, chosen, fold, var), _m(m, "rule_baseline", fold, var)
        lines.append(f"| {fold} | {label} | {a.recall:.3f} ({a.captured:.0f}/{a.positives:.0f}) | "
                     f"{b.recall:.3f} ({b.captured:.0f}/{b.positives:.0f}) | {a.recall - b.recall:+.3f} | "
                     f"{a.auc:.3f} | {b.auc:.3f} |")
    return "\n".join(lines)


def _purged_table(d) -> str:
    p = d["purged"]
    p = p[p.variant == "all"]
    if p.empty:
        return ("No hay folds purgados observables con las reglas actuales (el horizonte + umbral deja sin "
                "entrenamiento previo con etiquetas conocidas).")
    folds = sorted(set(p.fold))
    models = [m for m in ["rule_baseline", "pay_logit", "pay_lgbm", "gps_lgbm", "pay_gpschg_lgbm", "pay_gps_lgbm"]
              if m in set(p.model)]
    lines = ["| Modelo | " + " | ".join(folds) + " |", "|---|" + "---:|" * len(folds)]
    for name in models:
        cells = []
        for f in folds:
            r = p[(p.model == name) & (p.fold == f)].iloc[0]
            cells.append(f"{r.recall:.3f} / AUC {r.auc:.3f}")
        lines.append(f"| {MODEL_LABEL[name]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _effects_table(f) -> str:
    rows = [r for r in f["effects"]]
    lines = ["| Señal GPS | Subconjunto | n (positivos) | Mediana positivos | Mediana negativos | AUC univariado [IC95%] |",
             "|---|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['descripcion']} | {r['subset'].replace('_', ' ')} | {r['n']} ({r['positives']}) | "
                     f"{r['median_pos']:.3f} | {r['median_neg']:.3f} | {r['auc']:.3f} {_fmt_ci(r['auc_lo'], r['auc_hi'])} |")
    return "\n".join(lines)


def _reasons_text(d) -> str:
    fin = d["final"]
    top = fin["family_any_share"]
    names = explain.FAMILY_ES
    items = [f"{names.get(k, k)}: {v:.0%} de los contratos" for k, v in sorted(top.items(), key=lambda kv: -kv[1])]
    ctx = fin.get("gps_context_share", {})
    ctxs = [f"{names.get(k, k)}: {v:.1%}" for k, v in ctx.items()]
    return "; ".join(items), "; ".join(ctxs) or "ninguno"


# ------------------------------------------------------------------------------ findings.md
def write_findings_md(res: dict | None = None) -> None:
    d = _load()
    f = res or d["findings"]
    out = paths.output_dir()
    chosen = d["summary"]["chosen_model"]
    m = d["metrics"]
    es = f["event_study"]
    pt, ci = es["point"], es["ci"]
    ud = f["usage_drop"]
    bonus = f["bonus"]
    pers = {r["prev_late_bucket"]: r for r in bonus["persistence"]}
    pool_all = {n: _m(m, n, "pooled", "all") for n in SPECS}
    pool_new = {n: _m(m, n, "pooled", "new") for n in SPECS}
    fin = d["final"]
    reasons, ctx = _reasons_text(d)
    ch = lambda k, sub="todos": next(r for r in f["effects"] if r["feature"] == k and r["subset"] == sub)  # noqa: E731
    km = ch("gps_chg7v21_km")
    dl = d["ci"]
    gps_d = _ci(dl, "pay_gps_lgbm", "pooled", "d_recall", "all")
    gps_da = _ci(dl, "pay_gps_lgbm", "pooled", "d_auc", "all")
    gpsn_da = _ci(dl, "pay_gps_lgbm", "pooled", "d_auc", "new")
    sub = f["subgroup"]

    md = f"""# Hallazgos: del volante a la cuota (Victor)

> Documento confidencial (Ley 29733). Solo agregados; no identifica clientes ni rutinas.
> Generado con `{RERUN}` el {date.today().isoformat()}.

## 1. Veredicto sobre la hipotesis "el uso del vehiculo cae antes de dejar de pagar"

**Veredicto: parcialmente respaldada, pero demasiado debil para mejorar la prediccion.**

- Existe una señal en el sentido esperado: en las cuotas que llegaron a {config.DELAY_DAYS}+ dias de atraso, el uso
  diario (km por dia con señal) fue **{abs(pt['diff_pre7_1']) * 100:.0f} puntos porcentuales menor** que en las cuotas
  pagadas a tiempo durante la semana previa al vencimiento (positivas {pt['pos_pre7_1']:.2f} vs negativas
  {pt['neg_pre7_1']:.2f} respecto a su propia base; diferencia {pt['diff_pre7_1']:+.3f}, IC95%
  [{ci['diff_pre7_1'][0]:+.3f}, {ci['diff_pre7_1'][1]:+.3f}], incluye 0) y **{abs(pt['diff_due0_6']) * 100:.0f} pp menor en la
  semana del vencimiento** (diferencia {pt['diff_due0_6']:+.3f}, IC95% [{ci['diff_due0_6'][0]:+.3f}, {ci['diff_due0_6'][1]:+.3f}]).
  Es decir, la caida es mayormente **simultanea** al atraso, no un aviso claro con antelacion
  ({es['n_installments']} cuotas, {es['n_pos']} positivas).
- Univariado: el cambio de km de los ultimos 7 dias vs las 3 semanas previas tiene AUC {km['auc']:.3f}
  (IC95% {_fmt_ci(km['auc_lo'], km['auc_hi'])}; 0.5 = sin efecto); mediana {km['median_pos']:.3f} en positivos vs
  {km['median_neg']:.3f} en negativos. Un efecto real pero pequeño.
- Bandera "uso cayo 30% o mas": tasa de atraso {ud['todos']['rate_flag']:.1%} ({ud['todos']['n_flag']} casos) vs
  {ud['todos']['rate_noflag']:.1%} sin bandera (riesgo relativo {ud['todos']['rel_risk']:.2f}). Entre contratos con historial de
  pagos limpio la tasa es {ud['historial_limpio']['rate_flag']:.1%} vs {ud['historial_limpio']['rate_noflag']:.1%}, pero con solo
  {ud['historial_limpio']['pos_flag']} positivos: indicativo, no concluyente.
- **Valor predictivo incremental: no demostrado.** En el backtest walk-forward ({', '.join(d['summary']['test_folds'])}),
  recall@top20% pooled: pagos-LightGBM {pool_all['pay_lgbm'].recall:.3f} vs pagos+GPS {pool_all['pay_gps_lgbm'].recall:.3f}
  (Δ IC95% {_fmt_ci(*gps_d)}); AUC {pool_all['pay_lgbm'].auc:.3f} vs {pool_all['pay_gps_lgbm'].auc:.3f}
  (Δ IC95% {_fmt_ci(*gps_da)}). En "solo atrasos nuevos": AUC {pool_new['pay_lgbm'].auc:.3f} vs
  {pool_new['pay_gps_lgbm'].auc:.3f} (Δ IC95% {_fmt_ci(*gpsn_da)}). Solo GPS: recall {pool_all['gps_lgbm'].recall:.3f}
  (azar = 0.200) y AUC {pool_all['gps_lgbm'].auc:.3f}: hay informacion, pero no suma nada una vez conocido el historial de pagos
  (por ejemplo, la conduccion nocturna deja de discriminar cuando se controla el historial de pagos).
- Donde mas podria ayudar el GPS (contratos sin ninguna señal de alerta en pagos): {sub['n']} contrato-cortes con
  {sub['positives']} positivos; con tan pocos casos no se puede separar el efecto del azar.

Efecto univariado de las señales GPS clave (todas las filas de los cortes {', '.join(x.isoformat() for x in settings.ALL_FOLDS)}; "historial limpio" =
sin cuotas abiertas ni atrasos en las últimas 4 cuotas):

{_effects_table(f)}

## 2. Modelo y resultados

Modelo entregado: **{MODEL_LABEL[chosen]}** ({_choice_text(d)}). Entrenado con {fin['n_train']} contrato-cortes
observables. Cobertura: recall@top20% pooled {pool_all[chosen].recall:.3f} ({pool_all[chosen].captured:.0f} de
{pool_all[chosen].positives:.0f} atrasos), frente a {pool_all['rule_baseline'].recall:.3f} de la regla de pagos del equipo; el maximo
posible con 20% de contratos es {pool_all[chosen].max_recall:.3f}.

Honestidad: los modelos con y sin GPS empatan en el criterio principal; se entrega el mas simple. El archivo
`submission_alt_pay_gps.csv` contiene la version pagos+GPS (correlacion {fin['alt_corr']:.3f}; coincide en
{fin['alt_top20_overlap']:.0%} del top 20%) por si se prefiere esa variante.

## 3. Hallazgo bonus para la operacion de leasing

**La mora se vuelve pegajosa a partir de los 4 dias de atraso, no de los 7.** Probabilidad de que la cuota siguiente
llegue a {config.DELAY_DAYS}+ dias de atraso segun el atraso de la cuota anterior:

| Atraso de la cuota anterior | Prob. de {config.DELAY_DAYS}+ dias en la siguiente | Cuotas |
|---|---:|---:|
| a tiempo o adelantada | {pers['a_tiempo(<=0)']['rate_next_ge_delay']:.1%} | {pers['a_tiempo(<=0)']['n']} |
| 1 a 3 dias | {pers['1-3']['rate_next_ge_delay']:.1%} | {pers['1-3']['n']} |
| 4 a 6 dias | {pers['4-6']['rate_next_ge_delay']:.1%} | {pers['4-6']['n']} |
| {config.DELAY_DAYS}+ dias | {pers['7+']['rate_next_ge_delay']:.1%} | {pers['7+']['n']} |

Ademas, de los contratos que terminaron con atraso en los cortes de prueba, solo
{bonus['share_already_delinquent']:.0%} ya tenia una cuota abierta con {config.DELAY_DAYS}+ dias; el
{bonus['share_new_with_prior_lateness']:.0%} venia con atrasos menores ya visibles (1 a 6 dias) y apenas
{bonus['share_new_clean_history']:.0%} tenia un historial limpio. Recomendacion operativa: pasar la primera
gestion preventiva al dia 3 o 4 de atraso de **cualquier** cuota, en lugar de esperar al umbral de {config.DELAY_DAYS} dias.

## 4. Alertas y reglas de cobranza

Tiers: alto = top {config.TOP_FRAC:.0%} por probabilidad, medio = hasta el 50%, bajo = resto
({fin['tier_counts'].get('alto', 0)} / {fin['tier_counts'].get('medio', 0)} / {fin['tier_counts'].get('bajo', 0)} contratos).
Motivos principales (contratos en los que aparece cada familia entre sus 3 motivos): {reasons}.
Banderas de contexto GPS (fuera del score): {ctx}.

| Familia de motivo | Accion de cobranza recomendada |
|---|---|
""" + "\n".join(f"| {explain.FAMILY_ES[k]} | {v} |" for k, v in explain.ACTIONS.items()) + f"""

Todas las acciones son recomendaciones de gestion; ninguna sancion se aplica sin revision de una persona.

## 5. Limitaciones

- El recall@20% tiene un techo de {pool_all[chosen].max_recall:.2f} porque los atrasos son mas del 20% de los contratos
  (tasa base {pool_all[chosen].base_rate:.0%}); por eso se reporta tambien AUC y el maximo posible.
- El corte {settings.TEST_FOLDS[-1].isoformat()} tiene censura parcial (contratos con etiqueta desconocida excluidos).
- Las probabilidades reflejan la tasa base de entrenamiento ({fin['train_base_rate']:.1%}); el ranking es lo fiable,
  la calibracion para noviembre puede diferir.
- Solo 9 semanas de pagos y 61 dias de GPS: el efecto GPS no se puede descartar con mas datos.
"""
    (out / "findings.md").write_text(accent(md), encoding="utf-8")


# ------------------------------------------------------------------------------ RESULTS.md
def _robustness_section() -> str:
    """Aggregates of the rule-change stress test (``models/victor/stress_test.py``), if it was run."""
    path = paths.output_dir() / "stress" / "stress_results.csv"
    if not path.exists():
        return ("Aun no se ejecuto la prueba de robustez: `uv run python -m models.victor.stress_test` "
                "(escribe `$OUTPUT_DIR/stress/`).")
    r = pd.read_csv(path)
    ok = r[r["status"] != "BROKE"]
    lines = ["| Escenario | Que cambia | Folds de prueba | Positivos | Techo | Modelo pagos | Baseline | "
             "Δ recall [IC95%] | Variante GPS | Modelo elegido | s |",
             "|---|---|---|---:|---:|---|---|---|---|---|---:|"]
    for _, x in r.iterrows():
        if x["status"] == "BROKE":
            lines.append(f"| {x['scenario']} | {x['desc']} | ROTO | | | | | | | | {x['seconds']:.0f} |")
            continue
        n = int(x["positives"])
        lines.append(
            f"| {x['scenario']} | {x['desc']} | {str(x['test_folds_used']).replace('2026-', '').replace(';', ', ')} | {n} | "
            f"{x['ceiling']:.3f} | {x['recall_pay']:.3f} ({x['captured_pay']:.0f}/{n}) | "
            f"{x['recall_base']:.3f} ({x['captured_base']:.0f}/{n}) | "
            f"{x['d_recall_pay_vs_base']:+.3f} [{x['d_recall_pay_ci_lo']:+.3f}, {x['d_recall_pay_ci_hi']:+.3f}] | "
            f"{x['recall_gps']:.3f} ({x['captured_gps']:.0f}/{n}) | {x['chosen_model']} | {x['seconds']:.0f} |")
    dropped = ok[ok["test_folds_dropped"].notna()]
    loses = ok[ok["flags"].fillna("").str.contains("LOSES_TO_BASELINE")]
    switched = ok[ok["chosen_model"] != "pay_lgbm"]
    gps_best = ok.loc[ok["d_recall_gps_vs_pay"].idxmax()]
    lines += [
        "",
        f"- {len(r)} escenarios sobre datos reales ({len(r) - len(ok)} rotos, {len(loses)} en que el modelo pierde con la regla de "
        f"pagos). Δ recall del modelo vs regla de pagos: de {ok['d_recall_pay_vs_base'].min():+.3f} a "
        f"{ok['d_recall_pay_vs_base'].max():+.3f}; el IC95% pareado excluye 0 en "
        f"{int((ok['d_recall_pay_ci_lo'] > 0).sum())} de {len(ok)} (todos los atrasos).",
        "- Cortes que dejan de ser observables con la nueva regla (se descartan solos): "
        + (", ".join(f"{x.scenario} ({str(x.test_folds_dropped).replace('2026-', '').replace(';', ', ')})"
                     for x in dropped.itertuples()) or "ninguno") + ".",
        f"- Modelo elegido distinto al entregado: "
        + (", ".join(f"{x.scenario} -> {x.chosen_model}" for x in switched.itertuples()) or "ninguno")
        + f". Mayor ganancia de la variante GPS: {gps_best['scenario']} "
        f"({gps_best['d_recall_gps_vs_pay']:+.3f} [{gps_best['d_recall_gps_ci_lo']:+.3f}, "
        f"{gps_best['d_recall_gps_ci_hi']:+.3f}]).",
        "- Lectura: estas cifras son pooled sobre los cortes observables de cada escenario y sirven solo para comparar "
        "escenarios entre si. El titular conservador del proyecto sigue siendo el de los cortes 2026-10-04 y 2026-10-11 "
        "(recall@20% cercano a 0.60 contra 0.40 de la regla), no el pooled de 3 cortes.",
        "- Detalle por corte, variante \"solo atrasos nuevos\" y sensibilidad purgada en "
        "`$OUTPUT_DIR/stress/stress_summary.md`. Δ recall = modelo de pagos menos regla de pagos, pooled, todos los atrasos.",
    ]
    return "\n".join(lines)


def write_results_md() -> None:
    d = _load()
    f = d["findings"]
    chosen = d["summary"]["chosen_model"]
    fin = d["final"]
    m = d["metrics"]
    es = f["event_study"]
    pt, ci = es["point"], es["ci"]
    ud = f["usage_drop"]
    bonus = f["bonus"]
    reasons, ctx = _reasons_text(d)
    models_all = ["rule_baseline", "pay_logit", "pay_lgbm", "gps_logit", "gps_lgbm", "pay_gpschg_lgbm",
                  "pay_gps_logit", "pay_gps_lgbm"]
    pooled = {n: _m(m, n, "pooled", "all") for n in SPECS}
    km = next(r for r in f["effects"] if r["feature"] == "gps_chg7v21_km" and r["subset"] == "todos")
    gps_d = _ci(d["ci"], "pay_gps_lgbm", "pooled", "d_recall", "all")
    gps_da = _ci(d["ci"], "pay_gps_lgbm", "pooled", "d_auc", "all")
    pers = {r["prev_late_bucket"]: r for r in bonus["persistence"]}

    md = f"""# Resultados: Victor / pipeline pagos + GPS (LightGBM, backtest walk-forward)

Este archivo se genera con `{RERUN}`; solo contiene metricas agregadas y hallazgos genericos
(sin codigos de cliente ni de unidad, sin datos fila a fila, sin coordenadas).

## Resumen

| Campo | Valor |
|---|---|
| Autor / rama | Victor / `victor` |
| Fecha | {date.today().isoformat()} |
| Commit | `{_git_hash()}` (commit con el codigo del pipeline) |
| Notebook / script | `models/victor/` (paquete; comando unico: `{RERUN}`) |
| Version del dataset Kaggle | 2 |
| Modelo entregado | {MODEL_LABEL[chosen]} |

## Modelo

- Algoritmo e hiperparametros clave: LightGBM muy regularizado ({settings.LGBM_PARAMS['n_estimators']} arboles,
  learning_rate {settings.LGBM_PARAMS['learning_rate']}, {settings.LGBM_PARAMS['num_leaves']} hojas, profundidad maxima
  {settings.LGBM_PARAMS['max_depth']}, min_child_samples {settings.LGBM_PARAMS['min_child_samples']}, subsample
  {settings.LGBM_PARAMS['subsample']}, colsample {settings.LGBM_PARAMS['colsample_bytree']}, lambda L2
  {settings.LGBM_PARAMS['reg_lambda']}), promedio de {len(settings.SEEDS)} semillas. Seleccion de variables dentro del fold
  de entrenamiento (top {settings.TOP_K_PAY} por ganancia en modelos de pagos, top {settings.TOP_K_COMBINED} en los demas). Tambien se
  evaluan regresion logistica (winsorizada, estandarizada, C={settings.LOGIT_C}) y la regla determinista de `eval/README.md`.
- Como se maneja "sin señal GPS" (no es 0 km): la agregacion diaria produce una fila por unidad y dia incluso sin
  reportes (`has_signal = False`, metricas en NULL). Los promedios de uso se calculan solo sobre dias CON señal y la
  cobertura se modela explicitamente (share de dias sin señal, racha mas larga sin señal, dias desde la ultima señal,
  dias disponibles en la ventana).
- Como se trata `Refinanciada` (no es impaga): nunca es etiqueta positiva por si sola (etiqueta 0) y como feature
  solo se reconoce cuando la cuota siguiente ya tenia un pago al corte; no cuenta como atraso.
- Etiqueta: contrato = 1 si alguna cuota que vence en (corte, corte + {config.HORIZON_DAYS}] llega a {config.DELAY_DAYS}+ dias de atraso
  (completada con atraso >= umbral, o abierta al 2026-11-01 con vencimiento + umbral <= 2026-11-01); 0 si todas
  son negativas conocidas; contratos con cuotas de etiqueta desconocida (censura) se excluyen.
- Distancia diaria: suma de deltas positivos del odometro entre puntos consecutivos, descartando saltos fisicamente
  imposibles (> 130 km/h por el tiempo transcurrido + 3 km) y reinicios; si no hay odometro o el dia supera
  1000 km, se usa la suma de `distance_km` de los segmentos de conduccion. "En movimiento" = velocidad > 3 km/h
  (`ignition` no se usa por ser poco confiable). Conduccion nocturna = 22:00-05:00 hora de Lima.

## Features

| Grupo | Features | Ventana | Usa GPS / pagos |
|---|---|---|---|
| Atraso vigente | cuotas abiertas, antiguedad maxima y suma de atraso de cuotas abiertas, abiertas con {config.DELAY_DAYS}+ dias | al corte | pagos |
| Historial de atraso | media/max/desv. de atraso, share de cuotas con >= 1 y >= {config.DELAY_DAYS} dias, cuotas tardias en las ultimas 4, semanas desde el ultimo pago a tiempo | historico al corte | pagos |
| Tendencia de pago | ultimo atraso, ultimo - media, diferencia de las dos ultimas, media de las 3 ultimas | historico al corte | pagos |
| Forma de pago | dias hasta el primer pago (media/max/ultimo), pagos parciales abiertos, cuotas fraccionadas completadas, pagos adelantados de la ventana, dia de vencimiento | al corte | pagos |
| Uso del vehiculo | km/dia, horas de conduccion, horas activas, viajes, dias trabajados, velocidad, ralenti, horario | 7, 14 y 28 dias previos (dias con señal) | GPS |
| Cambio de uso | cociente ultimos 7 dias / 3 semanas previas (km, horas, viajes, dias trabajados), 14 vs 14, 3 vs 28 | 7 vs 21, 14 vs 14, 3 vs 28 | GPS |
| Cobertura | share de dias sin señal, racha sin señal, dias desde la ultima señal, banderas de disponibilidad | 7, 14 y 28 dias | GPS |
| Conduccion | eventos bruscos por 100 km, share nocturno, velocidad maxima, eventos del dispositivo (manipulacion, bateria) | 7, 14 y 28 dias | GPS |

Confirmacion de corte temporal (ninguna feature usa informacion posterior al corte): [x] si. Pagos censurados al
as-of (una cuota completada despues del corte cuenta como abierta; `n_payments` no se usa); GPS solo de los dias
anteriores al as-of. Tests en `tests/test_victor_leakage.py`.

## Validacion (protocolo de `eval/README.md`)

Walk-forward: cada corte de prueba se entrena solo con cortes anteriores (los dos domingos de septiembre
{', '.join(x.isoformat() for x in settings.TRAIN_ONLY_FOLDS)} se usan solo para entrenar). Nunca KFold aleatorio.

{_base_rate_table(d)}

### Tabla del template (modelo entregado vs baseline de pagos del equipo)

{_template_table(d, chosen)}

### Comparacion de modelos (pooled, todos los atrasos)

{_pool_table(d, 'all', models_all)}

IC95% por bootstrap sobre contratos (1000 remuestreos, un contrato lleva todas sus filas de cortes).

### Comparacion de modelos (pooled, solo atrasos nuevos)

Excluye contratos que ya tenian una cuota abierta con {config.DELAY_DAYS}+ dias de atraso al corte.

{_pool_table(d, 'new', models_all)}

### recall@top20% por corte (capturados / positivos)

{_fold_table(d, 'all', models_all)}

### AUC por corte

{_fold_table(d, 'all', models_all, 'auc')}

### Sensibilidad: entrenamiento purgado (sin etiquetas del futuro)

Solo se entrena con cortes cuyas etiquetas ya eran completamente conocidas en la fecha de prueba (corte + {config.HORIZON_DAYS} + {config.DELAY_DAYS} dias).
Con muy poco entrenamiento los modelos se mantienen: el resultado no depende de esa filtracion suave.

{_purged_table(d)}

## Robustez ante cambios de regla

Millennium anuncio que cambiara una regla de la dinamica durante el evento. `models/victor/stress_test.py` reejecuta el
backtest completo (etiquetas, features, folds, modelos) con la regla cambiada, sobre los datos reales: umbral de atraso
(5/7/10/14 dias), horizonte (7/14/21), fraccion gestionada (10-30%), combinaciones, `Refinanciada` como impaga, pago
parcial como atraso, minimo de 4 cuotas de historial y cortes una semana antes. Cada fila se compara con la regla de pagos
y con la variante pagos+GPS.

{_robustness_section()}

## Explicacion para cobranzas

- Señales principales (en lenguaje de negocio): atraso vigente de cuotas abiertas, historial de demora al pagar y
  empeoramiento reciente. Contratos en los que cada familia aparece entre sus 3 motivos: {reasons}.
- Motivo y accion de cobranza propuestos por alerta: motivos desde los 3 mayores aportes SHAP positivos (TreeExplainer,
  promedio de semillas), uno por familia, redactados en español; la accion sale de la familia de mayor prioridad
  y el tier (alto = top {config.TOP_FRAC:.0%}, medio hasta 50%, bajo = resto: {fin['tier_counts']}). Banderas de contexto GPS
  (uso cayo >= 40% o >= 2 dias sin señal, fuera del score): {ctx}. Las acciones son recomendaciones: ninguna
  sancion sin revision humana.

## Notas

- **Hipotesis (usa el GPS antes del atraso): parcialmente respaldada, sin valor predictivo incremental.** En cuotas con
  {config.DELAY_DAYS}+ dias de atraso el uso diario fue {abs(pt['diff_pre7_1']) * 100:.0f} pp menor en la semana previa al vencimiento
  (IC95% [{ci['diff_pre7_1'][0]:+.3f}, {ci['diff_pre7_1'][1]:+.3f}]) y {abs(pt['diff_due0_6']) * 100:.0f} pp menor en la semana del vencimiento
  (IC95% [{ci['diff_due0_6'][0]:+.3f}, {ci['diff_due0_6'][1]:+.3f}]): la caida es mas simultanea que anticipada. AUC
  univariado del cambio de km (7 vs 21 dias) = {km['auc']:.3f} {_fmt_ci(km['auc_lo'], km['auc_hi'])}. Bandera "uso cayo >= 30%":
  tasa de atraso {ud['todos']['rate_flag']:.1%} vs {ud['todos']['rate_noflag']:.1%}. Agregar GPS al modelo de pagos cambia el recall@20% pooled en
  {pooled['pay_gps_lgbm'].recall - pooled['pay_lgbm'].recall:+.3f} (IC95% {_fmt_ci(*gps_d)}) y el AUC en
  {pooled['pay_gps_lgbm'].auc - pooled['pay_lgbm'].auc:+.3f} (IC95% {_fmt_ci(*gps_da)}).
- Solo GPS: recall@20% {pooled['gps_lgbm'].recall:.3f} (azar 0.200), AUC {pooled['gps_lgbm'].auc:.3f}; hay información, pero no suma nada
  una vez conocido el historial de pagos (p. ej., la conduccion nocturna deja de discriminar entre contratos con historial limpio).
- Decision del modelo: {_choice_text(d)}. Los modelos logisticos se reportan como referencia; el entregable
  usa LightGBM para poder explicar con SHAP TreeExplainer. Los empates en el criterio principal se resuelven por
  simplicidad, por eso el modelo entregado no usa GPS. La variante pagos+GPS se entrega como archivo alterno.
- **Hallazgo bonus**: la mora se vuelve pegajosa desde los 4 dias de atraso. Probabilidad de que la cuota siguiente llegue
  a {config.DELAY_DAYS}+ dias: {pers['a_tiempo(<=0)']['rate_next_ge_delay']:.1%} si la anterior fue a tiempo, {pers['1-3']['rate_next_ge_delay']:.1%} si se atraso 1-3 dias,
  {pers['4-6']['rate_next_ge_delay']:.1%} si 4-6 dias y {pers['7+']['rate_next_ge_delay']:.1%} si {config.DELAY_DAYS}+ dias. Solo {bonus['share_already_delinquent']:.0%} de los atrasos de
  prueba ya tenia una cuota abierta con {config.DELAY_DAYS}+ dias; {bonus['share_new_with_prior_lateness']:.0%} venia con atrasos menores visibles y
  {bonus['share_new_clean_history']:.0%} con historial limpio. Conviene adelantar la gestion preventiva al dia 3-4.
- Limitaciones: el recall@20% tiene un techo de {pooled[chosen].max_recall:.2f} (tasa base ~{pooled[chosen].base_rate:.0%}); el corte
  {settings.TEST_FOLDS[-1].isoformat()} tiene censura parcial; probabilidades calibradas a la tasa base de entrenamiento
  ({fin['train_base_rate']:.1%}); pocos datos (9 semanas de pagos, 61 dias de GPS) y folds que comparten contratos.
- Reglas de negocio parametrizadas en `eval/config.py`: [x] si (umbral {config.DELAY_DAYS} dias, horizonte {config.HORIZON_DAYS} dias, top
  {config.TOP_FRAC:.0%}, cortes). Cambiar una regla es editar esa linea y volver a ejecutar `{RERUN}`.
"""
    from . import installment
    md += installment.results_markdown()
    REPO_RESULTS.write_text(accent(md), encoding="utf-8")
