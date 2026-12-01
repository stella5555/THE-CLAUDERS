"""Streamlit page added in v013: "Impacto en cobranza" (business-impact calculator).

Capture rates are REAL backtest aggregates (``impact.py``). Every S/ figure comes from assumptions the user types:
nothing is prefilled, nothing about the effect of a contact on delinquency is measured, and the formulas are shown.
No per-contract view: the page works on portfolio aggregates only.
"""
from __future__ import annotations

import streamlit as st

from models.victor.app import charts_playbook, impact

PAGE_IMPACT = "10. Impacto en cobranza"
KIND_LABEL = {
    "e1": {"modelo": "Modelo (pagos, LightGBM)", "referencia": "Regla de pagos actual", "azar": "Al azar"},
    "e2": {"modelo": "Modelo por cuota (E2)", "referencia": "Score de contrato (E1) replicado", "azar": "Al azar"},
}
ASSUMPTION_TAG = "supuesto a validar en piloto"


def _soles(x: float) -> str:
    return f"S/ {x:,.0f}"


def _pct(x: float) -> str:
    return f"{x:.1%}"


def _num(x: float) -> str:
    return f"{x:,.1f}"


def _inputs() -> dict:
    st.subheader("1. Tu cartera y tu capacidad")
    deliv = st.radio("Entregable", ["e1", "e2"], horizontal=True, key="imp_deliv",
                     format_func=lambda k: "Entregable 1: por contrato" if k == "e1" else "Entregable 2: por cuota")
    c1, c2, c3 = st.columns(3)
    default_units = 498 if deliv == "e1" else 702
    units = c1.number_input("Contratos a gestionar por corte semanal" if deliv == "e1"
                            else "Cuotas a gestionar por corte (351 contratos x 2 cuotas)",
                            min_value=10, max_value=100_000, value=default_units, step=1, key=f"imp_units_{deliv}",
                            help="498 = contratos del Excel de Millennium; 702 = filas de la plantilla del Entregable 2")
    if deliv == "e1":
        cap_pct = c2.slider("Capacidad de contacto por semana (% de contratos)", int(impact.E1_MIN_CAPACITY * 100),
                            int(impact.E1_MAX_CAPACITY * 100), 20, 1, key="imp_cap",
                            help="Solo hay puntos reales del backtest entre 10% y 30%: no se extrapola fuera")
    else:
        cap_pct = c2.slider("Capacidad de contacto por semana (% de cuotas)", 20, 30, 20, 1, key="imp_cap_e2",
                            disabled=True, help="El backtest conservador del Entregable 2 solo existe en el 20%")
    base_default = impact.e1_base_rate() if deliv == "e1" else impact.e2_base_rate()
    base_pct = c3.number_input("Tasa base de atrasos 7+ (%)", min_value=1.0, max_value=99.0,
                               value=round(base_default * 100, 1), step=0.5, key=f"imp_base_{deliv}",
                               help=f"Backtest: {impact.E1_CONS_MODEL[1]}/{impact.E1_CONS_CONTRACT_FOLDS} contrato-cortes (E1) "
                                    f"y {impact.E2_CONS_MODEL[1]}/{impact.E2_CONS_INSTALLMENTS} cuotas (E2). "
                                    "Cámbiala si tu cartera de hoy es distinta.")
    return {"deliv": deliv, "units": int(units), "capacity": cap_pct / 100, "base": base_pct / 100}


def _reach_block(r: impact.Reach, deliv: str) -> None:
    lab = KIND_LABEL[deliv]
    unit = "contratos" if deliv == "e1" else "cuotas"
    st.subheader("2. Atrasos alcanzados por corte (medido en el backtest)")
    m = st.columns(4)
    m[0].metric(f"{unit.capitalize()} contactados", r.contacts, help="ceil(capacidad x total), igual que la métrica oficial")
    m[1].metric("Atrasos esperados en la ventana de 14 días", _num(r.expected_delinquencies),
                help="total x tasa base: no es un conteo de atrasos nuevos por semana")
    m[2].metric("Techo", _num(r.ceiling_reached), help=f"min(contactados, atrasos): ninguna regla alcanza más ({_pct(r.ceiling_rate)})")
    m[3].metric("Ventaja del modelo frente a la regla", f"{r.extra_vs_reference:+.1f} atrasos",
                help=f"{lab['modelo']} menos {lab['referencia'].lower()}")

    cols = st.columns(3)
    for col, kind in zip(cols, impact.KINDS):
        with col:
            st.metric(f"{lab[kind]}: atrasos alcanzados", f"{_num(r.reached[kind])} de {_num(r.expected_delinquencies)}",
                      delta=f"captura {_pct(r.capture[kind].rate)}", delta_color="off")
            st.caption(f"Precisión (alertas que sí fueron atraso): **{_pct(r.precision[kind])}**  \n"
                       f"Fuente: {r.capture[kind].source}")
    if deliv == "e1":
        st.plotly_chart(charts_playbook.impact_curve_chart(impact.e1_knots(), r.capacity), width="stretch")
        st.caption("Rombos: cifra conservadora real al 20% (cortes del 4 y 11 de octubre). Círculos: puntos reales pooled de "
                   "3 cortes (el del 18 de octubre es optimista y no hay cifra conservadora para esas capacidades). "
                   "Entre puntos se interpola en línea recta; desde el origen hasta el 10% es una aproximación.")
    else:
        st.caption("Entregable 2: backtest conservador de los cortes del 4 y 11 de octubre, 1 526 cuotas, 229 atrasos. "
                   "La referencia es el score de contrato replicado a ambas cuotas, no la regla de pagos; las dos "
                   "cuotas de un contrato reciben casi el mismo puntaje, por eso la ventaja es pequeña.")
    st.caption("La regla de pagos es el sustituto local de lo que hoy hace cobranzas (Millennium dijo que evalúa a los clientes cuando "
               "empiezan a caer en mora); su prototipo no se conoce. Los resultados son por corte semanal: se vuelve a puntuar cada semana.")


def _needed_block(units: int, deliv: str) -> None:
    st.subheader("3. ¿Cuántos contactos para llegar al X% de los atrasos?")
    if deliv == "e2":
        st.info("Solo hay un punto real para el Entregable 2 (20% de las cuotas): no se calcula la curva inversa.")
        return
    target = st.slider("Meta: % de atrasos alcanzados", 20, 80, 60, 1, key="imp_target") / 100
    need = impact.contacts_needed(units, target)
    lab = KIND_LABEL["e1"]
    cols = st.columns(3)
    for col, kind in zip(cols, impact.KINDS):
        n = need[kind]
        with col:
            if n is None:
                col.metric(f"{lab[kind]}", "fuera del rango real",
                           help=f"Solo hay puntos hasta 30% de contratos ({_pct(impact.curve_max_target(kind))} de captura): no se extrapola")
            else:
                col.metric(f"{lab[kind]}", f"{n} contactos", delta=f"{n / units:.0%} de la cartera", delta_color="off")
    st.caption("Se invierte la misma curva de arriba. Bajo el 20% de captura la curva sale del origen en línea recta (aproximación); "
               "por encima de 30% de contratos contactados no hay puntos reales y no se calcula.")


def _money_block(r: impact.Reach, deliv: str) -> None:
    st.subheader("4. Dinero: solo con tus supuestos")
    st.warning("Todo lo de esta sección es un **supuesto**, no un resultado medido. El historial no registra contactos: "
               "no sabemos cuántos atrasos evita una llamada. Ese número es lo que mediría el piloto de la página 9. "
               "Mientras no ingreses supuestos, no se muestra ningún monto en soles.")
    c1, c2, c3 = st.columns(3)
    cost = c1.number_input(f"Costo por contacto (S/) — {ASSUMPTION_TAG}", min_value=0.0, value=0.0, step=1.0, key="imp_cost",
                           help="Millennium no ha publicado su costo de contacto; 0 = no ingresado")
    pct = c2.number_input(f"% de atrasos contactados que se evitan — {ASSUMPTION_TAG}", min_value=0.0, max_value=100.0,
                          value=0.0, step=1.0, key="imp_prev",
                          help="Por defecto 0 a propósito: ningún comparable publica este efecto. 0 = no ingresado")
    loss = c3.number_input(f"Costo de un atraso de 7+ días (S/) — {ASSUMPTION_TAG}", min_value=0.0, value=0.0, step=10.0,
                           key="imp_loss", help="Cuánto le cuesta a la financiera cada atraso 7+ (gestión, mora, recuperación). 0 = no ingresado")

    mo = impact.money(r, cost or None, (pct / 100) or None, loss or None)
    lab = KIND_LABEL[deliv]
    if mo.contact_cost is None and mo.prevented is None and mo.break_even_pct is None:
        st.info("Ingresa al menos el costo por contacto para ver el costo semanal de contactar; con el costo de un atraso ves el punto de "
                "equilibrio; con el % evitado ves la pérdida evitada.")
    if mo.contact_cost is not None:
        st.metric("Costo de contactar por corte", _soles(mo.contact_cost),
                  help=f"{r.contacts} contactos x S/ {cost:,.2f} (supuesto)")
    if mo.break_even_pct is not None:
        be = mo.break_even_pct
        st.markdown("**Punto de equilibrio** (no supone ningún efecto: dice cuánto debería evitar un contacto para pagarse)")
        cols = st.columns(3)
        for col, kind in zip(cols, impact.KINDS):
            if kind in be:
                col.metric(lab[kind], f"{be[kind]:.1%}" if be[kind] <= 1 else "más de 100%",
                           help="Si es más de 100%, ni evitando todos los atrasos alcanzados se paga el contacto")
    if mo.prevented is not None and mo.avoided_loss is not None:
        rows = []
        for kind in impact.KINDS:
            rows.append({"Criterio": lab[kind], "Atrasos alcanzados": round(r.reached[kind], 1),
                         "Atrasos evitados (supuesto)": round(mo.prevented[kind], 1),
                         "Pérdida evitada (S/)": round(mo.avoided_loss[kind]),
                         "Resultado neto (S/)": round(mo.net[kind]) if mo.net is not None else None})
        st.dataframe(rows, hide_index=True, width="stretch")
        if mo.incremental_vs_reference is not None:
            st.metric(f"Ventaja del modelo frente a: {lab['referencia'].lower()}", _soles(mo.incremental_vs_reference),
                      help="Mismo número de contactos, así que el costo de contactar es igual: la diferencia viene solo de a quién se llama")
        st.caption("Resultado condicionado a tus tres supuestos; ninguno está medido. La comparación entre criterios es más sólida que el nivel absoluto: "
                   "los tres contactan al mismo número de personas, solo cambia a quién.")
    elif pct and not loss:
        st.info("Falta el costo de un atraso de 7+ días para valorar los atrasos evitados.")
    with st.expander("Fórmulas (visibles a propósito)", expanded=True):
        for name, f in impact.FORMULAS:
            st.markdown(f"- **{name}:** `{f}`")


LIMITS = (
    "Las tasas de captura son del backtest histórico (cortes del 4 y 11 de octubre, más puntos pooled de 3 cortes); la cartera de noviembre puede comportarse distinto.",
    "No medimos que contactar reduzca la mora: el historial no tiene registro de contactos. El % evitado es tuyo, no nuestro.",
    "No conocemos el costo real de un contacto ni el de un atraso 7+ en Millennium: no inventamos ninguno.",
    "El techo de recall con 20% de contratos es cercano a 0.68 porque ~29% de los contratos cae en atraso: por eso se reporta también precisión.",
    "La página trabaja con agregados de cartera; no muestra contratos ni datos de clientes.",
)


def page_impacto() -> None:
    st.header("Impacto en cobranza")
    st.caption("Calculadora de negocio. Las tasas de captura son agregados REALES del backtest walk-forward; todo monto en soles "
               "depende de supuestos que escribes tú. Nada de esta página se presenta como efecto medido.")
    cfg = _inputs()
    r = impact.weekly_reach(cfg["units"], cfg["capacity"], cfg["base"], cfg["deliv"])
    _reach_block(r, cfg["deliv"])
    _needed_block(cfg["units"], cfg["deliv"])
    _money_block(r, cfg["deliv"])
    with st.expander("Qué NO decimos (límites de la evidencia)"):
        for item in LIMITS:
            st.markdown(f"- {item}")
