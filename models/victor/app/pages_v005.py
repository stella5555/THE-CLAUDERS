"""Streamlit pages added in v005: the "aportes extra" from the Mexican comparables research.

Source labels follow ``Mexico lecciones para Millennium.md``: [V] read on the source page with a
browser, [SR] the company's own claim. Everything here is a PROPOSAL to validate in a pilot: no effect
of contact or of flexibility on delinquency is measured or assumed.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from models.victor.app import charts, charts_playbook, findings_data, playbook, scoring

PAGES_V005 = ["6. Playbook día 1-7", "7. Simulador de cuota flexible", "8. Riesgo en aumento",
              "9. Piloto y equidad"]
PROPOSAL_NOTE = ("Propuesta a validar con un piloto: los datos históricos no registran contactos, así que no "
                 "prueban que contactar o flexibilizar reduzca la mora.")
LIMITS = (
    "No hay mora ni recovery publicados por ningún comparable mexicano: no afirmamos que alguno \"tenga X% de mora\".",
    "No afirmamos que la flexibilidad o el contacto temprano reduzcan la mora: es práctica documentada, sin efecto "
    "medido en las fuentes. Es la hipótesis del piloto.",
    "La tabla de descuentos de Galgo es de moto y de crédito (propiedad al final), no de leasing de autos.",
    "Ni la ley ni el costo de recuperar un vehículo en Perú fueron investigados: validar con el equipo legal.",
)


# ----------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Calculando la curva de captura (backtest sobre la población ficticia)...")
def get_capture(_p: scoring.Portfolio, real: bool) -> playbook.CaptureCurve:
    return playbook.capture_curve(_p)


@st.cache_resource(show_spinner="Recalculando el puntaje de la semana anterior con el mismo pipeline...")
def get_previous_week(_p: scoring.Portfolio, real: bool):
    return playbook.previous_week(_p)


# ----------------------------------------------------------------------------- helpers
def _paint(df: pd.DataFrame, cols: list[str]):
    def paint(v):
        key = str(v).lower()
        return (f"background-color:{charts.TIER_BG[key]};color:{charts.TIER_COLORS[key]};font-weight:600"
                if key in charts.TIER_BG else "")
    return df.style.map(paint, subset=cols)


def _limits() -> None:
    with st.expander("Qué NO decimos (límites de la evidencia)"):
        for item in LIMITS:
            st.markdown(f"- {item}")


def render_templates(p: scoring.Portfolio, code: str | None, key: str) -> None:
    """The three WhatsApp templates. With ``code`` they are filled for that contract; otherwise they
    show placeholders. Names and amounts are not in the data, so they stay as placeholders."""
    pct, weeks = st.session_state.get("offer_params", (None, None))     # set by the simulator page
    ctx = (playbook.context_for_contract(p, code, pct or None, weeks if pct else None)
           if code else playbook.TemplateContext())
    chosen = playbook.template_key_for(ctx.dias_atraso) if code else None
    if code:
        txt = (f"Regla de selección para **{code}** ({ctx.dias_atraso or 0} días de atraso): "
               + (f"**{playbook.TEMPLATE_TITLES[chosen]}**." if chosen else "al día, no requiere mensaje."))
        st.markdown(txt)
    tabs = st.tabs([("(sugerido) " if k == chosen else "") + playbook.TEMPLATE_TITLES[k] for k in playbook.TEMPLATE_KEYS])
    for tab, k in zip(tabs, playbook.TEMPLATE_KEYS):
        with tab:
            st.caption(f"Se usa con: {playbook.TEMPLATE_RULE[k]}")
            st.text_area("Borrador", playbook.render_template(k, ctx), height=230, key=f"tpl_{key}_{k}")
    st.caption("Sin amenazas ni sanciones; siempre hay tres salidas claras (pagar, pausar, hablar con un asesor); "
               "el remitente se identifica; no se menciona puntaje ni ubicación (Ley 29733). El gestor revisa y "
               "completa los datos entre corchetes antes de enviar. Referencia de buena práctica: Galgo exige "
               "identificar claramente al despacho de cobranza [V].")


# ----------------------------------------------------------------------------- A + B + D
def page_playbook(p: scoring.Portfolio, code: str, real: bool) -> None:
    st.header("Playbook día 1-7")
    st.caption(PROPOSAL_NOTE)

    st.subheader("Por qué el día 4")
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(charts.sticky_bar(findings_data.STICKY), width="stretch")
    with right:
        st.markdown("Probabilidad de que la **siguiente** cuota llegue a 7+ días, según el atraso de la anterior "
                    "(datos propios, RESULTS.md).")
        st.markdown("- Del tramo 1-3 al 4-6 días la probabilidad pasa de **7.3% a 29.1%**: se multiplica por 4.\n"
                    "- Galgo activa la cobranza por WhatsApp desde el primer atraso [V]: contactar temprano es "
                    "práctica de mercado.\n"
                    "- Lo que aportamos es **a quién** priorizar cuando la capacidad es limitada.")

    st.subheader("Escalera diaria")
    ladder = playbook.ladder_frame(p)
    cols = st.columns(len(playbook.LADDER))
    for col, stage in zip(cols, playbook.LADDER):
        n = int((ladder["etapa"] == stage.key).sum())
        with col:
            st.metric(f"{stage.label}: contratos hoy", n,
                      help="Contratos cuya cuota abierta más antigua está en este tramo")
            st.markdown(f"**{stage.action}**  \nResponsable: {stage.owner}  \nCosto de contacto: {stage.contact_cost}  \n"
                        f"P(siguiente cuota a 7+ días) si el atraso queda en este tramo: **{playbook.stickiness(stage):.1f}%**")
    st.caption("Dentro de cada tramo, los contratos van ordenados por la probabilidad del modelo (arriba, primero). "
               "El costo de contacto es cualitativo: no tenemos los costos reales de Millennium.")
    tabs = st.tabs([s.label for s in playbook.LADDER])
    for tab, stage in zip(tabs, playbook.LADDER):
        with tab:
            d = ladder[ladder["etapa"] == stage.key]
            if d.empty:
                st.write("Ningún contrato en este tramo hoy.")
                continue
            view = pd.DataFrame({"Orden": range(1, len(d) + 1), "Contrato": d["codigo_cliente"],
                                 "Días de atraso": d["dias_atraso"].astype(int),
                                 "Prob. (%)": (d["probabilidad"] * 100).round(1), "Nivel": d["tier"],
                                 "Motivo 1": d["motivo_1"]}).reset_index(drop=True)
            st.dataframe(_paint(view, ["Nivel"]), hide_index=True, width="stretch", height=min(320, 40 + 36 * len(view)),
                         column_config={"Prob. (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f")})

    st.subheader("Si solo puedo contactar N contratos esta semana")
    total = len(p.alerts)
    n = st.slider("Contratos que puedo contactar", 1, total, max(1, round(0.2 * total)), key="capacity_n")
    share = n / total
    ref = playbook.conservative_top20()
    pooled = playbook.real_top20()
    if real:
        st.info("Modo datos reales: no se recalcula la curva (el modelo guardado se entrenó con esos mismos datos y "
                "la curva sería optimista). Se muestran solo los agregados del backtest.")
    else:
        cc = get_capture(p, real)
        k = round(share * cc.n_contracts)
        row = cc.curve.iloc[min(k, len(cc.curve) - 1)]
        c1, c2, c3 = st.columns(3)
        c1.metric("Atrasos cubiertos: ranking del modelo", f"{row['modelo']:.1f} de {cc.n_positive}",
                  delta=f"{row['modelo'] / cc.n_positive:.0%}", delta_color="off")
        c2.metric("Atrasos cubiertos: regla de pagos", f"{row['regla']:.1f} de {cc.n_positive}",
                  delta=f"{row['regla'] / cc.n_positive:.0%}", delta_color="off")
        c3.metric("Ventaja del modelo", f"{row['modelo'] - row['regla']:+.1f} atrasos",
                  help=f"Al azar cubriría {row['azar']:.1f}")
        st.plotly_chart(charts_playbook.capture_chart(cc.curve, cc.n_positive, share, ref), width="stretch")
        st.caption(f"Curva calculada sobre la población FICTICIA ({cc.n_contracts} contratos con etiqueta conocida, "
                   f"{cc.n_positive} atrasos), re-puntuando al {cc.as_of.date()} con el mismo pipeline y comparando con "
                   f"los atrasos que ocurrieron después. Es ilustrativa: la cifra que respalda el pitch es el backtest real.")
    st.success(f"Backtest real, cortes 4 y 11 de octubre ({ref['modelo'][1]} atrasos), contactando el 20% de los contratos: "
               f"el modelo cubre **{ref['modelo'][2]:.1%}** ({ref['modelo'][0]}/{ref['modelo'][1]}) frente a "
               f"**{ref['regla'][2]:.1%}** ({ref['regla'][0]}/{ref['regla'][1]}) de la regla de pagos (AUC 0.878-0.886). "
               f"Con los 3 cortes juntos (secundario): {pooled['modelo'][2]:.3f} frente a {pooled['regla'][2]:.3f}.")
    with st.expander(f"Lista de contacto de esta semana: top {n} por el modelo"):
        st.dataframe(_paint(playbook.contact_list(p, n), ["Nivel"]), hide_index=True, width="stretch", height=320)

    st.subheader(f"Del motivo a la acción: {code}")
    plan = playbook.reason_actions(p, code)
    if plan.empty:
        st.write("Sin señales de riesgo relevantes: recordatorio automático.")
    else:
        st.dataframe(plan, hide_index=True, width="stretch")
        st.caption("Solo señales que el sistema observa: historial de pagos (puntaje) y banderas GPS de uso y de señal "
                   "(contexto, fuera del puntaje).")
    st.markdown("**Preguntar en el contacto** (causas que los datos no ven)")
    st.dataframe(pd.DataFrame(playbook.UNOBSERVED_CAUSES).rename(columns={
        "causa": "Posible causa", "preguntar": "Preguntar", "si_se_confirma": "Si el cliente lo confirma",
        "precedente": "Precedente en el mercado"}), hide_index=True, width="stretch")
    st.caption(playbook.UNOBSERVED_NOTE)
    with st.expander("Mapa completo: familia de motivo -> acción"):
        from models.victor import explain
        st.dataframe(pd.DataFrame([{"Familia": explain.FAMILY_ES.get(f, f), "Acción base": explain.ACTIONS[f],
                                    "Siguiente paso": nxt, "Responsable": who}
                                   for f, (who, nxt) in playbook.FAMILY_PLAY.items()]),
                     hide_index=True, width="stretch")

    st.subheader("Mensajes de WhatsApp")
    render_templates(p, None, "playbook")
    _limits()


# ----------------------------------------------------------------------------- C
def page_simulador(p: scoring.Portfolio, code: str) -> None:
    st.header("Simulador de cuota flexible")
    st.caption("No pedimos cobrar más: pedimos decidir mejor cuándo ayudar. " + PROPOSAL_NOTE)

    prob_sel = float(p.alert(code)["probabilidad"])
    c1, c2, c3, c4 = st.columns(4)
    fee = c1.number_input("Cuota semanal (S/)", 50.0, 5000.0, 350.0, step=10.0, key="sim_fee",
                          help="Valor de ejemplo ficticio; poner la cuota real de Millennium")
    disc = c2.slider("Descuento sobre la cuota (%)", 0, 30, 10, key="sim_discount",
                     help="Rango de referencia del mercado: Galgo 10-30% según actividad [V]")
    weeks = c3.slider("Semanas de la oferta", 1, 8, 2, key="sim_weeks")
    cost = c4.number_input("Costo de un atraso (S/)", 1.0, 20000.0, 600.0, step=50.0, key="sim_delay_cost",
                           help="SUPUESTO ilustrativo, no es un dato de Millennium")
    st.warning("El costo de un atraso (S/ 600) es un **supuesto ilustrativo**: reemplázalo con el costo real "
               "(gestión, capital inmovilizado, pérdida esperada). La cuota de ejemplo también es ficticia.")
    mode = st.radio("Probabilidad de atraso del contrato", [f"Contrato seleccionado ({code}: {prob_sel:.1%})", "Manual"],
                    horizontal=True, key="sim_mode")
    prob = prob_sel if mode.startswith("Contrato") else st.slider("Probabilidad (%)", 1, 99, 30, key="sim_prob") / 100

    st.session_state["offer_params"] = (disc, weeks)       # widget keys are dropped off-page: keep a copy
    be = playbook.break_even(fee, disc, weeks, cost, prob)
    st.latex(r"C = S \times d \times w \qquad \Delta^{*} = \frac{C}{L} \qquad "
             r"\text{la oferta se paga sola si } \Delta \cdot L \ge C")
    st.caption("S = cuota semanal, d = descuento, w = semanas, L = costo de un atraso, "
               "Δ = reducción de la probabilidad de atraso que logra la oferta.")
    k1, k2, k3 = st.columns(3)
    k1.metric("Costo de la oferta (C)", f"S/ {be.offer_cost:,.0f}")
    k2.metric("Reducción necesaria (Δ*)", f"{be.delta_pp * 100:.1f} pp",
              help="Puntos porcentuales de probabilidad de atraso que la oferta debe quitar para pagarse")
    k3.metric("Como parte del riesgo actual", f"{be.relative:.0%}" if be.relative is not None else "n/a")
    if be.feasible:
        st.info(f"Para pagarse, la oferta tendría que bajar la probabilidad de atraso de {prob:.1%} a "
                f"{prob - be.delta_pp:.1%}. **Efecto a validar en piloto**: no sabemos si la oferta lo logra.")
    else:
        st.error(f"Con estos parámetros la oferta no puede pagarse sola: Δ* ({be.delta_pp:.1%}) supera todo el riesgo "
                 f"del contrato ({prob:.1%}). Bajar el descuento o las semanas, o ofrecerla a contratos de más riesgo.")
    st.plotly_chart(charts_playbook.break_even_chart(fee, cost, prob), width="stretch")

    st.markdown("**En la cartera de la demo (ficticia): ¿a quién le alcanzaría la oferta?**")
    st.dataframe(playbook.break_even_by_tier(p, fee, disc, weeks, cost), hide_index=True, width="stretch")
    st.caption("\"Pueden cubrir la oferta\": contratos cuyo riesgo es mayor que Δ*. La última columna es el tamaño del "
               "efecto que habría que lograr, no una predicción.")

    st.subheader("La flexibilidad ya es estándar en el mercado")
    st.markdown(
        "- **Moove MX**: 4 semanas de descanso al año sin renta [V] (listing de Moove en Uber Match).\n"
        "- **Galgo x Uber MX** (moto, crédito): descuento de 10% a 30% sobre la cuota según viajes u horas efectivas de "
        "la semana (6 niveles) [V][SR] (T&C de Galgo); el descuento se pierde en mora.\n"
        "- **Kovi MX**: plan KoviFlex para quien no tiene el historial de viajes exigido [V].\n"
        "- Ninguno publica el efecto en mora. Alternativa a probar, no evidencia: en el día 4-6, ofrecer el descuento o "
        "la pausa condicionado a pagar una parte (en lugar de retirar el beneficio como hace Galgo).")
    st.caption("[V] leído en la página de la fuente con navegador; [SR] afirmación de la propia empresa. "
               "Fuente: Mexico lecciones para Millennium.md, lección 3 y aporte C.")
    _limits()


# ----------------------------------------------------------------------------- E
def page_riesgo_en_aumento(p: scoring.Portfolio, real: bool) -> None:
    st.header("Riesgo en aumento: lista de observación semanal")
    st.caption("El score se refresca cada semana y la lista muestra **quién sube de riesgo**, no solo el nivel. "
               "Kovi revalida el estatus del conductor cada mes [V]: refrescar es práctica de mercado.")
    prev_X, prev_prob = get_previous_week(p, real)
    wl = playbook.watchlist_frame(p, prev_X, prev_prob)
    prev_date = (p.cutoff - pd.Timedelta(days=7)).date()
    k = st.columns(3)
    k[0].metric("Suben de nivel esta semana", int(wl["Sube de nivel"].sum()))
    k[1].metric("Suben 10+ pp de probabilidad", int((wl["Cambio (pp)"] >= 10).sum()))
    k[2].metric("Mayor subida", f"{wl['Cambio (pp)'].max():+.1f} pp")
    top = st.slider("Contratos a mostrar", 5, 30, 15, key="watch_top")
    view = wl.head(top)
    st.plotly_chart(charts_playbook.rising_bar(view), width="stretch")
    st.dataframe(_paint(view, ["Nivel antes", "Nivel ahora"]), hide_index=True, width="stretch", height=420,
                 column_config={"Cambio (pp)": st.column_config.NumberColumn(format="%+.1f")})
    st.caption(f"La semana anterior se SIMULA recalculando el puntaje al {prev_date} (corte - 7 días) con el mismo pipeline "
               "y el mismo modelo, sobre datos ficticios: los pagos posteriores a esa fecha quedan censurados. "
               "En producción sería el puntaje guardado de la semana pasada.")
    st.info(PROPOSAL_NOTE)


# ----------------------------------------------------------------------------- F + G
def page_piloto_equidad(p: scoring.Portfolio) -> None:
    st.header("Piloto y equidad")

    st.subheader("Guardarraíl de equidad")
    audit = playbook.fairness_audit(list(p.X.columns), p.keep)
    shipped_pay_only = all(f.startswith("pay_") for f in audit.shipped)
    k = st.columns(4)
    k[0].metric("Variables del pipeline", audit.n_features)
    k[1].metric("De pagos / de GPS", f"{audit.n_payment} / {audit.n_gps}")
    k[2].metric("Variables del modelo entregado", len(audit.shipped))
    k[3].metric("Variables de nacionalidad o proxy", len(audit.flagged), help="Revisión por nombre de variable")
    if audit.flagged:
        st.error("Variables marcadas: " + ", ".join(audit.flagged))
    else:
        st.success("Ninguna variable del pipeline es nacionalidad, origen, edad, sexo, documento, nombre, dirección "
                   "ni coordenadas. " + ("El modelo entregado usa solo historial de pagos." if shipped_pay_only else ""))
    with st.expander("Lista de variables del modelo entregado"):
        st.dataframe(pd.DataFrame({"Variable": audit.shipped,
                                   "Grupo": ["pagos" if f.startswith("pay_") else "GPS" for f in audit.shipped]}),
                     hide_index=True, width="stretch")
    st.markdown(
        "**Por qué importa.** Millennium atiende a una población con 82% de migrantes y 92% sin historial crediticio en "
        "Lima Bikes (autoinformado, verificacion_claims.md). Referencia: Galgo prohíbe rechazar con prácticas "
        "discriminatorias (LTOSF art. 17) [V].")
    st.markdown(
        "**Límite honesto.** Que el campo no esté en el modelo no prueba que no haya sesgo: el ritmo de pago o el uso "
        "del vehículo podrían correlacionar con un segmento. Por eso el segundo control es medir el desempeño por "
        "segmento, con el segmento usado **solo para auditar**, nunca como entrada del modelo.")
    st.markdown("**Desempeño por segmento (placeholder)**")
    st.dataframe(playbook.SEGMENT_PLACEHOLDER, hide_index=True, width="stretch")
    st.caption("No hay números porque los datos entregados no traen segmento (ni nacionalidad). Con ese campo Millennium "
               "podría reportar, por segmento: % marcados ALTO, recall@20% y falsos positivos con IC95%. Una brecha "
               "grande se revisa antes de usar el modelo para asignar ofertas.")

    st.subheader("Diseño del piloto aleatorizado")
    st.table(pd.Series(playbook.PILOT_CARD, name="Diseño").to_frame())
    c1, c2, c3, c4 = st.columns(4)
    base = c1.number_input("Mora de 7+ días en control (%)", 5.0, 80.0, float(findings_data.STICKY[2][1]), step=0.5,
                           key="pilot_base", help="Por defecto, el 29.1% observado en el tramo 4-6 días (RESULTS.md)")
    mde = c2.slider("Reducción mínima a detectar (pp)", 2, 20, 8, key="pilot_mde",
                    help="Parámetro de diseño, no una predicción del efecto")
    power = c3.slider("Potencia (%)", 70, 95, 80, step=5, key="pilot_power")
    inflow = c4.number_input("Contratos que llegan al día 4 por semana", 1, 5000, 40, key="pilot_inflow",
                             help="Valor de ejemplo ficticio; usar el real de Millennium")
    try:
        size = playbook.sample_size_two_proportions(base / 100, mde / 100, 0.05, power / 100)
    except ValueError as exc:
        st.error(f"Parámetros inválidos: {exc}")
        return
    weeks = size.n_total / inflow
    m = st.columns(3)
    m[0].metric("Contratos por grupo", f"{size.n_per_arm:,}")
    m[1].metric("Contratos en total", f"{size.n_total:,}")
    m[2].metric("Semanas para reunirlos", f"{weeks:.1f}", delta="cabe en 8 semanas" if weeks <= 8 else "no cabe en 8 semanas",
                delta_color="off")
    st.caption(f"Prueba de dos proporciones, bilateral, α = 5%: detectar una baja de {base:.1f}% a {base - mde:.1f}% con "
               f"{power}% de potencia. Si no alcanza el tamaño, se puede sumar el tramo 7+ o alargar el plazo (día 4-6) o alargar el plazo; "
               "un contrato que reingresa debe analizarse con errores agrupados por contrato.")
    st.info("Qué mediríamos en 8 semanas: la diferencia en la tasa de mora de 7+ días entre contacto humano el día 4 y "
            "mensaje automático. Predecir el default rinde más utilidad que predecir la utilidad (Chioda et al., 2025 [V]): "
            "medimos mora, no ingresos.")
