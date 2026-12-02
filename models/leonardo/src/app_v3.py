"""Prototipo v3 · THE CLAUDERS · Millennium: del puntaje de riesgo a un plan de cobranza.

Ejecutar:  streamlit run src/app_v3.py
"""
import hashlib, hmac, time
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from config import Rules
from modelo_v2 import ModeloV2, VERSION
from negocio import plan_por_capacidad, impacto, empeorando, comparar_reglas
from agente_v2 import AgenteV2, Seudonimos, grok_disponible, MODELO_GROK, MAX_PREGUNTAS_SESION
from agente import ollama_disponible

DATA = Path(__file__).resolve().parent.parent / "data"
AZUL, ROJO, VERDE, AMBAR, GRIS = "#1F3A5F", "#C62828", "#2E7D32", "#E0A800", "#9AA5B1"
st.set_page_config(page_title="Millennium · Cobranza inteligente v3", page_icon="🚗", layout="wide")

# ---------------- acceso ----------------
CLAVE = Path.home() / ".millennium" / "app_clave.sha256"
if not st.session_state.get("ok"):
    if not CLAVE.exists():
        st.error("Falta definir la contraseña del equipo: ejecuta scripts/guardar_clave_app.ps1"); st.stop()
    st.title("🔒 THE CLAUDERS · Millennium v3")
    st.caption("Datos confidenciales (Ley 29733). Acceso solo para el equipo y el jurado.")
    with st.form("login"):
        clave = st.text_input("Contraseña", type="password")
        if st.form_submit_button("Entrar"):
            if hmac.compare_digest(hashlib.sha256(clave.encode()).hexdigest(), CLAVE.read_text().strip()):
                st.session_state.ok = True; st.rerun()
            time.sleep(2); st.error("Contraseña incorrecta")
    st.stop()


@st.cache_resource(show_spinner=False)
def modelo_cuota():
    from modelo_cuota import ModeloCuota
    return ModeloCuota.cargar_o_entrenar()


@st.cache_data(show_spinner=False)
def resultados_v3():
    r1 = pd.read_pickle(DATA / "resultados_v3.pkl") if (DATA / "resultados_v3.pkl").exists() else None
    r2 = pd.read_pickle(DATA / "resultados_v3b.pkl") if (DATA / "resultados_v3b.pkl").exists() else None
    return r1, r2


@st.cache_data(show_spinner=False)
def gps_diario_e2():
    from cuota import tabla_gps
    return tabla_gps(True)


st.sidebar.title("🧭 Vista")
VISTA = st.sidebar.radio("¿Qué quieres ver?", ["Por cuota · regla nueva (Entregable 2)", "Por contrato · regla original (Entregable 1)"])
if VISTA.startswith("Por cuota"):
    from vista_cuota import render
    with st.spinner("Cargando el modelo por cuota (la primera vez ~1 min)…"):
        M3 = modelo_cuota()
    demo3 = st.sidebar.toggle("Modo demo (oculta los códigos reales)", True, key="demo3")
    SE3 = Seudonimos(M3.d.cli.unique())
    cod3 = (lambda c: SE3.a.get(c, c)) if demo3 else (lambda c: c)
    st.sidebar.markdown(f"**Modelo:** ensamble RF + LogReg por cuota · {len(M3.feats)} variables (incl. 5 de GPS)  \n"
                        f"**Entrenado con:** {len(M3.P):,} cuotas históricas de clientes al día  \n"
                        "**Corte:** 01/11/2026 · GPS hasta 08/11".replace(",", " "))
    render(M3, demo3, cod3, gps_diario_e2(), resultados_v3())
    st.stop()


@st.cache_resource(show_spinner=False)
def modelo(umbral, horizonte, refi):
    return ModeloV2.cargar_o_entrenar(Rules(umbral_dias=umbral, horizonte_dias=horizonte, refinanciada_es_impaga=refi))


@st.cache_data(show_spinner=False)
def gps_diario():
    f = DATA / "gps_diario.parquet"
    return pd.read_parquet(f) if f.exists() else None


@st.cache_data(show_spinner=False)
def experimento():
    f = DATA / "resultados_v2.pkl"
    return pd.read_pickle(f) if f.exists() else None


# ---------------- barra lateral ----------------
st.sidebar.title("⚙️ Regla de negocio vigente")
umbral = st.sidebar.number_input("Atraso grave: días ≥", 1, 30, 7)
horizonte = st.sidebar.select_slider("Horizonte de predicción (días)", [7, 14, 21, 28], 14)
refi = st.sidebar.toggle("Refinanciada cuenta como impaga", False)
with st.spinner("Cargando el modelo para esta regla (la primera vez tarda ~1 min, luego es instantáneo)…"):
    M = modelo(int(umbral), int(horizonte), refi)
pred = M.pred
demo = st.sidebar.toggle("Modo demo (oculta los códigos reales)", True,
                         help="Muestra alias C-### en lugar de los códigos de contrato. Recomendado al presentar.")
SE = Seudonimos(M.d.cli.unique())
cod = (lambda c: SE.a.get(c, c)) if demo else (lambda c: c)
st.sidebar.divider()
prov = "Grok (" + MODELO_GROK + ")" if grok_disponible() else ("Ollama local" if ollama_disponible() else "sin motor")
st.sidebar.markdown(f"**Modelo:** ensamble RF + Regresión Logística · {len(M.feats)} variables · {VERSION}  \n"
                    f"**Entrenado con:** {len(M.P):,} filas, {M.P.corte.nunique()} cortes  \n"
                    f"**Corte:** {M.r.corte_final:%d/%m/%Y}  \n**Asistente IA:** {prov}".replace(",", " "))

# ---------------- cabecera ----------------
st.title("🚗 Del volante a la cuota · v3 · vista por contrato")
st.caption("Cobranza inteligente para Millennium · THE CLAUDERS · HACK[CIS] UNI 2026 · uso confidencial")
met = M.metricas
cap = met.loc["Ensamble RF+LogReg", "captura20"] if met is not None else np.nan
regla = met.loc["Regla: racha+abiertas", "captura20"] if met is not None else np.nan
alto = pred[pred.segmento.str.startswith("Alto")]
emp = empeorando(pred)
k = st.columns(5)
k[0].metric("Contratos evaluados", len(pred))
k[1].metric("Atrasos esperados", f"{pred.probabilidad.sum():.0f}", help="Suma de probabilidades: cuántos contratos se espera que lleguen al atraso grave.")
k[2].metric("Captura top 20% (validada)", f"{cap:.0%}", f"{(cap - regla) * 100:+.1f} pts vs. regla simple")
k[3].metric("Llamar hoy", len(alto), f"{alto.probabilidad.sum():.0f} atrasos esperados", delta_color="off")
k[4].metric("Alertas: riesgo en alza", len(emp), "subieron ≥15 pts en 7 días", delta_color="off")

tabs = st.tabs(["📊 Resumen", "📅 Plan de cobranza", "📋 Cartera", "🔎 Contrato", "🚨 Alertas", "🔁 Cambio de regla",
                "🤖 Asistente IA", "📈 Validación"])

# ---------------- 1. resumen ejecutivo ----------------
with tabs[0]:
    c1, c2 = st.columns([3, 2])
    curva = M.curva_ganancia()
    if curva is not None:
        ch = alt.Chart(curva).mark_line(point=alt.OverlayMarkDef(size=25)).encode(
            x=alt.X("contactados:Q", title="% de la cartera contactada", axis=alt.Axis(format="%")),
            y=alt.Y("capturados:Q", title="% de los atrasos reales capturados", axis=alt.Axis(format="%")),
            color=alt.Color("metodo:N", scale=alt.Scale(domain=["Modelo v2", "Regla simple", "Al azar"], range=[AZUL, AMBAR, GRIS]),
                            legend=alt.Legend(orient="bottom", title=None)),
            strokeDash=alt.condition("datum.metodo == 'Al azar'", alt.value([4, 4]), alt.value([0])),
            tooltip=[alt.Tooltip("contactados:Q", format=".0%"), alt.Tooltip("capturados:Q", format=".0%"), "metodo"])
        regla20 = alt.Chart(pd.DataFrame({"x": [0.2]})).mark_rule(color=ROJO, strokeDash=[2, 2]).encode(x="x")
        c1.markdown("**Curva de ganancia (validación fuera de muestra)** — contactando al 20% más riesgoso se captura "
                    f"el **{cap:.0%}** de los atrasos; al azar, solo el 20%.")
        c1.altair_chart(ch + regla20, width="stretch")
    seg = pred.groupby("segmento").agg(contratos=("probabilidad", "size"), atrasos=("probabilidad", "sum")).reset_index()
    c2.markdown("**Dónde está el riesgo**")
    c2.altair_chart(alt.Chart(seg).mark_bar().encode(
        x=alt.X("atrasos:Q", title="Atrasos esperados"), y=alt.Y("segmento:N", title=None, sort="-x"),
        color=alt.Color("segmento:N", scale=alt.Scale(domain=["Alto: llamar hoy", "Medio: recordatorio", "Bajo: seguimiento normal"],
                                                      range=[ROJO, AMBAR, VERDE]), legend=None),
        tooltip=["segmento", "contratos", alt.Tooltip("atrasos:Q", format=".0f")]), width="stretch")
    acc = pred.accion.value_counts().rename_axis("Acción sugerida").reset_index(name="Contratos")
    c2.dataframe(acc, hide_index=True, width="stretch")
    st.info(f"**Lectura:** el 20% de la cartera ({len(alto)} contratos) concentra "
            f"{alto.probabilidad.sum() / pred.probabilidad.sum():.0%} de los atrasos esperados. "
            f"{len(emp)} contratos fuera del grupo crítico empeoraron esta semana: son la oportunidad de prevención.")

# ---------------- 2. plan por capacidad ----------------
with tabs[1]:
    st.markdown("**¿Con el equipo que tenemos, a quién contactamos y qué día?** Cada contacto se agenda antes del "
                "vencimiento de su próxima cuota, cuando una llamada todavía puede evitar el atraso.")
    a, b, c, d = st.columns(4)
    g = a.number_input("Gestores", 1, 20, 2)
    l = b.number_input("Contactos por gestor al día", 5, 80, 15)
    dd = c.number_input("Días de gestión", 1, 12, 6)
    ef = d.slider("Efectividad del contacto (supuesto)", 0.05, 0.8, 0.30, 0.05,
                  help="Qué fracción de los atrasos se evita al contactar a tiempo. Es un SUPUESTO para dimensionar, no un dato.")
    A = plan_por_capacidad(pred, M, int(g), int(l), int(dd))
    im = impacto(pred, A, M.curva_ganancia(), ef)
    m = st.columns(4)
    m[0].metric("Contactos planificados", im["contactos"], f"{im['frac_cartera']:.0%} de la cartera", delta_color="off")
    m[1].metric("Atrasos esperados cubiertos", f"{im['cobertura_modelo']:.0%}", f"vs. {im['cobertura_azar']:.0%} al azar")
    m[2].metric("Contactados antes de vencer", f"{im['a_tiempo']:.0%}")
    m[3].metric("Atrasos evitables (estimado)", f"{im['atrasos_evitables']:.0f}", f"con {ef:.0%} de efectividad", delta_color="off")
    if "cobertura_regla_validada" in im:
        st.caption(f"Validado fuera de muestra: con este volumen de contactos el modelo captura el {im['cobertura_modelo_validada']:.0%} "
                   f"de los atrasos reales; la regla simple, el {im['cobertura_regla_validada']:.0%}.")
    A2 = A.assign(Día=A.dia_contacto.dt.strftime("%a %d/%m"), Contrato=[cod(i) for i in A.index],
                  Vence=A.vence.dt.strftime("%d/%m"), Riesgo=A.probabilidad)
    st.altair_chart(alt.Chart(A2).mark_bar(color=AZUL).encode(
        x=alt.X("Día:N", sort=None, title=None), y=alt.Y("count():Q", title="Contactos"),
        tooltip=["Día", "count()"]).properties(height=160), width="stretch")
    st.dataframe(A2[["Día", "Contrato", "Riesgo", "Vence", "accion", "confianza"]].rename(columns={"accion": "Acción", "confianza": "Confianza"}),
                 hide_index=True, width="stretch", height=380,
                 column_config={"Riesgo": st.column_config.ProgressColumn("Riesgo", format="%.0f%%", min_value=0, max_value=1)})
    st.download_button("⬇️ Descargar agenda (CSV)", A2[["Día", "Contrato", "Riesgo", "Vence", "accion"]].to_csv(index=False).encode("utf-8-sig"),
                       "agenda_cobranza.csv", "text/csv")

# ---------------- 3. cartera ----------------
with tabs[2]:
    f1, f2, f3 = st.columns([2, 2, 1])
    segs = f1.multiselect("Segmento", pred.segmento.unique().tolist(), default=["Alto: llamar hoy"])
    accs = f2.multiselect("Acción", pred.accion.unique().tolist())
    buscar = f3.text_input("Buscar", placeholder="C-001 / CLI…")
    v = pred[pred.segmento.isin(segs)] if segs else pred
    if accs:
        v = v[v.accion.isin(accs)]
    t = pd.DataFrame({"Prioridad": v["rank"], "Contrato": [cod(i) for i in v.index], "Riesgo": v.probabilidad,
                      "Cambio 7 días (pts)": v.cambio_pts.round(0), "Confianza": v.confianza, "Acción": v.accion,
                      "¿Por qué?": v.motivos.map(lambda m: " · ".join(m) if m else "—")})
    if buscar:
        t = t[t.Contrato.str.contains(buscar.strip(), case=False) | v.index.str.contains(buscar.strip(), case=False)]
    st.dataframe(t, hide_index=True, width="stretch", height=520,
                 column_config={"Riesgo": st.column_config.ProgressColumn("Riesgo", format="%.0f%%", min_value=0, max_value=1),
                                "¿Por qué?": st.column_config.TextColumn(width="large")})

# ---------------- 4. contrato ----------------
with tabs[3]:
    cli = st.selectbox("Contrato", pred.index.tolist(),
                       format_func=lambda c: f"{cod(c)} · prioridad {pred.loc[c, 'rank']} · {pred.loc[c, 'probabilidad']:.0%}")
    x = pred.loc[cli]
    m = st.columns(5)
    m[0].metric("Riesgo", f"{x.probabilidad:.0%}", f"{x.cambio_pts:+.0f} pts en 7 días" if pd.notna(x.cambio_pts) else None, delta_color="inverse")
    m[1].metric("Prioridad", f"{x['rank']} de {len(pred)}")
    m[2].metric("Segmento", x.segmento.split(":")[0])
    m[3].metric("Confianza", x.confianza, help="Acuerdo entre los dos modelos del ensamble.")
    m[4].metric("Semanas de contrato", int(x.n_cuota))
    st.success(f"**Acción sugerida:** {x.accion}.  **Por qué:** " + ("; ".join(x.motivos) if x.motivos else "sin señales destacadas") + ".")
    iz, de = st.columns(2)
    h = M.d.loc[M.d.cli == cli, ["n", "fexp", "fcomp", "npag"]].copy()
    corte = M.r.corte_final
    h["estado"] = np.where(h.fexp > corte, "Por vencer", np.where(h.fcomp.isna() | (h.fcomp > corte), "Abierta al corte", "Completada"))
    h["atraso"] = np.where(h.fcomp.notna() & (h.fcomp <= corte), (h.fcomp - h.fexp).dt.days,
                           np.where(h.fexp <= corte, (corte - h.fexp).dt.days, np.nan))
    iz.markdown("**Historial de pagos**")
    iz.altair_chart(alt.Chart(h).mark_bar().encode(
        x=alt.X("n:O", title="N.º de cuota"), y=alt.Y("atraso:Q", title="Días de atraso"),
        color=alt.Color("estado:N", scale=alt.Scale(domain=["Completada", "Abierta al corte", "Por vencer"], range=[AZUL, ROJO, GRIS]),
                        legend=alt.Legend(orient="bottom", title=None)), tooltip=["n", "fexp", "atraso", "estado"])
        + alt.Chart(pd.DataFrame({"y": [M.r.umbral_dias]})).mark_rule(color=ROJO, strokeDash=[4, 4]).encode(y="y"), width="stretch")
    de.markdown("**Qué empuja su riesgo** (puntos porcentuales, SHAP)")
    ex = M.explicacion(cli)
    de.altair_chart(alt.Chart(ex).mark_bar().encode(
        x=alt.X("aporte_pts:Q", title="Aporte al riesgo (pts)"), y=alt.Y("variable:N", sort="-x", title=None),
        color=alt.condition("datum.aporte_pts > 0", alt.value(ROJO), alt.value(VERDE)),
        tooltip=["variable", alt.Tooltip("aporte_pts:Q", format="+.1f")]), width="stretch")
    G = gps_diario()
    if G is not None and x.code in set(G.unit_code):
        gg = G[G.unit_code == x.code].copy()
        gg["señal"] = np.where(gg.con_senal, "Con señal", "Sin señal (no es inactividad)")
        st.markdown("**Uso del vehículo (GPS, solo km diarios agregados)**")
        st.altair_chart(alt.Chart(gg.assign(km0=gg.km.fillna(0))).mark_bar().encode(
            x=alt.X("dia:T", title=None), y=alt.Y("km0:Q", title="km/día"),
            color=alt.Color("señal:N", scale=alt.Scale(domain=["Con señal", "Sin señal (no es inactividad)"], range=[VERDE, AMBAR]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[alt.Tooltip("dia:T"), alt.Tooltip("km:Q", format=".0f")]).properties(height=180), width="stretch")

# ---------------- 5. alertas ----------------
with tabs[4]:
    st.markdown(f"**{len(emp)} contratos subieron 15 puntos o más de riesgo en la última semana.** "
                "Muchos todavía no están en el grupo de 'llamar hoy': contactarlos ahora es prevención, no cobranza.")
    if len(emp):
        e = pd.DataFrame({"Contrato": [cod(i) for i in emp.index], "Riesgo hace 7 días": emp.prob_semana_ant,
                          "Riesgo hoy": emp.probabilidad, "Subió (pts)": emp.cambio_pts.round(0), "Segmento": emp.segmento,
                          "Por qué": emp.motivos.map(lambda m: " · ".join(m))})
        st.dataframe(e, hide_index=True, width="stretch",
                     column_config={c: st.column_config.ProgressColumn(c, format="%.0f%%", min_value=0, max_value=1)
                                    for c in ["Riesgo hace 7 días", "Riesgo hoy"]})

# ---------------- 6. cambio de regla ----------------
with tabs[5]:
    st.markdown("**Simulador del cambio de regla.** Cuando Millennium anuncie la nueva regla, se prueba aquí, se compara "
                "con la vigente y se descarga el CSV de entrega ya re-entrenado.")
    a, b, c = st.columns(3)
    u2 = a.number_input("Nuevo umbral (días ≥)", 1, 30, 10)
    h2 = b.select_slider("Nuevo horizonte (días)", [7, 14, 21, 28], int(horizonte))
    r2 = c.toggle("Refinanciada impaga (nueva)", refi)
    if st.button("▶️ Simular nueva regla", type="primary"):
        t0 = time.time()
        with st.spinner("Re-entrenando con la nueva regla…"):
            M2 = modelo(int(u2), int(h2), r2)
        st.session_state.sim = (int(u2), int(h2), r2, time.time() - t0)
    if "sim" in st.session_state:
        u2s, h2s, r2s, seg_ = st.session_state.sim
        M2 = modelo(u2s, h2s, r2s)
        cmp_ = comparar_reglas(M, M2)
        st.caption(f"Listo en {seg_:.1f} s.")
        cc = st.columns(4)
        cc[0].metric("Prevalencia histórica", f"{cmp_['prevalencia_b']:.0%}", f"{(cmp_['prevalencia_b'] - cmp_['prevalencia_a']) * 100:+.0f} pts", delta_color="off")
        cc[1].metric("Atrasos esperados", f"{cmp_['atrasos_esperados_b']:.0f}", f"{cmp_['atrasos_esperados_b'] - cmp_['atrasos_esperados_a']:+.0f}", delta_color="off")
        cc[2].metric("Captura top 20%", f"{cmp_['captura_b']:.0%}" if pd.notna(cmp_['captura_b']) else "—",
                     f"{(cmp_['captura_b'] - cmp_['captura_a']) * 100:+.1f} pts" if pd.notna(cmp_['captura_b']) else None)
        cc[3].metric("Cambian en 'llamar hoy'", f"{len(cmp_['entran'])} entran / {len(cmp_['salen'])} salen")
        if cmp_["entran"]:
            st.markdown("**Entran a 'llamar hoy':** " + ", ".join(cod(c) for c in cmp_["entran"][:20]))
        csv = M2.csv_entrega(M2.pred, DATA / f"predicciones_1nov_regla_u{u2s}_h{h2s}.csv")[1]
        st.download_button("⬇️ Descargar CSV de entrega con la nueva regla", csv.to_csv(index=False).encode("utf-8"),
                           f"predicciones_1nov_u{u2s}_h{h2s}.csv", "text/csv")

# ---------------- 7. asistente ----------------
with tabs[6]:
    motor = "grok" if grok_disponible() else ("ollama" if ollama_disponible() else None)
    st.markdown(f"**Asistente de cobranza v2** · motor: **{prov}**. "
                + ("Grok ve solo alias (C-###), nunca los códigos reales ni datos personales." if motor == "grok"
                   else "Corre en esta laptop: los datos no salen."))
    if motor is None:
        st.warning("No hay motor de IA disponible: guarda la API key de Grok (scripts/guardar_grok_key.ps1) o enciende Ollama.")
    else:
        st.session_state.setdefault("chat2", [])
        n_preg = sum(1 for m in st.session_state.chat2 if m["role"] == "user")
        sug = ["Arma el plan de cobranza de esta semana con 3 gestores", "¿Qué contratos empeoraron esta semana?",
               "Explícame el contrato de mayor riesgo y redáctale un WhatsApp", "¿Qué pasa si el atraso grave pasa a 10 días?"]
        cols, pregunta = st.columns(4), None
        for col, s_ in zip(cols, sug):
            if col.button(s_):
                pregunta = s_
        for m_ in st.session_state.chat2:
            with st.chat_message(m_["role"]):
                st.markdown(SE.ocultar(m_["content"]) if demo else m_["content"])
                if m_.get("herr"):
                    st.caption("🔧 " + " · ".join(h_["herramienta"] for h_ in m_["herr"]))
        pregunta = st.chat_input("Pregunta sobre la cartera, un contrato o el plan…") or pregunta
        if pregunta and n_preg >= MAX_PREGUNTAS_SESION:
            st.warning("Se alcanzó el límite de preguntas de esta sesión."); pregunta = None
        if pregunta:
            st.session_state.chat2.append({"role": "user", "content": pregunta})
            with st.chat_message("user"):
                st.markdown(pregunta)
            ag = AgenteV2(M, pred, entrenar=lambda u_, h_: (lambda m2: (m2, m2.pred))(modelo(int(u_), int(h_), refi)),
                          gps_diario=gps_diario(), proveedor=motor)
            with st.chat_message("assistant"):
                with st.spinner("Pensando…"):
                    t0 = time.time()
                    try:
                        resp = ag.responder([{"role": m_["role"], "content": m_["content"]} for m_ in st.session_state.chat2])
                    except Exception as e:
                        resp = f"El asistente no pudo responder ({type(e).__name__}). Intenta de nuevo."
                st.markdown(SE.ocultar(resp) if demo else resp)
                st.caption(f"{time.time() - t0:.0f} s · 🔧 " + " · ".join(h_["herramienta"] for h_ in ag.registro))
            st.session_state.chat2.append({"role": "assistant", "content": resp, "herr": ag.registro})
        if st.session_state.chat2 and st.button("Borrar conversación"):
            st.session_state.chat2 = []; st.rerun()

# ---------------- 8. validacion ----------------
with tabs[7]:
    st.markdown("**Cómo sabemos que funciona.** Validación *walk-forward* estricta: cada semana se evalúa con un modelo "
                "entrenado solo con semanas cuyo desenlace ya se conocía — igual que en producción, sin mirar el futuro.")
    if met is not None:
        R = M.metricas_por_corte
        R = R[R.modelo.isin(["Ensamble RF+LogReg", "Regla: racha+abiertas", "Regla: atraso ultima cuota"])].replace(
            {"Ensamble RF+LogReg": "Modelo v2", "Regla: racha+abiertas": "Regla simple", "Regla: atraso ultima cuota": "Regla: última cuota"})
        st.altair_chart(alt.Chart(R).mark_line(point=True).encode(
            x=alt.X("corte:T", title="Semana evaluada"), y=alt.Y("captura20:Q", title="Captura top 20%", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.3, 0.7])),
            color=alt.Color("modelo:N", legend=alt.Legend(orient="bottom", title=None))), width="stretch")
    ex_ = experimento()
    if ex_ is not None:
        S = ex_["S"].copy()
        S.columns = [f"{a_} ({b_})" for a_, b_ in S.columns]
        st.markdown("**Probamos 6 variantes del modelo.** Ninguna supera al ensamble simple con margen real: "
                    "nos quedamos con el más simple, estable y explicable.")
        st.dataframe(S[[c for c in S.columns if c.startswith("captura20")]].map(lambda v: f"{v:.1%}"), width="stretch")
