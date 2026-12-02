"""Prototipo THE CLAUDERS · Millennium: priorizacion de cobranza con ML.

Ejecutar:  streamlit run src/app.py
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from config import Rules
from modelo import Modelo, nombre, DATA
from agente import Agente, ollama_disponible, MODELO_LOCAL

st.set_page_config(page_title="Millennium · Riesgo de atraso", page_icon="🚗", layout="wide")

# ---------------- acceso: contrasena del equipo (solo se guarda su hash) ----------------
import hashlib, hmac
CLAVE = Path.home() / ".millennium" / "app_clave.sha256"
if not st.session_state.get("ok"):
    if not CLAVE.exists():
        st.error("Falta definir la contraseña del equipo: ejecuta scripts/guardar_clave_app.ps1")
        st.stop()
    st.title("🔒 THE CLAUDERS · Millennium")
    st.caption("Datos confidenciales (Ley 29733). Acceso solo para el equipo.")
    with st.form("login"):
        clave = st.text_input("Contraseña del equipo", type="password")
        if st.form_submit_button("Entrar"):
            if hmac.compare_digest(hashlib.sha256(clave.encode()).hexdigest(), CLAVE.read_text().strip()):
                st.session_state.ok = True
                st.rerun()
            else:
                time.sleep(2)
                st.error("Contraseña incorrecta")
    st.stop()


@st.cache_resource(show_spinner=False)
def cargar_modelo(umbral, horizonte, refi, gps):
    t0 = time.time()
    M = Modelo(Rules(umbral_dias=umbral, horizonte_dias=horizonte, refinanciada_es_impaga=refi), usar_gps=gps).entrenar()
    pred = M.predecir()
    return M, pred, time.time() - t0


@st.cache_data(show_spinner=False)
def gps_diario():
    f = DATA / "gps_diario.parquet"
    return pd.read_parquet(f) if f.exists() else None


# ---------------- barra lateral: regla de negocio ----------------
st.sidebar.title("⚙️ Regla de negocio")
st.sidebar.caption("Cuando Millennium anuncie el cambio, se ajusta aquí y el modelo se re-entrena solo.")
umbral = st.sidebar.number_input("Atraso grave: días ≥", 1, 30, 7)
horizonte = st.sidebar.number_input("Horizonte de predicción (días)", 7, 28, 14, step=7)
refi = st.sidebar.toggle("Refinanciada cuenta como impaga", False)
gps = st.sidebar.toggle("Usar variables GPS", False,
                        help="Con las 498 unidades, el GPS no mejora la captura del ensamble (57,9% solo pagos vs. 56,5% con GPS). Actívalo para comparar.")

with st.spinner("Entrenando el modelo con la regla actual…"):
    M, pred, seg = cargar_modelo(int(umbral), int(horizonte), refi, gps)

st.sidebar.success(f"Modelo listo en {seg:.1f} s")
st.sidebar.markdown(f"""
**Modelo:** Ensamble Random Forest + Regresión Logística
**Variables:** {len(M.feats)} ({'pagos + GPS' if M.usar_gps else 'solo pagos'})
**Entrenado con:** {len(M.P):,} filas ({M.P.corte.nunique()} cortes semanales)
**Corte de predicción:** {M.r.corte_final:%d/%m/%Y}
""".replace(",", " "))

# ---------------- cabecera ----------------
st.title("🚗 Del volante a la cuota")
st.caption("Priorización de cobranza para Millennium · THE CLAUDERS · HACK[CIS] UNI 2026 · datos confidenciales, uso interno")

met = M.metricas
cap = met.loc["Ensamble RF+LogReg", "captura20"] if met is not None else np.nan
regla = met.loc["Regla: racha+abiertas", "captura20"] if met is not None and "Regla: racha+abiertas" in met.index else np.nan
alto = pred[pred.segmento.str.startswith("Alto")]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Contratos evaluados", f"{len(pred)}")
c2.metric("Atrasos esperados (14 días)", f"{pred.probabilidad.sum():.0f}")
c3.metric("Captura en top 20% (validada)", f"{cap:.0%}", f"{(cap - regla) * 100:+.0f} pts vs. regla simple" if pd.notna(regla) else None)
c4.metric("A llamar hoy", f"{len(alto)}", f"{alto.probabilidad.sum():.0f} atrasos esperados", delta_color="off")

tab1, tab2, tab4, tab3 = st.tabs(["📋 Lista de cobranza", "🔎 Detalle de contrato", "🤖 Asistente IA (v1)", "📈 Cómo se validó"])

# ---------------- asistente IA (agente local con Ollama) ----------------
with tab4:
    st.markdown("**Asistente de cobranza · versión 1.** Pregúntale en lenguaje natural: usa el modelo como herramienta "
                "y corre **en esta laptop** (Ollama), así que los datos no salen a ningún servicio externo.")
    if not ollama_disponible():
        st.warning(f"El motor local de IA no está encendido (Ollama con el modelo {MODELO_LOCAL}).")
    else:
        if "chat" not in st.session_state:
            st.session_state.chat = []
        ej = st.columns(4)
        sugeridas = ["¿A quién llamo primero hoy y por qué?", "Dame un resumen de la cartera",
                     "Explícame el riesgo del contrato " + pred.index[0], "¿Qué pasa si el atraso grave pasa a 10 días?"]
        pregunta = None
        for col, s in zip(ej, sugeridas):
            if col.button(s):
                pregunta = s
        for m in st.session_state.chat:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("herramientas"):
                    st.caption("Herramientas usadas: " + ", ".join(f"{h['herramienta']}({', '.join(f'{k}={v}' for k, v in h['argumentos'].items())})"
                                                                     for h in m["herramientas"]))
        escrita = st.chat_input("Escribe tu pregunta…")
        pregunta = escrita or pregunta
        if pregunta:
            st.session_state.chat.append({"role": "user", "content": pregunta})
            with st.chat_message("user"):
                st.markdown(pregunta)
            ag = Agente(M, pred, entrenar=lambda u, h: cargar_modelo(int(u), int(h), refi, gps)[:2], gps_diario=gps_diario())
            with st.chat_message("assistant"):
                with st.spinner("Pensando (modelo local, puede tardar unos segundos)…"):
                    t0 = time.time()
                    try:
                        resp = ag.responder([{"role": m["role"], "content": m["content"]} for m in st.session_state.chat])
                    except Exception as e:
                        resp = f"El asistente falló: {e}"
                st.markdown(resp)
                st.caption(f"{time.time() - t0:.0f} s" + (" · herramientas: " + ", ".join(h["herramienta"] for h in ag.registro) if ag.registro else ""))
            st.session_state.chat.append({"role": "assistant", "content": resp, "herramientas": ag.registro})
        if st.session_state.chat and st.button("Borrar conversación"):
            st.session_state.chat = []
            st.rerun()

# ---------------- 1. lista priorizada ----------------
with tab1:
    f1, f2 = st.columns([2, 1])
    segs = f1.multiselect("Segmento", pred.segmento.unique().tolist(), default=["Alto: llamar hoy"])
    buscar = f2.text_input("Buscar contrato", placeholder="CLI00000")
    v = pred[pred.segmento.isin(segs)] if segs else pred
    if buscar:
        v = v[v.index.str.contains(buscar.strip(), case=False)]
    tabla = pd.DataFrame({
        "Prioridad": v["rank"], "Contrato": v.index, "Riesgo": v.probabilidad,
        "Segmento": v.segmento, "¿Por qué?": v.motivos.map(lambda m: " · ".join(m) if m else "—"),
        "Cuotas abiertas": v.abiertas.astype(int), "Atraso últ. cuota": v.atr_ult,
    })
    st.dataframe(tabla, hide_index=True, width="stretch", height=520,
                 column_config={"Riesgo": st.column_config.ProgressColumn("Riesgo", format="%.0f%%", min_value=0, max_value=1),
                                "¿Por qué?": st.column_config.TextColumn(width="large")})
    tabla_pct = tabla.assign(Riesgo=(tabla.Riesgo * 100).round(1))
    st.download_button("⬇️ Descargar lista (CSV)", tabla_pct.to_csv(index=False).encode("utf-8-sig"),
                       "lista_cobranza.csv", "text/csv")
    st.caption("Riesgo = probabilidad de que alguna cuota que vence en los próximos días llegue al atraso grave. "
               "Alto = top 20% del ranking (lo que mide el jurado), Medio = siguiente 20%.")

# ---------------- 2. detalle ----------------
with tab2:
    cli = st.selectbox("Contrato", pred.index.tolist(), format_func=lambda c: f"{c}  ·  prioridad {pred.loc[c, 'rank']}  ·  {pred.loc[c, 'probabilidad']:.0%}")
    x = pred.loc[cli]
    a, b, c = st.columns(3)
    a.metric("Riesgo", f"{x.probabilidad:.0%}")
    b.metric("Prioridad", f"{x['rank']} de {len(pred)}")
    c.metric("Segmento", x.segmento.split(":")[0])
    st.markdown("**Por qué está en este segmento:** " + ("; ".join(x.motivos) if x.motivos else "sin señales de riesgo destacadas") + ".")

    izq, der = st.columns(2)
    h = M.d.loc[M.d.cli == cli, ["n", "fexp", "fcomp", "npag", "com"]].copy()
    h["estado"] = np.where(h.fexp > M.r.corte_final, "Por vencer",
                           np.where(h.fcomp.isna(), "Abierta al corte", "Completada"))
    h["atraso_dias"] = np.where(h.fcomp.notna(), (h.fcomp - h.fexp).dt.days,
                                np.where(h.fexp <= M.r.corte_final, (M.r.corte_final - h.fexp).dt.days, np.nan))
    ch = alt.Chart(h).mark_bar().encode(
        x=alt.X("n:O", title="N.º de cuota"), y=alt.Y("atraso_dias:Q", title="Días de atraso"),
        color=alt.Color("estado:N", scale=alt.Scale(domain=["Completada", "Abierta al corte", "Por vencer"],
                                                    range=["#1F3A5F", "#C62828", "#9AA5B1"]), legend=alt.Legend(orient="bottom")),
        tooltip=["n", "fexp", "fcomp", "atraso_dias", "npag", "com"])
    rule = alt.Chart(pd.DataFrame({"y": [M.r.umbral_dias]})).mark_rule(strokeDash=[4, 4], color="#C62828").encode(y="y")
    izq.markdown("**Historial de pagos**")
    izq.altair_chart(ch + rule, width="stretch")

    G = gps_diario()
    der.markdown("**Uso del vehículo (GPS)**")
    if G is not None and x.code in set(G.unit_code):
        g = G[G.unit_code == x.code].copy()
        g["señal"] = np.where(g.con_senal, "Con señal", "Sin señal (no es inactividad)")
        g["km_graf"] = g.km.fillna(0)
        cg = alt.Chart(g).mark_bar().encode(
            x=alt.X("dia:T", title=None), y=alt.Y("km_graf:Q", title="km por día"),
            color=alt.Color("señal:N", scale=alt.Scale(domain=["Con señal", "Sin señal (no es inactividad)"], range=["#2E7D32", "#E0A800"]),
                            legend=alt.Legend(orient="bottom")),
            tooltip=[alt.Tooltip("dia:T"), alt.Tooltip("km:Q", format=".0f"), alt.Tooltip("h_mov:Q", format=".1f", title="horas manejo"), "n_viajes"])
        der.altair_chart(cg, width="stretch")
        der.caption("Solo métricas diarias agregadas; no se muestran ubicaciones.")
    else:
        der.info("Sin datos GPS para esta unidad.")

    contrib = M.contribuciones(pred.loc[[cli], M.feats].astype(float).fillna(-1).iloc[0]).head(8)
    cd = pd.DataFrame({"variable": [nombre(i) for i in contrib.index], "aporte": contrib.values})
    st.markdown("**Qué empuja el riesgo de este contrato** (parte explicable del modelo)")
    st.altair_chart(alt.Chart(cd).mark_bar().encode(
        x=alt.X("aporte:Q", title="Aporte al riesgo (+ sube / − baja)"), y=alt.Y("variable:N", sort="-x", title=None),
        color=alt.condition("datum.aporte > 0", alt.value("#C62828"), alt.value("#2E7D32"))), width="stretch")

# ---------------- 3. validacion ----------------
with tab3:
    st.markdown("Validación **walk-forward estricta**: para evaluar cada semana solo se entrena con semanas cuyo desenlace "
                "ya se conocía en ese momento, igual que en producción.")
    if met is not None:
        R = M.metricas_por_corte
        R = R[R.modelo.isin(["Ensamble RF+LogReg", "Regla: racha+abiertas", "Regla: atraso ultima cuota"])]
        R = R.assign(modelo=R.modelo.replace({"Ensamble RF+LogReg": "Nuestro modelo", "Regla: racha+abiertas": "Regla simple (racha + abiertas)",
                                              "Regla: atraso ultima cuota": "Regla: atraso última cuota"}))
        st.altair_chart(alt.Chart(R).mark_line(point=True).encode(
            x=alt.X("corte:T", title="Semana evaluada"), y=alt.Y("captura20:Q", title="Captura en top 20%", axis=alt.Axis(format="%")),
            color=alt.Color("modelo:N", legend=alt.Legend(orient="bottom", title=None))), width="stretch")
        st.dataframe(met.rename(index={"Ensamble RF+LogReg": "Nuestro modelo"})[["captura20", "captura20_min", "auc", "brier"]]
                     .rename(columns={"captura20": "Captura top 20%", "captura20_min": "Peor semana", "auc": "AUC", "brier": "Brier"}),
                     width="stretch")
    imp = M.importancia().head(12)
    st.markdown("**Variables más usadas por el modelo**")
    st.altair_chart(alt.Chart(pd.DataFrame({"variable": [nombre(i) for i in imp.index], "importancia": imp.values}))
                    .mark_bar(color="#1F3A5F").encode(x=alt.X("importancia:Q", title="Importancia"), y=alt.Y("variable:N", sort="-x", title=None)),
                    width="stretch")
