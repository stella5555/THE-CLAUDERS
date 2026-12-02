"""Prototipo v3 (versión simple, con la cara de la v1) · THE CLAUDERS · Millennium.

Dos botones arriba: Entregable 1 (por cliente, regla original) y Entregable 2 (por cuota, regla nueva).
Interruptor de GPS como en la v1. Diferenciales: 🚕 conductor en apuros y 📅 fecha de pago inteligente.
Se adapta a teléfono (la lista se muestra como tarjetas). Ejecutar:  streamlit run src/app_simple.py
"""
import hashlib, hmac, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

from rutas import DATA, PRUEBA
CORTE = pd.Timestamp("2026-11-01")
ROJO, AMBAR, VERDE, AZUL, GRIS = "#C62828", "#E0A800", "#2E7D32", "#1F3A5F", "#9AA5B1"
DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
DIAS_L = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
PRIORIDAD = {"Alto": "🔴 Alta", "Medio": "🟡 Media", "Bajo": "🟢 Baja"}
E1, E2 = "📄 Entregable 1", "📄 Entregable 2"

st.set_page_config(page_title="Millennium · Cobranza", page_icon="🚗", layout="wide")

# ---------------- teléfono: detección + estilos ----------------
UA = (st.context.headers.get("User-Agent") or "") if hasattr(st, "context") else ""
MOVIL = any(k in UA for k in ("Mobi", "Android", "iPhone", "iPad"))
st.markdown("""<style>
@media (max-width: 640px) {
  .block-container {padding: 1rem 0.8rem 3rem 0.8rem !important;}
  h1 {font-size: 1.6rem !important;}
  [data-testid="stMetricValue"] {font-size: 1.4rem !important;}
  [data-testid="stMetricLabel"] p {font-size: 0.8rem !important;}
  button[data-baseweb="tab"] p {font-size: 0.85rem !important;}
}
.block-container {max-width: 100vw; overflow-x: hidden;}
.kpis {display: grid; grid-template-columns: repeat(4, 1fr); gap: .6rem; margin: .4rem 0 .8rem 0;}
.kpi {border: 1px solid rgba(128,128,128,.25); border-radius: .6rem; padding: .7rem .8rem; background: rgba(128,128,128,.06);}
.kpi .v {font-size: 1.7rem; font-weight: 700; line-height: 1.1;}
.kpi .l {font-size: .85rem; opacity: .85; margin-top: .15rem;}
.kpi .s {font-size: .75rem; opacity: .6; margin-top: .1rem;}
@media (max-width: 640px) {.kpis {grid-template-columns: repeat(2, 1fr);} .kpi .v {font-size: 1.35rem;}}
.tarjeta-riesgo {height: 8px; border-radius: 4px; background: #E6E9EE; margin: 4px 0 6px 0;}
.tarjeta-riesgo > div {height: 8px; border-radius: 4px;}
</style>""", unsafe_allow_html=True)

# ---------------- acceso ----------------
CLAVE = Path.home() / ".millennium" / "app_clave.sha256"
if os.environ.get("MILLENNIUM_SIN_CLAVE") == "1" or PRUEBA:   # pruebas locales o versión pública con datos ficticios
    st.session_state.ok = True
if not st.session_state.get("ok"):
    if not CLAVE.exists():
        st.error("Falta definir la contraseña del equipo: ejecuta scripts/guardar_clave_app.ps1"); st.stop()
    st.title("🔒 THE CLAUDERS · Millennium")
    st.caption("Datos confidenciales. Acceso solo para el equipo y el jurado.")
    with st.form("login"):
        clave = st.text_input("Contraseña", type="password")
        if st.form_submit_button("Entrar"):
            if hmac.compare_digest(hashlib.sha256(clave.encode()).hexdigest(), CLAVE.read_text().strip()):
                st.session_state.ok = True; st.rerun()
            time.sleep(2); st.error("Contraseña incorrecta")
    st.stop()


@st.cache_resource(show_spinner=False)
def modelo(caso, gps):
    import modelos_app
    return modelos_app.cuota(gps) if caso == E2 else modelos_app.contrato(gps)


@st.cache_data(show_spinner=False)
def tabla_gps(con_semana_extra):
    from cuota import tabla_gps as t
    return t(con_semana_extra)


@st.cache_data(show_spinner=False)
def senales(caso):
    """🚕 uso de la última semana por cliente y 📅 fechas sugeridas (no dependen del interruptor de GPS)."""
    from diferenciales import uso_ultima_semana, apuros
    import modelos_app
    M0 = modelos_app.contrato(False)
    fin = pd.Timestamp("2026-11-08") if caso == E2 else pd.Timestamp("2026-10-31")
    ratio = uso_ultima_semana(tabla_gps(caso == E2), M0.cli_code, fin)
    return apuros(ratio)


def fecha(d):
    return f"{DIAS[d.dayofweek]} {d:%d/%m}"


def color(pr):
    return ROJO if pr >= 0.5 else (AMBAR if pr >= 0.25 else VERDE)


def grafico_pagos(M, cli):
    h = M.d.loc[(M.d.cli == cli) & (M.d.fexp <= CORTE), ["n", "fexp", "fcomp"]].tail(16).copy()
    h["dias"] = np.where(h.fcomp.notna() & (h.fcomp <= CORTE), (h.fcomp - h.fexp).dt.days, (CORTE - h.fexp).dt.days)
    h["estado"] = np.where(h.fcomp.isna() | (h.fcomp > CORTE), "Todavía sin completar",
                           np.where(h.dias >= 7, "Pagó con 1 semana o más de atraso", "Pagó a tiempo o casi"))
    return alt.Chart(h[["n", "dias", "estado"]]).mark_bar().encode(
        x=alt.X("n:O", title="N.º de cuota"), y=alt.Y("dias:Q", title="Días de atraso"),
        color=alt.Color("estado:N", scale=alt.Scale(domain=["Pagó a tiempo o casi", "Pagó con 1 semana o más de atraso", "Todavía sin completar"],
                                                    range=[VERDE, AMBAR, ROJO]), legend=alt.Legend(orient="bottom", title=None, columns=1 if MOVIL else 3, labelLimit=320)),
        tooltip=[alt.Tooltip("n:O", title="Cuota"), alt.Tooltip("dias:Q", title="Días de atraso"), alt.Tooltip("estado:N", title="Estado")]
    ).properties(height=330 if MOVIL else 240)


def grafico_km(M, cli, con_semana_extra):
    G = tabla_gps(con_semana_extra)
    code = M.cli_code.get(cli)
    if code not in set(G.unit_code):
        return None
    g = G[G.unit_code == code][["dia", "km", "con_senal"]].copy()
    g["periodo"] = np.where(g.dia > CORTE, "Última semana", np.where(g.con_senal, "Semanas anteriores", "Sin señal ese día"))
    return alt.Chart(g.assign(km0=g.km.fillna(0))[["dia", "km0", "periodo"]]).mark_bar().encode(
        x=alt.X("dia:T", title=None, axis=alt.Axis(format="%d/%m", labelAngle=0)), y=alt.Y("km0:Q", title="km por día"),
        color=alt.Color("periodo:N", scale=alt.Scale(domain=["Semanas anteriores", "Última semana", "Sin señal ese día"], range=[AZUL, AMBAR, GRIS]),
                        legend=alt.Legend(orient="bottom", title=None, columns=1 if MOVIL else 3, labelLimit=320)),
        tooltip=[alt.Tooltip("dia:T", title="Día", format="%d/%m"), alt.Tooltip("km0:Q", title="km", format=".0f")]).properties(height=300 if MOVIL else 240)


def kpis(items):
    """items: [(valor, etiqueta, subtexto)] -> fila de tarjetas (2x2 en teléfono)."""
    html = "".join(f"<div class='kpi'><div class='v'>{v}</div><div class='l'>{l}</div><div class='s'>{s_}</div></div>" for v, l, s_ in items)
    st.markdown(f"<div class='kpis'>{html}</div>", unsafe_allow_html=True)


def riesgo(pr, prio):
    st.markdown(f"<div class='kpi'><div class='v' style='color:{color(pr)}'>{pr:.0%}</div>"
                f"<div class='l'>Riesgo de atraso · {prio}</div></div>", unsafe_allow_html=True)


def porque(motivos):
    return "\n".join(f"- {m[0].upper() + m[1:]}" for m in motivos) if motivos else "- Viene pagando bien: no hay señales de alerta."


def tarjetas(v, cols_extra, clave, n_ini=15):
    """Lista en formato tarjeta (teléfono)."""
    n = st.session_state.get(clave, n_ini)
    for _, x in v.head(n).iterrows():
        with st.container(border=True):
            st.markdown(f"**#{x['#']} · {x.Cliente}**" + (f" · cuota {x.Cuota}" if "Cuota" in v else "") + f" · {x.Prioridad}")
            st.markdown(f"<div class='tarjeta-riesgo'><div style='width:{100 * x.Riesgo:.0f}%;background:{color(x.Riesgo)}'></div></div>"
                        f"Riesgo <b>{x.Riesgo:.0%}</b>" + "".join(f" · {c}: <b>{x[c]}</b>" for c in cols_extra), unsafe_allow_html=True)
            st.caption(x["¿Por qué?"])
            if x["Señales"]:
                st.markdown(f"<small>{x['Señales']}</small>", unsafe_allow_html=True)
            st.markdown(f"👉 {x['Qué hacer']}")
    if len(v) > n and st.button(f"Ver más ({len(v) - n} restantes)", key=f"mas_{clave}", width="stretch"):
        st.session_state[clave] = n + 15; st.rerun()


def lista(tabla, cols_extra, clave, archivo):
    if MOVIL:
        tarjetas(tabla, cols_extra, clave)
    else:
        st.dataframe(tabla.assign(Riesgo=tabla.Riesgo * 100), hide_index=True, width="stretch", height=520,
                     column_config={"Riesgo": st.column_config.ProgressColumn("Riesgo", format="%.0f%%", min_value=0, max_value=100),
                                    "¿Por qué?": st.column_config.TextColumn(width="large"),
                                    "Señales": st.column_config.TextColumn(width="medium")})
    st.caption(f"{len(tabla)} en esta vista, de mayor a menor riesgo.")
    st.download_button("⬇️ Descargar esta lista", tabla.assign(Riesgo=(tabla.Riesgo * 100).round(0)).to_csv(index=False).encode("utf-8-sig"),
                       archivo, "text/csv")


# ---------------- cabecera: los dos casos ----------------
st.title("🚗 Del volante a la cuota")
if PRUEBA:
    st.warning("**Versión pública con datos de prueba.** Los clientes, pagos y kilómetros son 100 % ficticios: "
               "sirven para probar la app sin exponer datos de Millennium. Los resultados oficiales del equipo están en el repositorio.")
st.caption("Cobranza preventiva · Millennium · THE CLAUDERS · HACK[CIS] UNI 2026")
c1, c2 = st.columns([3, 2])
caso = c1.segmented_control("Caso", [E1, E2], default=E1, label_visibility="collapsed") or E1
gps = c2.toggle("🛰️ Usar datos del vehículo (GPS)", value=(caso == E2), key=f"gps_{caso}",
                help="Suma el uso del vehículo (km, manejo de noche) a los pagos para calcular el riesgo.")
st.info("**Por cliente · regla original:** ¿qué clientes se atrasarán 7 días o más en alguna cuota de las próximas 2 semanas?" if caso == E1 else
        "**Por cuota · regla nueva:** de los clientes que hoy están al día, ¿qué cuota (del 2 al 15 de noviembre) se pagará con 7 días o más de atraso?")

with st.expander("📖 ¿Cómo leer esta app?"):
    if caso == E1:
        st.markdown("""
**¿Qué estás viendo?** Los clientes que tienen cuotas por vencer en las próximas 2 semanas, ordenados del que más
probablemente se atrase al que menos.

**Los 4 números de arriba**
- **Clientes evaluados:** cuántos clientes revisó la app.
- **Prioridad alta:** el 20% con más riesgo. Son a quienes hay que llamar primero.
- **🚕 Conductores en apuros:** usaron su vehículo mucho menos la última semana (señal de que están ganando menos).
- **X de cada 10:** de los clientes que terminan atrasándose, cuántos estaban en nuestra prioridad alta.

**Cada fila de la lista**
- **#:** su lugar en la lista (1 = el más urgente).
- **Riesgo:** qué tan probable es que se atrase 7 días o más (de 0% a 100%).
- **Prioridad:** 🔴 alta · 🟡 media · 🟢 baja.
- **¿Por qué?:** el motivo principal, en palabras simples.
- **Señales:** 🚕 si el conductor bajó mucho el uso de su vehículo.
- **Qué hacer:** la acción recomendada.

**Las pestañas:** 📋 la lista · 🔎 la ficha de un cliente con su historial · 🤖 un asistente al que le puedes preguntar ·
📥 los archivos que se entregan.

**🛰️ Usar datos del vehículo (GPS):** si lo activas, la app suma el uso del vehículo a los pagos para calcular el riesgo.
""")
    else:
        st.markdown("""
**¿Qué estás viendo?** Cada fila es **una cuota** (un pago semanal) que vence entre el 2 y el 15 de noviembre. Solo aparecen
clientes que **hoy están al día**: la idea es llamarlos antes de que se atrasen.

**Los 4 números de arriba**
- **Cuotas por vencer:** cuántas cuotas revisó la app (2 por cliente).
- **Prioridad alta:** el 20% con más riesgo. Son las primeras que hay que atender.
- **🚕 Conductores en apuros:** usaron su vehículo mucho menos la última semana (señal de que están ganando menos).
- **X de cada 10:** de las cuotas que terminan atrasándose, cuántas estaban en nuestra prioridad alta.

**Cada fila de la lista**
- **#:** su lugar en la lista (1 = la más urgente).
- **Cliente y Cuota:** de quién es y qué número de cuota es.
- **Vence:** el día en que debe pagarse.
- **Llamar el:** el mejor día para contactarlo (2 días antes de que venza).
- **Riesgo:** qué tan probable es que se pague con 7 días o más de atraso (de 0% a 100%).
- **Prioridad:** 🔴 alta · 🟡 media · 🟢 baja.
- **¿Por qué?:** el motivo principal, en palabras simples.
- **Señales:** 🚕 si el conductor bajó mucho el uso de su vehículo.
- **Qué hacer:** la acción recomendada.

**Las pestañas:** 📋 la lista · 🔎 la ficha de un cliente con sus 2 cuotas y su historial · 🤖 un asistente al que le
puedes preguntar · 📥 los archivos que se entregan.

**🛰️ Usar datos del vehículo (GPS):** si lo activas, la app suma el uso del vehículo a los pagos para calcular el riesgo.
""")

with st.spinner("Preparando la lista…"):
    M = modelo(caso, gps)
    APUROS = senales(caso)
p = M.pred.copy()
p["prioridad"] = p.segmento.str.split(":").str[0].map(PRIORIDAD)
cli_col = p.index.to_series() if caso == E1 else p.cli
p["apuros"] = cli_col.map(APUROS).values
p["senales"] = p.apuros.fillna("")
n_apuros = p.loc[p.apuros.notna()].index.size if caso == E1 else p[p.apuros.notna()].cli.nunique()
# modo demo (video/capturas públicas): muestra alias C-### en lugar de los códigos reales
DEMO = os.environ.get("MILLENNIUM_DEMO") == "1" or PRUEBA
_alias = {c: f"C-{i + 1:03d}" for i, c in enumerate(sorted(M.d.cli.unique()))}
def al(c):
    return _alias.get(c, c) if DEMO else c

# ======================= ENTREGABLE 1: por cliente =======================
if caso == E1:
    QUE = {"🔴 Alta": "Llamar hoy", "🟡 Media": "Enviar recordatorio por WhatsApp", "🟢 Baja": "Recordatorio automático"}
    p["que_hacer"] = p.prioridad.map(QUE)
    cap = M.metricas.loc["Ensamble RF+LogReg", "captura20"] if getattr(M, "metricas", None) is not None else 0.58
    de10 = int(round(10 * cap))
    alta = p[p.prioridad == "🔴 Alta"]
    kpis([(len(p), "Clientes evaluados", "con cuotas en las próximas 2 semanas"),
          (len(alta), "Prioridad alta", "llamar hoy"),
          (n_apuros, "🚕 Conductores en apuros", "usaron mucho menos su vehículo"),
          (f"{de10} de cada 10", "clientes que se atrasarán", "están en nuestra prioridad alta")])
else:
    QUE = {"🔴 Alta": "Llamar y ofrecer ayuda antes de que venza", "🟡 Media": "Enviar recordatorio por WhatsApp",
           "🟢 Baja": "Recordatorio automático"}
    p["que_hacer"] = p.prioridad.map(QUE)
    de10 = int(round(10 * M.validacion.recall20.mean()))
    alta = p[p.prioridad == "🔴 Alta"]
    kpis([(len(p), "Cuotas por vencer", f"{p.cli.nunique()} clientes al día"),
          (len(alta), "Prioridad alta", "llamar antes de que venzan"),
          (n_apuros, "🚕 Conductores en apuros", "usaron mucho menos su vehículo"),
          (f"{de10} de cada 10", "cuotas que se atrasarán", "están en nuestra prioridad alta")])

t1, t2, t4, t5 = st.tabs(["📋 Lista", "🔎 Cliente", "🤖 Asistente", "📥 Descargas"])

# ---------------- 1. lista ----------------
with t1:
    a, b = st.columns(2)
    prios = a.multiselect("Prioridad", list(PRIORIDAD.values()), default=["🔴 Alta"], key=f"p_{caso}")
    solo_apuros = b.checkbox("🚕 Solo conductores en apuros", key=f"ap_{caso}")
    v = p[p.prioridad.isin(prios)] if prios else p
    if solo_apuros:
        v = p[p.apuros.notna()] if not prios else v[v.apuros.notna()]
    if caso == E2:
        semana = st.radio("¿Qué cuotas?", ["Vencen esta semana (2–8 nov)", "Vencen la próxima (9–15 nov)", "Todas"], horizontal=True)
        if semana.startswith("Vencen esta"):
            v = v[v.fexp <= "2026-11-08"]
        elif semana.startswith("Vencen la"):
            v = v[v.fexp > "2026-11-08"]
        tabla = pd.DataFrame({"#": v["rank"], "Cliente": v.cli.map(al), "Cuota": v.n, "Vence": v.fexp.map(fecha), "Llamar el": v.dia_contacto.map(fecha),
                              "Riesgo": v.probabilidad, "Prioridad": v.prioridad,
                              "¿Por qué?": v.motivos.map(lambda m: " · ".join(m[:2]) if m else "—"),
                              "Señales": v.senales, "Qué hacer": v.que_hacer})
        lista(tabla, ["Vence", "Llamar el"], f"n_{caso}", "lista_cuotas.csv")
    else:
        tabla = pd.DataFrame({"#": v["rank"], "Cliente": v.index.map(al), "Riesgo": v.probabilidad, "Prioridad": v.prioridad,
                              "¿Por qué?": v.motivos.map(lambda m: " · ".join(m[:2]) if m else "—"),
                              "Señales": v.senales, "Qué hacer": v.que_hacer})
        lista(tabla, [], f"n_{caso}", "lista_clientes.csv")

# ---------------- 2. cliente ----------------
with t2:
    if caso == E1:
        c = st.selectbox("Cliente", p.index.tolist(), format_func=lambda x: f"{al(x)} · {p.loc[x, 'prioridad']}", key="c1")
        x = p.loc[c]
        with st.container(border=True):
            a, b = st.columns([1, 2])
            with a:
                riesgo(x.probabilidad, x.prioridad)
            b.markdown(f"👉 **{x.que_hacer}**\n\n**¿Por qué?**\n{porque(x.motivos)}")
        ap = x.apuros
    else:
        clientes = p.drop_duplicates("cli").cli.tolist()
        c = st.selectbox("Cliente", clientes, format_func=lambda x: f"{al(x)} · {p[p.cli == x].prioridad.iloc[0]}", key="c2")
        q = p[p.cli == c].sort_values("fexp")
        for col, (_, x) in zip(st.columns(len(q)), q.iterrows()):
            with col.container(border=True):
                st.markdown(f"**Cuota {x.n}** · vence el **{fecha(x.fexp)}**")
                riesgo(x.probabilidad, x.prioridad)
                st.markdown(f"👉 **{x.que_hacer}** (el {fecha(x.dia_contacto)})")
        st.markdown("**¿Por qué?**\n" + porque(q.sort_values("probabilidad", ascending=False).iloc[0].motivos))
        ap = q.apuros.iloc[0]
    if isinstance(ap, str):
        dato = "se atrasan casi el doble (28% contra 15%)" if caso == E2 else "se atrasan bastante más (42% contra 26%)"
        st.warning(f"**{ap}.** En la historia, los conductores que bajan así el uso de su vehículo {dato}: "
                   "conviene llamarlo antes y preguntarle si está teniendo problemas para trabajar.")
    iz, de = st.columns(2)
    iz.markdown("**Cómo ha pagado sus últimas cuotas**")
    iz.altair_chart(grafico_pagos(M, c), width="stretch")
    de.markdown("**Cuánto ha usado su vehículo (km por día)**")
    gk = grafico_km(M, c, caso == E2)
    if gk is not None:
        de.altair_chart(gk, width="stretch")
    else:
        de.info("Sin datos del vehículo.")

# ---------------- 4. asistente ----------------
with t4:
    from agente import ollama_disponible, Agente
    from agente_v2 import grok_disponible
    motor = "grok" if grok_disponible() else ("ollama" if ollama_disponible() else None)
    st.markdown("Pregúntale lo que necesites sobre " + ("los clientes" if caso == E1 else "las cuotas") + ", en tus palabras.")
    if motor is None:
        st.warning("En la versión pública el asistente está apagado: corre en la laptop del equipo con IA local, sin enviar datos a terceros." if PRUEBA
                   else "El asistente no está encendido en este momento.")
    else:
        clave_chat = f"chat_{caso}"
        st.session_state.setdefault(clave_chat, [])
        sug = (["¿A quién llamo primero hoy?", "Dame un resumen de la cartera", f"Explícame el cliente {al(p.index[0])}",
                "¿Cuántos clientes tienen prioridad alta?"] if caso == E1 else
               ["¿A quién llamo primero esta semana?", "Arma la agenda con 2 gestores", "Dame un resumen de las cuotas",
                "Redacta un WhatsApp para el cliente de mayor riesgo"])
        pregunta = None
        for col, s_ in zip(st.columns(2 if MOVIL else 4), sug):
            if col.button(s_, width="stretch", key=f"b_{caso}_{s_}"):
                pregunta = s_
        for m_ in st.session_state[clave_chat]:
            with st.chat_message(m_["role"]):
                st.markdown(m_["content"])
        pregunta = st.chat_input("Escribe tu pregunta…") or pregunta
        if pregunta:
            if caso == E1:
                ag = Agente(M, M.pred, gps_diario=tabla_gps(False))
            else:
                from agente_v3 import AgenteCuota
                ag = AgenteCuota(M, proveedor=motor)
            st.session_state[clave_chat].append({"role": "user", "content": pregunta})
            with st.chat_message("user"):
                st.markdown(pregunta)
            with st.chat_message("assistant"):
                with st.spinner("Pensando… (puede tardar cerca de un minuto)"):
                    try:
                        resp = ag.responder([{"role": m_["role"], "content": m_["content"]} for m_ in st.session_state[clave_chat]])
                    except Exception:
                        resp = "No pude responder ahora. Intenta de nuevo en un momento."
                if DEMO:
                    import re
                    resp = re.sub(r"CLI\d+", lambda m_: al(m_.group(0)), resp)
                st.markdown(resp)
            st.session_state[clave_chat].append({"role": "assistant", "content": resp})
        if st.session_state[clave_chat] and st.button("Borrar conversación", key=f"borrar_{caso}"):
            st.session_state[clave_chat] = []; st.rerun()

# ---------------- 5. descargas ----------------
with t5:
  if PRUEBA:
    st.info("Los archivos de entrega se generan con los datos reales de Millennium, así que solo están en la versión privada del equipo.")
  else:
      st.markdown("Los archivos oficiales que entregamos a Millennium. La columna **probabilidad** es un número entre 0 y 1 "
                  "(por ejemplo, 0.08 = 8% de probabilidad de atraso), tal como pide la plantilla.")
      a, b = st.columns(2)
      f1, f2 = DATA / "predicciones_contrato.csv", DATA / "predicciones_cuota.csv"
      with a.container(border=True):
          st.markdown("**Entregable 1 · por cliente**  \n492 clientes · regla original · solo pagos")
          if f1.exists():
              st.download_button("⬇️ predicciones_contrato.csv", f1.read_bytes(), "predicciones_contrato.csv", "text/csv")
      with b.container(border=True):
          st.markdown("**Entregable 2 · por cuota**  \n702 cuotas · regla nueva · pagos + GPS")
          if f2.exists():
              st.download_button("⬇️ predicciones_cuota.csv", f2.read_bytes(), "predicciones_cuota.csv", "text/csv")
      st.caption("Archivos confidenciales: solo para la entrega, no subirlos al repositorio.")
