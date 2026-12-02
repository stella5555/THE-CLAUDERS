"""Vista POR CUOTA de la app v3 (Entregable 2, regla del 30-nov)."""
import time
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

AZUL, ROJO, VERDE, AMBAR, GRIS = "#1F3A5F", "#C62828", "#2E7D32", "#E0A800", "#9AA5B1"
SEGS = ["Alto: actuar antes del vencimiento", "Medio: recordatorio", "Bajo: seguimiento normal"]
CORTE = pd.Timestamp("2026-11-01")


def plan_cuotas(p, gestores=2, llamadas_dia=15, antelacion=2):
    """Agenda por capacidad: cuotas de mayor riesgo, cada una ANTES de su vencimiento (lun-sab, 2-14 nov)."""
    dias = [d for d in pd.date_range(CORTE + pd.Timedelta(days=1), "2026-11-14") if d.dayofweek < 6]
    cap = gestores * llamadas_dia
    sel = p.head(min(cap * len(dias), len(p))).copy()
    sel["ideal"] = (sel.fexp - pd.Timedelta(days=antelacion)).clip(lower=dias[0])
    carga, asign = {d: 0 for d in dias}, []
    for i, x in sel.sort_values(["ideal", "probabilidad"], ascending=[True, False]).iterrows():
        dia = next((d for d in sorted(dias, key=lambda d: (d > x.fexp, abs((d - x.ideal).days), d)) if carga[d] < cap), None)
        if dia is not None:
            carga[dia] += 1
            asign.append((i, dia))
    A = sel.loc[[i for i, _ in asign]].copy()
    A["dia"] = [d for _, d in asign]
    A["a_tiempo"] = A.dia <= A.fexp
    im = {"frac": len(A) / len(p), "cobertura": A.probabilidad.sum() / p.probabilidad.sum(),
          "a_tiempo": float(A.a_tiempo.mean()) if len(A) else np.nan}
    return A.sort_values(["dia", "probabilidad"], ascending=[True, False]), im


def render(M3, demo, cod, gps_diario, resultados):
    p = M3.pred
    val = M3.validacion.recall20.mean()
    st.title("🚗 Del volante a la cuota · v3")
    st.caption("Vista POR CUOTA · regla del 30 de noviembre (Entregable 2) · clientes al día · GPS hasta el 8 de noviembre")
    alto = p[p.segmento.str.startswith("Alto")]
    k = st.columns(5)
    k[0].metric("Cuotas evaluadas", len(p), f"{p.cli.nunique()} clientes al día", delta_color="off")
    k[1].metric("Atrasos esperados", f"{p.probabilidad.sum():.0f}")
    k[2].metric("Recall@20% (validado)", f"{val:.0%}", "métrica oficial del Entregable 2", delta_color="off")
    k[3].metric("Actuar antes del vencimiento", len(alto), f"{alto.probabilidad.sum():.0f} atrasos esperados", delta_color="off")
    k[4].metric("Vencen esta semana (2–8 nov)", int((alto.posicion == 1).sum()), "del grupo Alto", delta_color="off")

    t = st.tabs(["📊 Resumen", "🧭 Qué cambió", "📅 Agenda por cuota", "📋 Cuotas", "🔎 Cliente", "🤖 Asistente IA", "📦 Entregables"])

    with t[0]:
        g = p.groupby([p.fexp.dt.strftime("%a %d/%m").rename("vence"), "segmento"]).probabilidad.sum().reset_index()
        orden = p.sort_values("fexp").fexp.dt.strftime("%a %d/%m").unique().tolist()
        st.markdown("**Atrasos esperados por día de vencimiento.** Cada barra es un día en que vencen cuotas: el color indica "
                    "cuánto del riesgo está en el grupo que hay que contactar antes.")
        st.altair_chart(alt.Chart(g).mark_bar().encode(
            x=alt.X("vence:N", sort=orden, title=None), y=alt.Y("probabilidad:Q", title="Atrasos esperados"),
            color=alt.Color("segmento:N", scale=alt.Scale(domain=SEGS, range=[ROJO, AMBAR, VERDE]), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["vence", "segmento", alt.Tooltip("probabilidad:Q", format=".1f")]), width="stretch")
        st.info(f"**Lectura:** el 20% de las cuotas ({len(alto)}) concentra {alto.probabilidad.sum() / p.probabilidad.sum():.0%} "
                f"de los atrasos esperados. Son clientes que hoy están al día: actuar antes del vencimiento es prevención.")

    with t[1]:
        st.markdown("**¿La nueva regla y la nueva información nos hicieron cambiar la lógica? Sí, en tres puntos, y lo medimos:**")
        st.markdown("1. **La unidad pasa a ser la cuota** (1.ª o 2.ª de la quincena, días al vencimiento, pago adelantado).\n"
                    "2. **Entrenamos solo con clientes al día** en cada corte histórico, igual que la población que se evalúa "
                    "(nuestra definición reproduce exactamente las 702 cuotas de la plantilla).\n"
                    "3. **Ahora sí usamos GPS:** la semana posterior al corte, justo antes del vencimiento, aporta señal "
                    "(en el problema por contrato no la aportaba).")
        r1, r2 = resultados
        if r1 is not None:
            S = r1["S"]
            tab = pd.DataFrame({"Recall@20% (walk-forward)": S[("recall20", "mean")], "AUC": S[("auc", "mean")]})
            st.markdown("**Validación temporal estricta (3 semanas de prueba)**")
            st.dataframe(tab.style.format({"Recall@20% (walk-forward)": "{:.1%}", "AUC": "{:.3f}"}), width="stretch")
        if r2 is not None:
            S2 = r2.groupby("set")[["recall20", "auc"]].mean()
            st.markdown("**Validación agrupada por cliente (todas las semanas, 3 repeticiones): más estable**")
            st.dataframe(S2.rename(columns={"recall20": "Recall@20%", "auc": "AUC"}).style.format({"Recall@20%": "{:.1%}", "AUC": "{:.3f}"}), width="stretch")
        st.caption("Elegimos 'por cuota + GPS compacto (5 señales)': rinde como el GPS completo y es explicable. "
                   "El Entregable 1 se mantiene con la regla original y sin datos posteriores al 1 de noviembre.")

    with t[2]:
        st.markdown("**Agenda por capacidad:** se contactan las cuotas de mayor riesgo, cada una 2 días antes de su vencimiento.")
        a, b = st.columns(2)
        g_ = a.number_input("Gestores", 1, 20, 2, key="g3")
        l_ = b.number_input("Contactos por gestor al día", 5, 80, 10, key="l3")
        A, im = plan_cuotas(p, int(g_), int(l_))
        m = st.columns(3)
        m[0].metric("Cuotas contactadas", len(A), f"{im['frac']:.0%} del total", delta_color="off")
        m[1].metric("Atrasos esperados cubiertos", f"{im['cobertura']:.0%}", f"vs. {im['frac']:.0%} al azar")
        m[2].metric("Contactadas antes de vencer", f"{im['a_tiempo']:.0%}")
        A2 = A.assign(Día=A.dia.dt.strftime("%a %d/%m"), Cliente=A.cli.map(cod), Cuota=A.n, Vence=A.fexp.dt.strftime("%d/%m"), Riesgo=A.probabilidad)
        st.altair_chart(alt.Chart(A2[["Día"]]).mark_bar(color=AZUL).encode(x=alt.X("Día:N", sort=None, title=None), y=alt.Y("count():Q", title="Contactos"))
                        .properties(height=150), width="stretch")
        st.dataframe(A2[["Día", "Cliente", "Cuota", "Vence", "Riesgo", "accion"]].rename(columns={"accion": "Acción"}), hide_index=True, width="stretch", height=360,
                     column_config={"Riesgo": st.column_config.ProgressColumn("Riesgo", format="%.0f%%", min_value=0, max_value=1)})
        st.download_button("⬇️ Descargar agenda (CSV)", A2[["Día", "Cliente", "Cuota", "Vence", "Riesgo", "accion"]].to_csv(index=False).encode("utf-8-sig"),
                           "agenda_cuotas.csv", "text/csv")

    with t[3]:
        f1, f2 = st.columns(2)
        segs = f1.multiselect("Segmento", SEGS, default=[SEGS[0]], key="s3")
        sem = f2.radio("Vencimiento", ["Todas", "2–8 nov", "9–15 nov"], horizontal=True)
        v = p[p.segmento.isin(segs)] if segs else p
        if sem != "Todas":
            v = v[v.fexp <= "2026-11-08"] if sem.startswith("2") else v[v.fexp > "2026-11-08"]
        st.dataframe(pd.DataFrame({"Prioridad": v["rank"], "Cliente": v.cli.map(cod), "Cuota": v.n, "Vence": v.fexp.dt.strftime("%a %d/%m"),
                                   "Riesgo": v.probabilidad, "Confianza": v.confianza, "Acción": v.accion,
                                   "¿Por qué?": v.motivos.map(lambda m: " · ".join(m) if m else "—")}),
                     hide_index=True, width="stretch", height=520,
                     column_config={"Riesgo": st.column_config.ProgressColumn("Riesgo", format="%.0f%%", min_value=0, max_value=1),
                                    "¿Por qué?": st.column_config.TextColumn(width="large")})

    with t[4]:
        clis = p.drop_duplicates("cli").cli.tolist()
        c = st.selectbox("Cliente", clis, format_func=lambda x: f"{cod(x)} · riesgo máx. {p[p.cli == x].probabilidad.max():.0%}")
        q = p[p.cli == c]
        cols = st.columns(len(q))
        for col, (i, x) in zip(cols, q.iterrows()):
            col.metric(f"Cuota {x.n} · vence {x.fexp:%a %d/%m}", f"{x.probabilidad:.0%}", x.segmento.split(":")[0], delta_color="off")
            col.caption(f"**{x.accion}.** " + ("; ".join(x.motivos) if x.motivos else ""))
        iz, de = st.columns(2)
        h = M3.d.loc[M3.d.cli == c, ["n", "fexp", "fcomp"]].copy()
        h["estado"] = np.where(h.fexp > CORTE, "Por vencer", np.where(h.fcomp.isna() | (h.fcomp > CORTE), "Abierta al corte", "Completada"))
        h["atraso"] = np.where(h.fcomp.notna() & (h.fcomp <= CORTE), (h.fcomp - h.fexp).dt.days, np.where(h.fexp <= CORTE, (CORTE - h.fexp).dt.days, np.nan))
        iz.markdown("**Historial de pagos**")
        iz.altair_chart(alt.Chart(h.tail(20)).mark_bar().encode(
            x=alt.X("n:O", title="N.º de cuota"), y=alt.Y("atraso:Q", title="Días de atraso"),
            color=alt.Color("estado:N", scale=alt.Scale(domain=["Completada", "Abierta al corte", "Por vencer"], range=[AZUL, ROJO, GRIS]),
                            legend=alt.Legend(orient="bottom", title=None))), width="stretch")
        de.markdown(f"**Qué empuja el riesgo de la cuota {q.iloc[0].n}** (pts, SHAP)")
        ex = M3.explicacion(q.index[0])
        de.altair_chart(alt.Chart(ex).mark_bar().encode(
            x=alt.X("aporte_pts:Q", title="Aporte al riesgo (pts)"), y=alt.Y("variable:N", sort="-x", title=None),
            color=alt.condition("datum.aporte_pts > 0", alt.value(ROJO), alt.value(VERDE))), width="stretch")
        G = gps_diario
        code = M3.cli_code.get(c)
        if G is not None and code in set(G.unit_code):
            gg = G[G.unit_code == code].copy()
            gg["periodo"] = np.where(gg.dia > CORTE, "Semana extra (1–8 nov)", np.where(gg.con_senal, "Con señal", "Sin señal"))
            st.markdown("**Uso del vehículo (km/día).** En naranja, la semana extra que habilitó el cambio de regla.")
            st.altair_chart(alt.Chart(gg.assign(km0=gg.km.fillna(0))).mark_bar().encode(
                x=alt.X("dia:T", title=None), y=alt.Y("km0:Q", title="km/día"),
                color=alt.Color("periodo:N", scale=alt.Scale(domain=["Con señal", "Sin señal", "Semana extra (1–8 nov)"], range=[VERDE, GRIS, AMBAR]),
                                legend=alt.Legend(orient="bottom", title=None))).properties(height=170), width="stretch")

    with t[5]:
        from agente_v3 import AgenteCuota
        from agente import ollama_disponible
        from agente_v2 import grok_disponible
        motor = "grok" if grok_disponible() else ("ollama" if ollama_disponible() else None)
        st.markdown(f"**Asistente por cuota** · motor: **{'Grok' if motor == 'grok' else 'Ollama local' if motor else 'sin motor'}** · "
                    "ve solo alias (C-###), nunca códigos reales.")
        if motor is None:
            st.warning("No hay motor de IA disponible (enciende Ollama).")
        else:
            st.session_state.setdefault("chat3", [])
            sug = ["¿Qué cuotas vencen esta semana con más riesgo?", "Arma la agenda con 3 gestores y 10 llamadas al día",
                   "Resumen de las 702 cuotas", "Explícame el cliente de mayor riesgo y redáctale un WhatsApp"]
            pregunta = None
            for col, s_ in zip(st.columns(4), sug):
                if col.button(s_, key="b3" + s_):
                    pregunta = s_
            for m_ in st.session_state.chat3:
                with st.chat_message(m_["role"]):
                    st.markdown(m_["content"] if not demo else m_["alias"])
            pregunta = st.chat_input("Pregunta sobre las cuotas…", key="ci3") or pregunta
            if pregunta:
                ag = AgenteCuota(M3, proveedor=motor)
                st.session_state.chat3.append({"role": "user", "content": pregunta, "alias": ag.seud.ocultar(pregunta)})
                with st.chat_message("user"):
                    st.markdown(pregunta)
                with st.chat_message("assistant"):
                    t0 = time.time()
                    with st.spinner("Pensando (motor local, puede tardar ~1 min)…"):
                        try:
                            resp = ag.responder([{"role": m_["role"], "content": m_["content"]} for m_ in st.session_state.chat3])
                        except Exception as e:
                            resp = f"El asistente no pudo responder ({type(e).__name__})."
                    st.markdown(ag.seud.ocultar(resp) if demo else resp)
                    st.caption(f"{time.time() - t0:.0f} s · 🔧 " + " · ".join(h_["herramienta"] for h_ in ag.registro))
                st.session_state.chat3.append({"role": "assistant", "content": resp, "alias": ag.seud.ocultar(resp)})

    with t[6]:
        from pathlib import Path
        D = Path(__file__).resolve().parent.parent / "data"
        st.markdown("**Los dos archivos de entrega, reproducibles con un comando:** `python src/entregables.py`")
        a, b = st.columns(2)
        f1, f2 = D / "predicciones_contrato.csv", D / "predicciones_cuota.csv"
        a.markdown("**Entregable 1 · predicciones_contrato.csv**  \nRegla original, por contrato, solo datos hasta el 1-nov. 492 filas.")
        if f1.exists():
            a.download_button("⬇️ predicciones_contrato.csv", f1.read_bytes(), "predicciones_contrato.csv", "text/csv")
        b.markdown("**Entregable 2 · predicciones_cuota.csv**  \nRegla del 30-nov, por cuota, GPS hasta el 8-nov. 702 filas.")
        if f2.exists():
            b.download_button("⬇️ predicciones_cuota.csv", f2.read_bytes(), "predicciones_cuota.csv", "text/csv")
        st.caption("Ambos archivos contienen solo códigos anonimizados y probabilidades. Son confidenciales: no subirlos al repositorio.")
