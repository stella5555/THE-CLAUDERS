"""Genera el PDF: Investigacion de modelos de ML para el reto Millennium (HACK[CIS] 2026)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
                                PageBreak, KeepTogether)

RAIZ = Path(__file__).resolve().parent.parent
DATA = RAIZ / "data"
FIG = DATA / "figs"; FIG.mkdir(parents=True, exist_ok=True)
OUT = RAIZ / "Investigacion_Modelos_ML_Millennium.pdf"

AZUL, GRIS, VERDE, ROJO = colors.HexColor("#1F3A5F"), colors.HexColor("#5B6573"), colors.HexColor("#2E7D32"), colors.HexColor("#C62828")
CLARO = colors.HexColor("#EEF2F7")
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=16, textColor=AZUL, spaceBefore=6, spaceAfter=8)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, textColor=AZUL, spaceBefore=10, spaceAfter=5)
P_ = ParagraphStyle("P", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.6, leading=13.4, spaceAfter=5)
PS = ParagraphStyle("PS", parent=P_, fontSize=8.2, leading=10.5, textColor=GRIS)
CEL = ParagraphStyle("CEL", parent=P_, fontSize=8.3, leading=10.4, spaceAfter=0)
CELB = ParagraphStyle("CELB", parent=CEL, fontName="Helvetica-Bold", textColor=colors.white)
CAJA = ParagraphStyle("CAJA", parent=P_, backColor=CLARO, borderColor=AZUL, borderWidth=0.6, borderPadding=7, spaceBefore=6, spaceAfter=10)


def tabla(filas, anchos, cabecera=True, resaltar=None):
    data = [[Paragraph(str(c), CELB if (cabecera and i == 0) else CEL) for c in f] for i, f in enumerate(filas)]
    t = Table(data, colWidths=[a * cm for a in anchos], repeatRows=1 if cabecera else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#C9D1DC")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if cabecera:
        st.append(("BACKGROUND", (0, 0), (-1, 0), AZUL))
    for i in range(1, len(filas)):
        if i % 2 == 0:
            st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#F7F9FB")))
    for i in (resaltar or []):
        st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#E3F1E4")))
    t.setStyle(TableStyle(st))
    return t


def pie(c, doc):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(GRIS)
    c.drawString(2 * cm, 1.2 * cm, "THE CLAUDERS · HACK[CIS] UNI 2026 · Track Fintech (Millennium) · Uso interno del equipo")
    c.drawRightString(19 * cm, 1.2 * cm, f"Pág. {doc.page}")
    c.restoreState()


def pct(x):
    return "—" if pd.isna(x) else f"{100 * x:.1f}%"


def construir():
    RP = pd.read_pickle(DATA / "resultados_pagos.pkl")
    pil = pd.read_pickle(DATA / "resultados_piloto.pkl") if (DATA / "resultados_piloto.pkl").exists() else None
    base, E = RP["base"], RP["E"]
    # techo teorico de captura (ranking perfecto)
    R = RP["R"]
    prev = RP["prev"]
    techo = min(1, 0.2 / prev)

    # --- figura 1: captura por modelo (solo pagos)
    b = base.sort_values("captura20")
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    cols = ["#9AA5B1" if m.startswith("Regla") else ("#2E7D32" if m in ("RandomForest", "Ensamble RF+LogReg") else "#1F3A5F") for m in b.index]
    ax.barh(b.index, b.captura20 * 100, color=cols)
    ax.axvline(techo * 100, ls="--", c="#C62828", lw=1); ax.text(techo * 100 - 1, -0.9, f"techo teórico {techo*100:.0f}%", color="#C62828", ha="right", fontsize=8)
    ax.axvline(20, ls=":", c="gray", lw=1); ax.text(20.5, len(b) - 0.6, "azar 20%", color="gray", fontsize=8)
    for i, v in enumerate(b.captura20 * 100):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("Captura de atrasos en el top 20% (promedio walk-forward)"); ax.set_xlim(0, 85)
    ax.spines[["top", "right"]].set_visible(False); plt.tight_layout(); plt.savefig(FIG / "f1.png", dpi=200); plt.close()

    # --- figura 2: robustez escenarios
    piv = E.pivot_table(index="modelo", columns="escenario", values="captura20")
    sel = ["Ensamble RF+LogReg", "RandomForest", "LogReg", "XGBoost", "LightGBM", "CatBoost", "Regla: racha+abiertas"]
    piv = piv.loc[[s for s in sel if s in piv.index]]
    orden = ["Base: >=7 dias en 14 dias", "Umbral baja a 5 dias", "Umbral sube a 10 dias", "Horizonte baja a 7 dias", "Refinanciada cuenta como impaga"]
    piv = piv[[o for o in orden if o in piv.columns]]
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    im = ax.imshow(piv.values * 100, cmap="Greens", aspect="auto", vmin=25, vmax=70)
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([c.replace(" ", "\n", 2) for c in piv.columns], fontsize=7)
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]*100:.0f}", ha="center", va="center", fontsize=8)
    ax.set_title("Captura top 20% (%) al cambiar la regla de negocio", fontsize=9)
    plt.tight_layout(); plt.savefig(FIG / "f2.png", dpi=200); plt.close()

    s = []
    # ================= PORTADA
    s += [Spacer(1, 3.2 * cm),
          Paragraph("Investigación de modelos de Machine Learning", ParagraphStyle("T", parent=H1, fontSize=24, leading=29)),
          Paragraph("Reto Millennium · “Del volante a la cuota”", ParagraphStyle("T2", parent=H2, fontSize=15, textColor=GRIS)),
          Spacer(1, 0.6 * cm),
          Paragraph("Puntos de partida en Kaggle, modelos candidatos y pruebas con los datos reales del reto "
                    "(pagos de 498 contratos y piloto de GPS), incluida la robustez ante el cambio de regla de negocio.", P_),
          Spacer(1, 1.2 * cm),
          tabla([["Equipo", "THE CLAUDERS"], ["Evento", "HACK[CIS] UNI 2026 · Track dorado IA & Fintech"],
                 ["Fecha", "29 de noviembre de 2026"], ["Datos", "Cuotas y pagos al 1 nov (Excel) + API GPS Millennium Tracker"],
                 ["Confidencialidad", "Solo métricas agregadas. Sin datos de clientes. Ley 29733."]], [4, 11], cabecera=False),
          PageBreak()]

    # ================= RESUMEN
    mejor = base.index[0]
    s += [Paragraph("1. Resumen ejecutivo", H1),
          Paragraph(f"<b>Recomendación:</b> partir del enfoque de la competencia <b>American Express – Default Prediction</b> "
                    f"(misma métrica: captura de impagos en el top-k%) con las variables de cuotas de <b>Home Credit</b>, y usar como modelo "
                    f"un <b>ensamble Random Forest + Regresión Logística</b>. Es el más <b>estable</b>: queda primero o segundo en los "
                    f"5 escenarios de cambio de regla, re-entrena en menos de 1 segundo y se puede explicar a cobranzas.", CAJA),
          tabla([["Hallazgo", "Dato"],
                 ["Mejor modelo con solo pagos", f"{mejor}: captura {pct(base.captura20.iloc[0])} en el top 20% (techo teórico {pct(techo)}, azar 20%)"],
                 ["Ensamble RF+LogReg", f"captura {pct(base.loc['Ensamble RF+LogReg','captura20'])}, mejor calibración (Brier {base.loc['Ensamble RF+LogReg','brier']:.3f})"],
                 ["Regla simple sin ML (racha + cuotas abiertas)", f"captura {pct(base.loc['Regla: racha+abiertas','captura20'])}: es la línea base a superar"],
                 ["Boosting (XGBoost, LightGBM, CatBoost)", "rinden menos con tan pocos datos (500–1 500 filas) y se caen más al cambiar la regla"],
                 ["Cambio de regla", "la regla vive en un solo archivo (config.py): cambiarla y re-entrenar toma segundos"],
                 ["GPS (piloto, 60 unidades)", "Hallazgo: quienes se atrasan <b>trabajan más</b> (96% vs. 85% de días, 140 vs. 120 km/día). El GPS sube el AUC de los boosting (+0,04 a +0,06) pero aún no la captura top 20%: confirmar con las 498 unidades"]],
                [6, 10.5]),
          Spacer(1, 6),
          Paragraph("<b>Importante:</b> en Kaggle no existe un modelo entrenado que sirva tal cual (sería resolver el reto). "
                    "Lo reutilizable son <b>recetas</b>: cómo armar variables, cómo validar y qué algoritmo funciona. "
                    "Por eso cada punto de partida indica qué tomamos, qué quitamos y qué agregamos.", P_),
          PageBreak()]

    # ================= PROBLEMA
    s += [Paragraph("2. El problema en términos de Machine Learning", H1),
          tabla([["Elemento", "Definición"],
                 ["Unidad", "Contrato (vehículo) en una fecha de corte semanal (domingo)"],
                 ["Objetivo (y)", "1 si alguna cuota que vence en los 14 días siguientes al corte llega a ≥7 días de atraso"],
                 ["Datos de pagos", "498 contratos, 5 457 cuotas semanales (9 de historia + 2 a predecir: 2–15 nov)"],
                 ["Datos GPS", "API por unidad y día: puntos cada 5–8 s, sensores y eventos (1 sep – 31 oct)"],
                 ["Filas de entrenamiento", f"{RP['n']:,} (498 contratos × {len(RP['cortes'])} cortes: 6 sep – 11 oct). Prevalencia {pct(prev)}".replace(",", " ")],
                 ["Métrica del jurado", "Captura en top 20%: % de atrasos reales dentro del 20% marcado como más riesgoso"],
                 ["Restricción crítica", "Corte temporal: nada posterior al corte (romperlo anula la solución)"],
                 ["Cambio anunciado", "Una regla de negocio cambiará durante el evento → el pipeline debe re-entrenarse rápido"]],
                [4.2, 12.3]),
          Spacer(1, 6),
          Paragraph("<b>Por qué los datos son “pequeños”:</b> para entrenar hay que conocer el desenlace (14 días + 7 días de tolerancia "
                    "antes del 1 nov), lo que deja solo 6 cortes útiles. Con ~3 000 filas, los modelos profundos memorizan ruido; "
                    "ganan los modelos simples y regularizados.", P_),
          PageBreak()]

    # ================= KAGGLE
    s += [Paragraph("3. Puntos de partida en Kaggle (de más a menos parecido)", H1),
          Paragraph("Se revisaron competencias de impago de crédito, abandono con datos de uso y telemetría vehicular. "
                    "Ninguna combina cuotas semanales + GPS; estas cinco cubren cada pieza del reto:", P_),
          tabla([["#", "Competencia", "Por qué se parece", "Qué tomamos", "Qué quitamos"],
                 ["1", "<b>American Express – Default Prediction</b> (2022)", "Métrica = promedio de Gini y <b>“default rate captured at 4%”</b> (recall en el top-k), casi idéntica a la nuestra. Historial periódico por cliente.",
                  "Agregados por cliente: último, media, máx, desviación, último − media (tendencia). Validación por cliente.", "190 variables anónimas, ensambles gigantes, redes Transformer."],
                 ["2", "<b>Home Credit – Default Risk</b> (2018)", "Tabla <i>installments_payments</i>: fecha esperada vs. fecha real de cada cuota (= nuestro Excel).",
                  "Días de atraso (DPD), pagos parciales, “último pago atrasado”, ventanas recientes vs. históricas.", "Datos de buró, solicitudes previas, validación aleatoria."],
                 ["3", "<b>Home Credit – Credit Risk Model Stability</b> (2024)", "Mide la <b>estabilidad semana a semana</b> (Gini semanal con penalización por caída).",
                  "Evaluar por corte semanal y preferir el modelo estable, no el de mejor pico.", "Métrica explotable y el tamaño del dataset."],
                 ["4", "<b>KKBox Churn Prediction</b> (WSDM 2017)", "Actividad diaria + pagos → ¿deja de pagar? Es la hipótesis del reto: “usa menos → deja de pagar”.",
                  "Actividad reciente vs. propia historia (1 vs. 6 meses), “abandonó el periodo anterior”, top-k lift.", "Datos demográficos y de la app de música."],
                 ["5", "<b>AXA Driver Telematics</b> (2015)", "Viajes GPS crudos convertidos en variables.",
                  "Cuantiles de velocidad, tiempo en movimiento, paradas, maniobras bruscas.", "Identificar al conductor (fuera de alcance y de las reglas)."]],
                [0.6, 3.2, 4.4, 4.6, 3.7]),
          Spacer(1, 6),
          Paragraph("Fuentes: kaggle.com/competitions/amex-default-prediction (pestaña Evaluation, verificada); "
                    "kaggle.com/competitions/home-credit-credit-risk-model-stability (Evaluation, verificada: "
                    "estabilidad = media(gini) + 88·min(0, pendiente) − 0,5·std(residuos)); kaggle.com/c/home-credit-default-risk; "
                    "github.com/NoxMoon/home-credit-default-risk; github.com/YLTsai0609/Kaggle-kkbox-churn-prediction-top5-percentage; "
                    "github.com/PrincipalComponent-zz/AXA_Telematics.", PS),
          Paragraph("3.1 Notebooks concretos para revisar (verificados el 29 nov 2026)", H2),
          Paragraph("Son el código real de las competencias 1 y 2. Sirven para leer y mostrar en el pitch, "
                    "<b>no para descargarlos y correrlos</b>: usan datos de AMEX/Home Credit (decenas de GB) y "
                    "nuestro pipeline en <i>src/</i> ya adapta sus ideas a los datos de Millennium.", P_),
          tabla([["Notebook", "Reto", "Votos", "Qué mirar", "Dónde está en nuestro código"],
                 ["<b>XGBoost Starter – [0.793]</b> (Chris Deotte)<br/>kaggle.com/code/cdeotte/xgboost-starter-0-793",
                  "AMEX", "2 121", "Agregados por cliente (último, media, máx, std), validación por cliente, importancia de variables.",
                  "data.py → features_pagos(); experiment.py"],
                 ["<b>AMEX LightGBM Quickstart</b> (AmbrosM)<br/>kaggle.com/code/ambrosm/amex-lightgbm-quickstart",
                  "AMEX", "864", "Implementación de la métrica de captura, histograma de predicciones y <b>diagrama de calibración</b>.",
                  "experiment.py → captura_top(), Brier"],
                 ["<b>LightGBM with Simple Features</b> (jsaguiar)<br/>kaggle.com/code/jsaguiar/lightgbm-with-simple-features",
                  "Home Credit", "2 219", "Función de <i>installments_payments</i>: días de atraso (DPD), pagos parciales, agregados por cliente.",
                  "data.py → atr_ult, atr_max, parciales, graves"]],
                [4.8, 2.1, 1.3, 4.6, 3.7]),
          Spacer(1, 4),
          Paragraph("Los dos de AMEX tienen licencia Apache 2.0 (verificado); en cualquier caso, citar al autor si se reutiliza código. "
                    "Votos tomados de la página de cada notebook.", PS),
          PageBreak()]

    # ================= MODELOS
    s += [Paragraph("4. Modelos candidatos probados", H1),
          tabla([["Modelo", "Origen en Kaggle", "A favor", "En contra"],
                 ["Regresión Logística", "Línea base clásica de scoring", "Muy estable, explicable (coeficientes), calibrada, 0,02 s", "No capta interacciones"],
                 ["Random Forest", "AXA (2.º lugar), KKBox top 5%", "Robusto con pocos datos, no necesita escalar, importancia de variables", "Probabilidades menos calibradas"],
                 ["LightGBM", "Home Credit, AMEX (estándar ganador)", "Rápido, el mejor con muchos datos", "Con ~1 500 filas sobreajusta; inestable entre cortes"],
                 ["XGBoost", "Home Credit, AMEX", "Igual que LightGBM, algo más estable", "Igual que LightGBM"],
                 ["CatBoost", "Home Credit Stability", "Buen manejo de categóricas", "Lento y el peor en el corte más temprano"],
                 ["EBM (Explainable Boosting)", "Interpretabilidad (InterpretML)", "Explicación exacta por variable", "Lento; no gana en precisión aquí"],
                 ["<b>Ensamble RF + LogReg</b>", "Práctica estándar de ensamblar modelos diversos", "<b>Lo mejor de ambos: estable + calibrado</b>", "Explicación: se usa la de cada parte"]],
                [3.5, 4.2, 5, 3.8], resaltar=[7]),
          Spacer(1, 6),
          Paragraph("<b>Cómo se probó (validación walk-forward estricta):</b> para evaluar en el corte T solo se entrena con cortes cuyo "
                    "desenlace ya se conocía en T (corte + 21 días ≤ T), exactamente como en producción, donde el modelo final usa los "
                    "cortes hasta el 11 oct para predecir al 1 nov. Se evalúa en los cortes 27 sep, 4 oct y 11 oct. "
                    "Todas las variables usan solo información ≤ corte.", P_),
          PageBreak()]

    # ================= RESULTADOS PAGOS
    filas = [["Modelo", "Captura top 20%", "Peor corte", "AUC", "Brier (calibración)", "Entrena en"]]
    for m, rr in base.iterrows():
        filas.append([m, pct(rr.captura20), pct(rr.captura20_min), f"{rr.auc:.3f}", "—" if pd.isna(rr.brier) else f"{rr.brier:.3f}", "—" if rr.seg == 0 else f"{rr.seg:.2f} s"])
    s += [Paragraph("5. Resultados con los datos de pagos (498 contratos)", H1),
          Image(str(FIG / "f1.png"), width=16 * cm, height=8 * cm),
          tabla(filas, [4.6, 2.5, 2.2, 1.6, 3, 2.3], resaltar=[i for i, m in enumerate(base.index, 1) if m in ("RandomForest", "Ensamble RF+LogReg")]),
          Spacer(1, 6),
          Paragraph(f"<b>Lectura:</b> el techo teórico es {pct(techo)} (solo cabe el 20% de los contratos y se atrasa el {pct(prev)}). "
                    "Los mejores modelos capturan ~58%, es decir, ~80% del máximo posible. La regla simple ya logra ~53%: "
                    "el ML aporta, pero la mejora debe venir de <b>nuevas señales (GPS)</b>, no de modelos más complejos.", P_),
          PageBreak()]

    # ================= GPS
    s += [Paragraph("6. Piloto de GPS: ¿el uso del vehículo anticipa el atraso?", H1)]
    if pil is not None:
        H, C = pil["H"], pil["C"]
        s += [Paragraph(f"Piloto con <b>{pil['n_unidades']} unidades</b> elegidas al azar ({pil['n_filas']} filas, prevalencia {pct(pil['prev'])}). "
                        "AUC de cada señal sola: 0,50 = no sirve; más lejos de 0,50 = más informativa "
                        "(por debajo de 0,50 significa que valores bajos indican riesgo).", P_)]
        hf = [["Señal GPS", "AUC sola", "Promedio: se atrasan", "Promedio: al día"]]
        NOMBRES = {"gps_frac_trabajados_base": "% días trabajados (semanas 2-4 previas)", "gps_km_dia_base": "km por día (semanas 2-4 previas)",
                   "gps_h_mov_base": "horas en movimiento por día (base)", "gps_frac_trabajados_w1": "% días trabajados (última semana)",
                   "gps_km_dia_w2": "km por día (penúltima semana)", "gps_h_mov_w1": "horas en movimiento (última semana)",
                   "gps_frac_noche_w1": "% de km de noche (22h-5h)", "gps_exceso_w1": "puntos a > 90 km/h (última semana)",
                   "gps_parado_largo_w1": "alertas de estacionado largo (última semana)", "gps_delta_trabajados": "cambio en % días trabajados vs. base",
                   "gps_ratio_km": "km última semana / km base", "gps_km_dia_w1": "km por día (última semana)"}
        for _, rr in H.head(10).iterrows():
            hf.append([NOMBRES.get(rr.senal, rr.senal.replace("gps_", "")), f"{rr.auc:.3f}", f"{rr.media_atraso:.2f}", f"{rr.media_al_dia:.2f}"])
        s += [tabla(hf, [6, 2.5, 4, 4]), Spacer(1, 8)]
        cm_ = C.groupby(["modelo", "set"]).captura20.mean().unstack(1)
        ca = C.groupby(["modelo", "set"]).auc.mean().unstack(1)
        cf = [["Modelo", "Captura: solo pagos", "+ GPS completo (23)", "+ GPS compacto (6)", "AUC: solo pagos", "AUC + GPS completo"]]
        for m in cm_.sort_values("solo_pagos", ascending=False).index:
            def c(v, ref):
                d_ = v - ref
                col = "#2E7D32" if d_ > 0.005 else ("#C62828" if d_ < -0.005 else "#5B6573")
                return f"{pct(v)} <font color='{col}'>({d_*100:+.1f})</font>"
            cf.append([m, pct(cm_.loc[m, "solo_pagos"]), c(cm_.loc[m, "pagos_gps"], cm_.loc[m, "solo_pagos"]),
                       c(cm_.loc[m, "pagos_gps_compacto"], cm_.loc[m, "solo_pagos"]),
                       f"{ca.loc[m,'solo_pagos']:.3f}", c(ca.loc[m, "pagos_gps"], ca.loc[m, "solo_pagos"]).replace("%", "")])
        s += [Paragraph("Comparación con las mismas filas (validación agrupada por contrato, 5 folds × 3 repeticiones):", P_),
              tabla(cf, [3.6, 2.4, 2.9, 2.9, 2.3, 2.6]), Spacer(1, 6),
              Paragraph(pil.get("lectura", ""), P_),
              Paragraph("<b>Cautela:</b> con este tamaño de muestra las diferencias de pocos puntos pueden ser ruido. "
                        "La conclusión firme requiere descargar las 498 unidades (≈6–8 h).", PS)]
    else:
        s += [Paragraph("Pendiente: la descarga del piloto no había terminado al generar este documento.", P_)]
    s += [PageBreak()]

    # ================= ROBUSTEZ
    ef = [["Escenario simulado", "Prevalencia", "Ensamble RF+LogReg", "Random Forest", "LogReg", "LightGBM", "Regla simple"]]
    for esc in orden:
        sub = E[E.escenario == esc].set_index("modelo")
        if len(sub) == 0:
            continue
        g = lambda m: pct(sub.captura20.get(m, np.nan))
        ef.append([esc, pct(sub.prevalencia.iloc[0]), g("Ensamble RF+LogReg"), g("RandomForest"), g("LogReg"), g("LightGBM"), g("Regla: racha+abiertas")])
    s += [Paragraph("7. Robustez ante el cambio de regla de negocio", H1),
          Paragraph("La página del reto anuncia que cambiará una regla de negocio. No se sabe cuál, así que se simularon las más "
                    "probables y se re-entrenó cada modelo desde cero:", P_),
          Image(str(FIG / "f2.png"), width=16.3 * cm, height=7.7 * cm),
          tabla(ef, [4.6, 1.9, 2.4, 2, 1.7, 1.8, 2.1]), Spacer(1, 6),
          Paragraph("<b>Lectura:</b> los boosting (LightGBM, XGBoost, CatBoost) se desploman cuando la regla deja menos cortes "
                    "de entrenamiento (umbral 10 días). El ensamble RF+LogReg se mantiene entre los mejores en todos los escenarios "
                    "(con umbral de 10 días la regla simple lo supera: hay muy pocos datos para entrenar, otra razón para tener siempre "
                    "la regla como respaldo). "
                    "<b>La robustez real viene del diseño:</b> la regla está parametrizada en <font face='Courier'>src/config.py</font> "
                    "(umbral, horizonte, tratamiento de refinanciadas) y todo el pipeline la lee de ahí.", P_),
          PageBreak()]

    # ================= RECOMENDACION
    s += [Paragraph("8. Recomendación y siguientes pasos", H1),
          tabla([["Pieza", "Decisión"],
                 ["Plantilla de partida", "AMEX (métrica top-k + agregados por cliente) + variables de cuotas de Home Credit"],
                 ["Modelo principal", "Ensamble Random Forest + Regresión Logística (estable, calibrado, explicable)"],
                 ["Modelo a vigilar", "LightGBM / CatBoost + GPS: son los que más ganan con el GPS (AUC +0,06 en el piloto). Si con las 498 unidades superan al ensamble, se suman a él"],
                 ["Validación", "Walk-forward estricto por corte semanal (nunca aleatoria)"],
                 ["Explicación por alerta", "Coeficientes de LogReg + importancia/SHAP de RF → “motivo” en lenguaje de cobranzas"],
                 ["Cambio de regla", "Editar src/config.py → volver a correr → nuevo CSV en minutos"]],
                [4.5, 12]),
          Spacer(1, 8),
          Paragraph("<b>Siguientes pasos</b>", H2),
          Paragraph("1) Descargar el GPS de las 498 unidades y repetir la comparación pagos vs. pagos+GPS. "
                    "2) Generar el CSV obligatorio con el corte del 1 nov. "
                    "3) Traducir las variables más importantes en segmentos de cobranza (dejó de trabajar, trabaja menos, "
                    "trabaja normal pero no paga, GPS desconectado). "
                    "4) Conectar el agente de IA que explica cada alerta y propone la acción. "
                    "5) Confirmar en la consulta privada el formato exacto del CSV.", P_),
          Paragraph("<b>Código (repositorio del equipo, sin datos):</b> src/config.py (reglas), src/data.py (etiqueta y variables de pagos), "
                    "src/gps_features.py (variables GPS), src/experiment.py (banco de pruebas), src/descargar_gps.py (descarga reanudable), "
                    "src/piloto_gps.py, src/resultados_pagos.py, src/informe_pdf.py.", PS)]

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="Investigación de modelos de ML – Reto Millennium", author="THE CLAUDERS")
    doc.build(s, onFirstPage=pie, onLaterPages=pie)
    print("PDF:", OUT)


if __name__ == "__main__":
    construir()
