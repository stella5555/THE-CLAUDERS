"""Plotly figures for the demo (no Streamlit dependency, easy to test)."""
from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from eval import config

TIER_COLORS = {"alto": "#c62828", "medio": "#ef8f00", "bajo": "#2e7d32"}
TIER_BG = {"alto": "#fde0e0", "medio": "#fff0d6", "bajo": "#e0f2e1"}
UP, DOWN, NEUTRAL, GRID = "#c62828", "#1565c0", "#607d8b", "#e0e0e0"
STICKY_LINE = 4          # "mora pegajosa" from 4 days (RESULTS.md bonus finding)


def _wrap(text: str, width: int = 46) -> str:
    return "<br>".join(textwrap.wrap(str(text), width=width)) or str(text)


def _base(fig: go.Figure, height: int, title: str | None = None) -> go.Figure:
    fig.update_layout(height=height, title=title, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=-0.2), font=dict(size=13))
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    return fig


def shap_bar(contrib: pd.DataFrame, top: int = 8) -> go.Figure:
    """Horizontal bars of the largest SHAP contributions (log-odds). Red raises the risk."""
    d = contrib.head(top).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=d["shap"], y=[_wrap(t) for t in d["texto"]], orientation="h",
        marker_color=[UP if v > 0 else DOWN for v in d["shap"]],
        hovertemplate="%{y}<br>SHAP %{x:+.3f}<extra></extra>"))
    fig.update_xaxes(title="Aporte al riesgo (SHAP, log-odds): rojo sube, azul baja", zeroline=True,
                     zerolinecolor="#455a64")
    return _base(fig, 120 + 46 * len(d))


def installment_chart(cuotas: pd.DataFrame, code: str, cutoff: pd.Timestamp,
                      delay_days: int = config.DELAY_DAYS) -> go.Figure:
    """Days late per installment. Paid: final lateness. Open: lateness so far at the cutoff.
    Lines at 4 days (sticky) and at the business threshold (7 by default)."""
    c = cuotas[(cuotas["client_code"] == code) & (cuotas["due_date"] <= cutoff)].sort_values("due_date").copy()
    paid = c["completed_date"].notna() & (c["completed_date"] <= cutoff)
    c["dias"] = np.where(paid, c["days_late"], (cutoff - c["due_date"]).dt.days)
    c["estado"] = np.where(paid, "pagada", "abierta (atraso a la fecha de corte)")
    fig = go.Figure()
    for estado, color in (("pagada", NEUTRAL), ("abierta (atraso a la fecha de corte)", UP)):
        d = c[c["estado"] == estado]
        fig.add_bar(x=d["due_date"], y=d["dias"], name=estado, marker_color=color,
                    hovertemplate="Vence %{x|%d %b}<br>%{y:.0f} días de atraso<extra></extra>")
    fig.add_hline(y=STICKY_LINE, line_dash="dot", line_color="#ef8f00",
                  annotation_text=f"{STICKY_LINE} días: la mora se vuelve pegajosa", annotation_position="top right",
                  annotation_bgcolor="rgba(255,255,255,0.85)")
    fig.add_hline(y=delay_days, line_dash="dash", line_color=UP,
                  annotation_text=f"{delay_days} días: umbral de mora", annotation_position="top left",
                  annotation_bgcolor="rgba(255,255,255,0.85)")
    fig.update_yaxes(title="Días de atraso (negativo = pagó antes)", zeroline=True, zerolinecolor="#455a64")
    fig.update_xaxes(title="Fecha de vencimiento de la cuota")
    return _base(fig, 330)


def gps_chart(gps: pd.DataFrame, unit: str, cutoff: pd.Timestamp, weeks: int = 8) -> go.Figure:
    """km/day with no-signal days as GAPS (NaN is never drawn as 0) plus shaded bands."""
    start = cutoff - pd.Timedelta(days=7 * weeks)
    g = gps[(gps["unit_code"] == unit) & (gps["date"] >= start) & (gps["date"] < cutoff)].sort_values("date")
    fig = go.Figure()
    km = g["km"].where(g["has_signal"])
    fig.add_scatter(x=g["date"], y=km, mode="lines+markers", name="km por día", connectgaps=False,
                    line=dict(color=DOWN, width=2), marker=dict(size=5),
                    hovertemplate="%{x|%d %b}<br>%{y:.0f} km<extra></extra>")
    roll = km.rolling(7, min_periods=3).mean()     # mean over days WITH signal only
    fig.add_scatter(x=g["date"], y=roll, mode="lines", name="media móvil 7 días (días con señal)",
                    connectgaps=True, line=dict(color="#ef8f00", dash="dash"))
    for d in g.loc[~g["has_signal"], "date"]:
        fig.add_vrect(x0=d - pd.Timedelta(hours=12), x1=d + pd.Timedelta(hours=12),
                      fillcolor="#9e9e9e", opacity=0.25, line_width=0)
    fig.add_scatter(x=[None], y=[None], mode="markers", name="sin señal GPS (no es 0 km)",
                    marker=dict(color="#9e9e9e", symbol="square", size=11))
    fig.update_yaxes(title="Kilómetros por día", rangemode="tozero")
    return _base(fig, 320)


def sticky_bar(rows: list[tuple[str, float]]) -> go.Figure:
    fig = go.Figure(go.Bar(x=[r[0] for r in rows], y=[r[1] for r in rows],
                           marker_color=["#2e7d32", "#9ccc65", "#ef8f00", "#c62828"],
                           text=[f"{r[1]:.1f}%" for r in rows], textposition="outside"))
    fig.update_yaxes(title="P(la cuota siguiente llega a 7+ días)", range=[0, 80], ticksuffix="%")
    fig.update_xaxes(title="Atraso de la cuota anterior")
    return _base(fig, 340)


def recall_bars(df: pd.DataFrame) -> go.Figure:
    d = df.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=d["recall@20%"], y=d["Modelo"], orientation="h", marker_color="#1565c0",
        error_x=dict(type="data", symmetric=False, array=d["IC sup"] - d["recall@20%"],
                     arrayminus=d["recall@20%"] - d["IC inf"]),
        text=[f"{v:.3f}" for v in d["recall@20%"]], textposition="inside"))
    fig.add_vline(x=0.2, line_dash="dot", line_color=NEUTRAL, annotation_text="azar 0.20")
    fig.add_vline(x=0.68, line_dash="dot", line_color=UP, annotation_text="techo 0.68")
    fig.update_xaxes(title="recall@top 20% (IC 95%)", range=[0, 0.75])
    return _base(fig, 420)


def tier_donut(counts: dict[str, int]) -> go.Figure:
    order = [t for t in ("alto", "medio", "bajo") if t in counts]
    fig = go.Figure(go.Pie(labels=order, values=[counts[t] for t in order], hole=0.55, sort=False,
                           marker_colors=[TIER_COLORS[t] for t in order]))
    return _base(fig, 240)
