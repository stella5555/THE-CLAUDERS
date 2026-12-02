"""Plotly figures for the v005 playbook pages (no Streamlit dependency)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import charts


def capture_chart(curve: pd.DataFrame, n_positive: int, share: float,
                  real_top20: dict[str, tuple[int, int, float]] | None = None) -> go.Figure:
    """% of delinquencies captured vs % of contracts contacted: model, payment rule and random.

    ``share`` (0-1) marks the selected capacity. ``real_top20`` adds the real backtest points at 20%."""
    x = curve["n"] / max(curve["n"].max(), 1) * 100
    pos = max(n_positive, 1)
    fig = go.Figure()
    fig.add_scatter(x=x, y=curve["modelo"] / pos * 100, mode="lines", name="Ranking del modelo",
                    line=dict(color=charts.DOWN, width=3))
    fig.add_scatter(x=x, y=curve["regla"] / pos * 100, mode="lines", name="Regla de pagos (baseline)",
                    line=dict(color="#ef8f00", width=3))
    fig.add_scatter(x=x, y=curve["azar"] / pos * 100, mode="lines", name="Al azar",
                    line=dict(color=charts.NEUTRAL, dash="dot"))
    if real_top20:
        fig.add_scatter(x=[20, 20], y=[real_top20["modelo"][2] * 100, real_top20["regla"][2] * 100],
                        mode="markers+text", name="Backtest real (top 20%)", textposition="middle right",
                        text=[f"{real_top20['modelo'][2]:.1%}", f"{real_top20['regla'][2]:.1%}"],
                        marker=dict(color="black", size=11, symbol="diamond"))
    fig.add_vline(x=share * 100, line_dash="dash", line_color=charts.UP,
                  annotation_text=f"tu capacidad: {share:.0%}", annotation_position="top left")
    fig.update_xaxes(title="% de contratos contactados (ordenados por cada criterio)", ticksuffix="%", range=[0, 100])
    fig.update_yaxes(title="% de atrasos que quedan cubiertos", ticksuffix="%", range=[0, 102])
    return charts._base(fig, 380)


def break_even_chart(weekly_fee: float, delay_cost: float, p: float, weeks_options=(1, 2, 4)) -> go.Figure:
    """Break-even drop in P(delinquency) (pp) as the discount grows, one line per offer length."""
    d = np.arange(0, 31)
    fig = go.Figure()
    for w, color in zip(weeks_options, ("#2e7d32", "#ef8f00", "#c62828")):
        fig.add_scatter(x=d, y=weekly_fee * d / 100 * w / delay_cost * 100, mode="lines", name=f"{w} semana(s)",
                        line=dict(color=color, width=3))
    fig.add_hline(y=p * 100, line_dash="dash", line_color=charts.DOWN,
                  annotation_text=f"riesgo actual del contrato: {p:.0%} (techo de lo que se puede reducir)",
                  annotation_position="top left")
    fig.update_xaxes(title="Descuento sobre la cuota (%)", ticksuffix="%")
    fig.update_yaxes(title="Reducción de probabilidad necesaria (pp)", ticksuffix=" pp", rangemode="tozero")
    return charts._base(fig, 340)


def rising_bar(df: pd.DataFrame) -> go.Figure:
    d = df.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=d["Cambio (pp)"], y=d["Contrato"], orientation="h",
        marker_color=[charts.UP if v else charts.NEUTRAL for v in d["Sube de nivel"]],
        text=[f"{a:.0f}% -> {b:.0f}%" for a, b in zip(d["Prob. antes (%)"], d["Prob. ahora (%)"])],
        textposition="inside"))
    fig.update_xaxes(title="Cambio de probabilidad vs la semana anterior (pp). Rojo: sube de nivel")
    return charts._base(fig, 120 + 26 * len(d))


def impact_curve_chart(knots: dict[str, np.ndarray], capacity: float) -> go.Figure:
    """% of delinquencies reached vs % of contracts contacted from the REAL knots of ``impact.e1_knots``
    (conservative figure at 20%, pooled points elsewhere), plus random. The vertical line is the user's capacity."""
    x = knots["capacity"] * 100
    fig = go.Figure()
    for key, name, color in (("modelo", "Ranking del modelo", charts.DOWN), ("referencia", "Regla de pagos (baseline)", "#ef8f00")):
        y = knots[key] * 100
        fig.add_scatter(x=x, y=y, mode="lines+markers", name=name, line=dict(color=color, width=3),
                        marker=dict(size=[0 if v == 0 else (13 if abs(c - 20) < 1e-9 else 8) for v, c in zip(y, x)],
                                    symbol=["circle" if abs(c - 20) > 1e-9 else "diamond" for c in x]),
                        hovertemplate="%{x:.0f}% de contratos -> %{y:.1f}% de atrasos<extra>" + name + "</extra>")
    fig.add_scatter(x=[0, 30], y=[0, 30], mode="lines", name="Al azar", line=dict(color=charts.NEUTRAL, dash="dot"))
    fig.add_vline(x=capacity * 100, line_dash="dash", line_color=charts.UP,
                  annotation_text=f"tu capacidad: {capacity:.0%}", annotation_position="top left")
    fig.update_xaxes(title="% de contratos contactados (ordenados por cada criterio)", ticksuffix="%", range=[0, 32])
    fig.update_yaxes(title="% de atrasos alcanzados", ticksuffix="%", range=[0, 90])
    return charts._base(fig, 360)
