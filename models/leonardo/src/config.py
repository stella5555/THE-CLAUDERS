"""Reglas de negocio parametrizadas en UN solo lugar.

Cuando Millennium anuncie el cambio de regla, se cambia aqui y se re-entrena.
"""
from dataclasses import dataclass, field
import pandas as pd


@dataclass
class Rules:
    umbral_dias: int = 7            # atraso grave: >= umbral_dias
    horizonte_dias: int = 14        # ventana de prediccion tras la fecha de corte
    refinanciada_es_impaga: bool = False  # definicion actual: NO es impaga
    fecha_datos: pd.Timestamp = field(default_factory=lambda: pd.Timestamp("2026-11-01"))
    corte_final: pd.Timestamp = field(default_factory=lambda: pd.Timestamp("2026-11-01"))
    primer_corte: pd.Timestamp = field(default_factory=lambda: pd.Timestamp("2026-09-06"))

    def cortes_entrenables(self):
        """Cortes semanales (domingos) cuya etiqueta ya es observable a fecha_datos."""
        ultimo = self.fecha_datos - pd.Timedelta(days=self.horizonte_dias + self.umbral_dias)
        return list(pd.date_range(self.primer_corte, ultimo, freq="7D"))


EXCEL = "millennium-cuotas-y-pagos-1nov.xlsx"
