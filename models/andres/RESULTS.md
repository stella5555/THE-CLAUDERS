# Resultados: Andrés / entregable 2 (predicción por cuota), versión 001

Solo cifras agregadas. Parte de la rama `victor` (v008).

## Resumen

| Campo | Valor |
|---|---|
| Autor / rama | Andrés / `andres-v001` |
| Fecha | 2026-11-30 |
| Script | `models/andres/cuota.py` (`uv run python -m models.andres.cuota`) |
| Datos | Excel de cuotas y pagos al 1 nov. **Sin GPS** (etapa 1) |
| Modelo entregado | Regresión logística por cuota, solo pagos |
| Salida | `data_real/outputs/andres/predicciones_cuota.csv` (702 filas, no se versiona) |

## Modelo

- Una fila por cuota. Variables de pagos de Victor (`models/victor/features.py`) más variables de la cuota
  (días hasta el vencimiento, semana, día, número, pago iniciado). Selección de 14 dentro del entrenamiento.
- Excluye contratos en mora al corte; el filtro coincide con las 702 filas de la plantilla.
- `Refinanciada` en la ventana a predecir nunca es positiva.
- Cuota ya pagada a tiempo antes del corte: probabilidad 0.
- Entrenamiento: solo cuotas cuyo plazo de 7 días ya había vencido en el corte de prueba (sin fuga temporal).

## Backtest (cortes 2026-10-04 y 2026-10-11: 1526 cuotas, 228 atrasadas, top 20 % = 306)

| Modelo | 10-04 | 10-11 | Ambos | recall@20 % | precisión@20 % |
|---|---:|---:|---:|---:|---:|
| **Logística por cuota** | 88/118 | 79/110 | 167/228 | **0.732** | 0.546 |
| LightGBM por cuota | 82/118 | 81/110 | 163/228 | 0.715 | 0.533 |
| LightGBM por contrato (enfoque de Victor adaptado) | 82/118 | 80/110 | 162/228 | 0.711 | 0.529 |
| Regla de pagos | 77/118 | 74/110 | 151/228 | 0.662 | 0.493 |

Intervalo del 95 % de la diferencia de recall (remuestreo por contrato, 1000 repeticiones):
logística menos regla +0.055 [-0.005, +0.116]; logística menos contrato +0.023 [-0.009, +0.065].

## Límites

- Ambos intervalos incluyen 0: la ventaja no está demostrada con estos datos.
- El modelo se eligió con los mismos cortes con que se reporta, así que la cifra es algo optimista.
- Solo dos cortes de prueba y pocas semanas de historia.
- La evaluación oficial mira impagos al 30 nov; en el backtest solo hay pagos hasta el 1 nov.

## Pendiente

- Probar GPS anterior a cada vencimiento (etapa 2).
- Motivo y acción de cobranza por cuota en alerta.

## Alertas y agente de cobranza (añadido a la versión 001)

| Pieza | Archivo | Comando |
|---|---|---|
| Motivo y acción por cuota (top 20 %: 141 de 702) | `alertas.py`, `policy.json` | `uv run python -m models.andres.alertas` |
| Agente con herramientas, registro y aprobación humana | `agente.py` | `uv run python -m models.andres.agente reglas --demo` |

- Motivos: lista cerrada de hechos de pago; solo se citan si son ciertos. No explican la causa del atraso.
- Sin GPS, así que no se afirma nada sobre capacidad de generar ingresos.
- Motivo principal en las 141 alertas: atrasos repetidos 101, atrasos recientes 26, cuota abierta 14.
- El agente por reglas trabaja en local. El modo `llm` solo usa una cartera ficticia y no se ha probado
  contra la API real (solo con un cliente simulado).
- El agente propone; aprobar o rechazar es un comando aparte que ejecuta una persona. No envía mensajes.
- Límite: las 141 alertas son de 71 clientes; quien tiene dos cuotas en alerta recibe dos tareas separadas.
