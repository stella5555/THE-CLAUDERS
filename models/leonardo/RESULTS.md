# Resultados: leonardo / Ensamble RF + Regresión Logística (por contrato y por cuota)

## Resumen

| Campo | Valor |
|---|---|
| Autor / rama | `leonardo` |
| Fecha | 2026-12-02 |
| Script | `models/leonardo/src/entregables.py` (modelos en `modelo_v2.py` y `modelo_cuota.py`) |
| Versión del dataset Kaggle | 3 (incluye `parquet_nov/` y la plantilla por cuota) |

## Modelo

- **Algoritmo:** votación suave de Random Forest (400 árboles, `min_samples_leaf=10`) y Regresión Logística
  (`C=0.3`, estandarizada). Se probaron 8 algoritmos (LogReg, RF, HistGB, LightGBM, XGBoost, CatBoost, EBM y el
  ensamble); el ensamble fue el más estable ante cambios de regla.
- **Sin señal GPS ≠ 0 km:** un día cuenta "con señal" si tiene ≥ 720 puntos (~2 h); en días sin señal los km quedan
  como desconocidos y la cobertura se mide aparte.
- **`Refinanciada`:** no se trata como impaga en el Entregable 1 (regla original); en el Entregable 2 la población
  excluye a los contratos en mora al corte, refinanciadas incluidas, como indica el anuncio del 30-nov.

## Features

| Grupo | Features | Ventana | Fuente |
|---|---|---|---|
| Historial de pagos | atraso de la última y penúltima cuota, promedio, máximo, variabilidad, cuotas graves, abiertas, parciales, días al primer pago | todo el historial + últimas 2 y 4 cuotas | pagos |
| Tendencia | atraso reciente ponderado, pendiente de las últimas 4, racha de atrasos graves, recencia del último pago | últimas cuotas | pagos |
| Cuota (solo E2) | 1.ª o 2.ª de la quincena, días al vencimiento, pago adelantado | — | pagos |
| Uso del vehículo (solo E2) | km de la semana posterior al corte vs. su base, % de km nocturnos, días sin señal | 7 días + base de 21 | GPS |

Confirmación de corte temporal (ninguna feature usa información posterior al corte): [x] sí. Lo verifica
`tests/test_v2.py::test_sin_fuga_temporal`, que altera todo lo posterior al corte y comprueba que las features no cambian.

## Validación

Walk-forward estricto: para evaluar el corte T solo se entrena con cortes cuyo desenlace ya se conocía en T.

| Entregable | Variante | recall@top20 % modelo | recall@top20 % regla de pagos | AUC |
|---|---|---:|---:|---:|
| 1 (contrato) | ensamble, 20 variables de pagos | 0.579 | 0.530 | 0.862 |
| 1 (contrato) | + GPS (498 unidades) | 0.565 | 0.530 | — |
| 2 (cuota) | modelo por contrato sin ajustar | 0.688 | — | 0.842 |
| 2 (cuota) | por cuota, solo pagos | 0.708 | — | 0.842 |
| 2 (cuota) | **por cuota + 5 señales GPS (elegido)** | **0.703** | — | **0.857** |

Validación agrupada por contrato (más estable) para el Entregable 2: 0.659 solo pagos vs. 0.668 con GPS
(AUC 0.839 vs. 0.857), consistente en 3 repeticiones.

**Contraste con el pipeline oficial (`models/victor/`):** coincidencia del top 20 % de 92 % (E1) y 89 % (E2);
correlación de orden 0.94 (E1) y 0.84 (E2).

## Explicación para cobranzas

- Motivos en lenguaje simple a partir de SHAP (Random Forest) + aporte lineal (Regresión Logística), por ejemplo
  "últimamente paga con unos 8 días de atraso" o "tiene 2 cuotas vencidas todavía sin completar".
- Acción por prioridad: 🔴 llamar y ofrecer ayuda antes de que venza · 🟡 recordatorio por WhatsApp · 🟢 automático.

## Notas

- **Hallazgo 🚕 Conductor en apuros:** quien usa su vehículo al ≤ 60 % de lo habitual en la semana posterior al corte
  se atrasa casi el doble (27.8 % vs. 14.7 % por cuota; 41.6 % vs. 26.2 % por contrato). Los días sin señal, en cambio,
  no predicen atraso (14.9 % vs. 15.8 %): "sin señal no es inactividad".
- **El GPS cambia de valor según la pregunta:** por contrato no suma; por cuota, la semana justo antes del vencimiento
  sí (+1 punto de recall, +0.02 de AUC).
- **Más complejidad no ayudó:** 12 variables extra, pesos por recencia, LightGBM/ExtraTrees como tercer modelo y
  calibración quedaron dentro del ruido (±2 puntos con 3 semanas de prueba).
- Limitaciones: solo 6 cortes entrenables y 3 evaluables; no hay montos, así que se prioriza por probabilidad.
- Reglas de negocio parametrizadas en `src/config.py` (equivalente local de `eval/config.py`): [x] sí.
