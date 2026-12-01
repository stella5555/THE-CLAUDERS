# Resultados: Victor / pipeline pagos + GPS (LightGBM, backtest walk-forward)

Este archivo se genera con `uv run python -m models.victor.run_all`; solo contiene métricas agregadas y hallazgos genéricos
(sin códigos de cliente ni de unidad, sin datos fila a fila, sin coordenadas).

## Resumen

| Campo | Valor |
|---|---|
| Autor / rama | Victor / `victor` |
| Fecha | 2026-12-01 |
| Commit | `08d28e2` (commit con el código del pipeline) |
| Notebook / script | `models/victor/` (paquete; comando único: `uv run python -m models.victor.run_all`) |
| Versión del dataset Kaggle | 2 |
| Modelo entregado | Pagos, LightGBM |

## Modelo

- Algoritmo e hiperparámetros clave: LightGBM muy regularizado (160 arboles,
  learning_rate 0.03, 4 hojas, profundidad máxima
  3, min_child_samples 40, subsample
  0.7, colsample 0.6, lambda L2
  20.0), promedio de 5 semillas. Selección de variables dentro del fold
  de entrenamiento (top 14 por ganancia en modelos de pagos, top 22 en los demas). También se
  evaluan regresión logística (winsorizada, estandarizada, C=0.1) y la regla determinista de `eval/README.md`.
- Como se maneja "sin señal GPS" (no es 0 km): la agregación diaria produce una fila por unidad y día incluso sin
  reportes (`has_signal = False`, métricas en NULL). Los promedios de uso se calculan solo sobre días CON señal y la
  cobertura se modela explicitamente (share de días sin señal, racha más larga sin señal, días desde la última señal,
  días disponibles en la ventana).
- Como se trata `Refinanciada` (no es impaga): nunca es etiqueta positiva por si sola (etiqueta 0) y como feature
  solo se reconoce cuando la cuota siguiente ya tenía un pago al corte; no cuenta como atraso.
- Etiqueta: contrato = 1 si alguna cuota que vence en (corte, corte + 14] llega a 7+ días de atraso
  (completada con atraso >= umbral, o abierta al 2026-11-01 con vencimiento + umbral <= 2026-11-01); 0 si todas
  son negativas conocidas; contratos con cuotas de etiqueta desconocida (censura) se excluyen.
- Distancia diaria: suma de deltas positivos del odómetro entre puntos consecutivos, descartando saltos físicamente
  imposibles (> 130 km/h por el tiempo transcurrido + 3 km) y reinicios; si no hay odómetro o el día supera
  1000 km, se usa la suma de `distance_km` de los segmentos de conducción. "En movimiento" = velocidad > 3 km/h
  (`ignition` no se usa por ser poco confiable). Conducción nocturna = 22:00-05:00 hora de Lima.

## Features

| Grupo | Features | Ventana | Usa GPS / pagos |
|---|---|---|---|
| Atraso vigente | cuotas abiertas, antigüedad máxima y suma de atraso de cuotas abiertas, abiertas con 7+ días | al corte | pagos |
| Historial de atraso | media/max/desv. de atraso, share de cuotas con >= 1 y >= 7 días, cuotas tardías en las últimas 4, semanas desde el último pago a tiempo | histórico al corte | pagos |
| Tendencia de pago | último atraso, último - media, diferencia de las dos últimas, media de las 3 últimas | histórico al corte | pagos |
| Forma de pago | días hasta el primer pago (media/max/último), pagos parciales abiertos, cuotas fraccionadas completadas, pagos adelantados de la ventana, día de vencimiento | al corte | pagos |
| Uso del vehículo | km/día, horas de conducción, horas activas, viajes, días trabajados, velocidad, ralentí, horario | 7, 14 y 28 días previos (días con señal) | GPS |
| Cambio de uso | cociente últimos 7 días / 3 semanas previas (km, horas, viajes, días trabajados), 14 vs 14, 3 vs 28 | 7 vs 21, 14 vs 14, 3 vs 28 | GPS |
| Cobertura | share de días sin señal, racha sin señal, días desde la última señal, banderas de disponibilidad | 7, 14 y 28 días | GPS |
| Conducción | eventos bruscos por 100 km, share nocturno, velocidad máxima, eventos del dispositivo (manipulación, bateria) | 7, 14 y 28 días | GPS |

Confirmación de corte temporal (ninguna feature usa información posterior al corte): [x] sí. Pagos censurados al
as-of (una cuota completada despues del corte cuenta como abierta; `n_payments` no se usa); GPS solo de los días
anteriores al as-of. Tests en `tests/test_victor_leakage.py`.

## Validación (protocolo de `eval/README.md`)

Walk-forward: cada corte de prueba se entrena solo con cortes anteriores (los dos domingos de septiembre
2026-09-20, 2026-09-27 se usan solo para entrenar). Nunca KFold aleatorio.

| Corte (as-of) | Rol | Contratos con etiqueta | Positivos | Tasa base | recall@20% máximo posible |
|---|---|---:|---:|---:|---:|
| 2026-09-20 | solo entrenamiento | 498 | 137 | 0.275 |  |
| 2026-09-27 | solo entrenamiento | 498 | 141 | 0.283 |  |
| 2026-10-04 | prueba | 498 | 142 | 0.285 | 0.704 |
| 2026-10-11 | prueba | 498 | 147 | 0.295 | 0.680 |
| 2026-10-18 | prueba | 404 | 126 | 0.312 | 0.643 |

### Tabla del template (modelo entregado vs baseline de pagos del equipo)

| Corte | Variante | recall@top20% modelo | recall@top20% baseline pagos (regla) | Mejora | AUC modelo | AUC baseline |
|---|---|---:|---:|---:|---:|---:|
| 2026-10-18 | todos | 0.635 (80/126) | 0.365 (46/126) | +0.270 | 0.951 | 0.827 |
| 2026-10-18 | solo atrasos nuevos | 0.762 (48/63) | 0.667 (42/63) | +0.095 | 0.919 | 0.880 |
| 2026-10-11 | todos | 0.605 (89/147) | 0.388 (57/147) | +0.218 | 0.886 | 0.799 |
| 2026-10-11 | solo atrasos nuevos | 0.628 (49/78) | 0.577 (45/78) | +0.051 | 0.831 | 0.821 |
| 2026-10-04 | todos | 0.585 (83/142) | 0.415 (59/142) | +0.169 | 0.878 | 0.816 |
| 2026-10-04 | solo atrasos nuevos | 0.659 (54/82) | 0.604 (50/82) | +0.055 | 0.849 | 0.842 |
| pooled | todos | 0.607 (252/415) | 0.390 (162/415) | +0.217 | 0.904 | 0.814 |
| pooled | solo atrasos nuevos | 0.677 (151/223) | 0.612 (136/223) | +0.065 | 0.862 | 0.846 |

### Comparación de modelos (pooled, todos los atrasos)

| Modelo | Capturados / positivos | recall@top20% [IC95%] | precisión@20% | lift@20% | AUC [IC95%] | Δ recall vs pagos-LightGBM [IC95%] |
|---|---:|---:|---:|---:|---:|---:|
| Regla de pagos (eval/README) | 162 / 415 | 0.390 [0.327, 0.448] | 0.577 | 1.94 | 0.814 [0.777, 0.848] | -0.217 [-0.286, -0.159] |
| Pagos, regresión logística | 251 / 415 | 0.605 [0.547, 0.669] | 0.893 | 3.01 | 0.902 [0.872, 0.929] | -0.002 [-0.020, 0.014] |
| Pagos, LightGBM | 252 / 415 | 0.607 [0.547, 0.672] | 0.897 | 3.03 | 0.904 [0.874, 0.930] | ref. |
| Solo GPS, regresión logística | 111 / 415 | 0.267 [0.225, 0.314] | 0.395 | 1.33 | 0.633 [0.591, 0.680] | -0.340 [-0.413, -0.267] |
| Solo GPS, LightGBM | 140 / 415 | 0.337 [0.296, 0.386] | 0.498 | 1.68 | 0.682 [0.639, 0.726] | -0.270 [-0.337, -0.204] |
| Pagos + GPS (solo cambio/cobertura), LightGBM | 251 / 415 | 0.605 [0.547, 0.669] | 0.893 | 3.01 | 0.905 [0.876, 0.932] | -0.002 [-0.012, 0.007] |
| Pagos + GPS, regresión logística | 257 / 415 | 0.619 [0.547, 0.680] | 0.915 | 3.09 | 0.906 [0.877, 0.933] | +0.012 [-0.013, 0.025] |
| Pagos + GPS, LightGBM | 252 / 415 | 0.607 [0.548, 0.674] | 0.897 | 3.03 | 0.910 [0.883, 0.934] | +0.000 [-0.008, 0.012] |

IC95% por bootstrap sobre contratos (1000 remuestreos, un contrato lleva todas sus filas de cortes).

### Comparación de modelos (pooled, solo atrasos nuevos)

Excluye contratos que ya tenian una cuota abierta con 7+ días de atraso al corte.

| Modelo | Capturados / positivos | recall@top20% [IC95%] | precisión@20% | lift@20% | AUC [IC95%] | Δ recall vs pagos-LightGBM [IC95%] |
|---|---:|---:|---:|---:|---:|---:|
| Regla de pagos (eval/README) | 136 / 223 | 0.612 [0.548, 0.698] | 0.632 | 3.04 | 0.846 [0.799, 0.885] | -0.065 [-0.114, -0.009] |
| Pagos, regresión logística | 152 / 223 | 0.682 [0.612, 0.749] | 0.704 | 3.39 | 0.860 [0.810, 0.901] | +0.004 [-0.025, 0.032] |
| Pagos, LightGBM | 151 / 223 | 0.677 [0.607, 0.750] | 0.699 | 3.37 | 0.862 [0.816, 0.903] | ref. |
| Solo GPS, regresión logística | 58 / 223 | 0.260 [0.189, 0.321] | 0.269 | 1.29 | 0.599 [0.548, 0.656] | -0.417 [-0.516, -0.326] |
| Solo GPS, LightGBM | 76 / 223 | 0.341 [0.278, 0.406] | 0.352 | 1.69 | 0.665 [0.616, 0.717] | -0.336 [-0.426, -0.246] |
| Pagos + GPS (solo cambio/cobertura), LightGBM | 151 / 223 | 0.677 [0.609, 0.752] | 0.699 | 3.37 | 0.863 [0.817, 0.903] | +0.000 [-0.017, 0.030] |
| Pagos + GPS, regresión logística | 151 / 223 | 0.677 [0.608, 0.745] | 0.699 | 3.37 | 0.866 [0.819, 0.907] | +0.000 [-0.031, 0.031] |
| Pagos + GPS, LightGBM | 151 / 223 | 0.677 [0.616, 0.755] | 0.699 | 3.37 | 0.873 [0.831, 0.912] | +0.000 [-0.018, 0.035] |

### recall@top20% por corte (capturados / positivos)

| Modelo | 2026-10-04 | 2026-10-11 | 2026-10-18 | pooled |
|---|---:|---:|---:|---:|
| Regla de pagos (eval/README) | 0.415 (59/142) | 0.388 (57/147) | 0.365 (46/126) | 0.390 (162/415) |
| Pagos, regresión logística | 0.577 (82/142) | 0.612 (90/147) | 0.627 (79/126) | 0.605 (251/415) |
| Pagos, LightGBM | 0.585 (83/142) | 0.605 (89/147) | 0.635 (80/126) | 0.607 (252/415) |
| Solo GPS, regresión logística | 0.289 (41/142) | 0.259 (38/147) | 0.254 (32/126) | 0.267 (111/415) |
| Solo GPS, LightGBM | 0.373 (53/142) | 0.306 (45/147) | 0.333 (42/126) | 0.337 (140/415) |
| Pagos + GPS (solo cambio/cobertura), LightGBM | 0.585 (83/142) | 0.599 (88/147) | 0.635 (80/126) | 0.605 (251/415) |
| Pagos + GPS, regresión logística | 0.599 (85/142) | 0.639 (94/147) | 0.619 (78/126) | 0.619 (257/415) |
| Pagos + GPS, LightGBM | 0.585 (83/142) | 0.612 (90/147) | 0.627 (79/126) | 0.607 (252/415) |

### AUC por corte

| Modelo | 2026-10-04 | 2026-10-11 | 2026-10-18 | pooled |
|---|---:|---:|---:|---:|
| Regla de pagos (eval/README) | 0.816 | 0.799 | 0.827 | 0.814 |
| Pagos, regresión logística | 0.877 | 0.884 | 0.951 | 0.902 |
| Pagos, LightGBM | 0.878 | 0.886 | 0.951 | 0.904 |
| Solo GPS, regresión logística | 0.629 | 0.634 | 0.638 | 0.633 |
| Solo GPS, LightGBM | 0.705 | 0.658 | 0.683 | 0.682 |
| Pagos + GPS (solo cambio/cobertura), LightGBM | 0.874 | 0.890 | 0.951 | 0.905 |
| Pagos + GPS, regresión logística | 0.878 | 0.893 | 0.954 | 0.906 |
| Pagos + GPS, LightGBM | 0.882 | 0.894 | 0.956 | 0.910 |

### Sensibilidad: entrenamiento purgado (sin etiquetas del futuro)

Solo se entrena con cortes cuyas etiquetas ya eran completamente conocidas en la fecha de prueba (corte + 14 + 7 días).
Con muy poco entrenamiento los modelos se mantienen: el resultado no depende de esa filtración suave.

| Modelo | 2026-10-11 | 2026-10-18 | pooled |
|---|---:|---:|---:|
| Regla de pagos (eval/README) | 0.388 / AUC 0.799 | 0.365 / AUC 0.827 | 0.377 / AUC 0.813 |
| Pagos, regresión logística | 0.605 / AUC 0.880 | 0.627 / AUC 0.945 | 0.615 / AUC 0.910 |
| Pagos, LightGBM | 0.612 / AUC 0.876 | 0.619 / AUC 0.943 | 0.615 / AUC 0.910 |
| Solo GPS, LightGBM | 0.313 / AUC 0.624 | 0.278 / AUC 0.614 | 0.297 / AUC 0.618 |
| Pagos + GPS (solo cambio/cobertura), LightGBM | 0.612 / AUC 0.883 | 0.619 / AUC 0.946 | 0.615 / AUC 0.915 |
| Pagos + GPS, LightGBM | 0.612 / AUC 0.888 | 0.627 / AUC 0.947 | 0.619 / AUC 0.917 |

## Robustez ante cambios de regla

Millennium anuncio que cambiara una regla de la dinamica durante el evento. `models/victor/stress_test.py` reejecuta el
backtest completo (etiquetas, features, folds, modelos) con la regla cambiada, sobre los datos reales: umbral de atraso
(5/7/10/14 días), horizonte (7/14/21), fraccion gestionada (10-30%), combinaciones, `Refinanciada` como impaga, pago
parcial como atraso, mínimo de 4 cuotas de historial y cortes una semana antes. Cada fila se compara con la regla de pagos
y con la variante pagos+GPS.

| Escenario | Que cambia | Folds de prueba | Positivos | Techo | Modelo pagos | Baseline | Δ recall [IC95%] | Variante GPS | Modelo elegido | s |
|---|---|---|---:|---:|---|---|---|---|---|---:|
| ref | reglas actuales (7 días, 14 días, top 20%) | 10-04, 10-11, 10-18 | 415 | 0.677 | 0.607 (252/415) | 0.390 (162/415) | +0.217 [+0.160, +0.284] | 0.607 (252/415) | pay_lgbm | 23 |
| delay_5 | umbral de atraso 5 días | 10-04, 10-11, 10-18 | 533 | 0.538 | 0.512 (273/533) | 0.341 (182/533) | +0.171 [+0.120, +0.229] | 0.512 (273/533) | pay_lgbm | 23 |
| delay_10 | umbral de atraso 10 días | 10-04, 10-11, 10-18 | 221 | 1.000 | 0.665 (147/221) | 0.484 (107/221) | +0.181 [+0.105, +0.278] | 0.692 (153/221) | pay_gps_lgbm | 24 |
| delay_14 | umbral de atraso 14 días | 10-04, 10-11 | 93 | 1.000 | 0.591 (55/93) | 0.495 (46/93) | +0.097 [+0.003, +0.268] | 0.624 (58/93) | pay_gps_lgbm | 21 |
| horizon_7 | horizonte 7 días | 10-04, 10-11, 10-18 | 344 | 0.872 | 0.674 (232/344) | 0.404 (139/344) | +0.270 [+0.204, +0.343] | 0.674 (232/344) | pay_lgbm | 23 |
| horizon_21 | horizonte 21 días | 10-04, 10-11 | 317 | 0.577 | 0.552 (175/317) | 0.372 (118/317) | +0.180 [+0.130, +0.245] | 0.555 (176/317) | pay_lgbm | 16 |
| top_0.10 | se gestiona el 10% de contratos | 10-04, 10-11, 10-18 | 415 | 0.340 | 0.328 (136/415) | 0.145 (60/415) | +0.183 [+0.129, +0.239] | 0.325 (135/415) | pay_lgbm | 23 |
| top_0.15 | se gestiona el 15% de contratos | 10-04, 10-11, 10-18 | 415 | 0.508 | 0.477 (198/415) | 0.263 (109/415) | +0.214 [+0.164, +0.279] | 0.480 (199/415) | pay_lgbm | 22 |
| top_0.25 | se gestiona el 25% de contratos | 10-04, 10-11, 10-18 | 415 | 0.846 | 0.723 (300/415) | 0.513 (213/415) | +0.210 [+0.150, +0.271] | 0.718 (298/415) | pay_lgbm | 23 |
| top_0.30 | se gestiona el 30% de contratos | 10-04, 10-11, 10-18 | 415 | 0.990 | 0.795 (330/415) | 0.634 (263/415) | +0.161 [+0.107, +0.226] | 0.793 (329/415) | pay_lgbm | 28 |
| combo_5d_14d | umbral 5 días y horizonte 14 días | 10-04, 10-11, 10-18 | 533 | 0.538 | 0.512 (273/533) | 0.341 (182/533) | +0.171 [+0.120, +0.229] | 0.512 (273/533) | pay_lgbm | 30 |
| combo_7d_21d | umbral 7 días y horizonte 21 días | 10-04, 10-11 | 317 | 0.577 | 0.552 (175/317) | 0.372 (118/317) | +0.180 [+0.130, +0.245] | 0.555 (176/317) | pay_lgbm | 19 |
| refinanced_unpaid | Refinanciada cuenta como impaga | 10-04, 10-11, 10-18 | 418 | 0.672 | 0.603 (252/418) | 0.376 (157/418) | +0.227 [+0.168, +0.293] | 0.605 (253/418) | pay_lgbm | 26 |
| partial_late | pago parcial (fraccionada en curso) cuenta como atraso | 10-04, 10-11, 10-18 | 422 | 0.671 | 0.600 (253/422) | 0.389 (164/422) | +0.211 [+0.157, +0.276] | 0.602 (254/422) | pay_lgbm | 26 |
| min_hist_4 | se excluyen contratos con menos de 4 cuotas de historial | 10-04, 10-11, 10-18 | 415 | 0.677 | 0.600 (249/415) | 0.390 (162/415) | +0.210 [+0.157, +0.281] | 0.600 (249/415) | pay_lgbm | 18 |
| cutoff_minus_7d | todos los cortes una semana antes | 09-27, 10-04, 10-11 | 430 | 0.698 | 0.586 (252/430) | 0.419 (180/430) | +0.167 [+0.117, +0.230] | 0.588 (253/430) | pay_lgbm | 22 |

- 16 escenarios sobre datos reales (0 rotos, 0 en que el modelo pierde con la regla de pagos). Δ recall del modelo vs regla de pagos: de +0.097 a +0.270; el IC95% pareado excluye 0 en 16 de 16 (todos los atrasos).
- Cortes que dejan de ser observables con la nueva regla (se descartan solos): delay_14 (10-18), horizon_21 (10-18), combo_7d_21d (10-18).
- Modelo elegido distinto al entregado: delay_10 -> pay_gps_lgbm, delay_14 -> pay_gps_lgbm. Mayor ganancia de la variante GPS: delay_14 (+0.032 [-0.028, +0.093]).
- Lectura: estas cifras son pooled sobre los cortes observables de cada escenario y sirven solo para comparar escenarios entre si. El titular conservador del proyecto sigue siendo el de los cortes 2026-10-04 y 2026-10-11 (recall@20% cercano a 0.60 contra 0.40 de la regla), no el pooled de 3 cortes.
- Detalle por corte, variante "solo atrasos nuevos" y sensibilidad purgada en `$OUTPUT_DIR/stress/stress_summary.md`. Δ recall = modelo de pagos menos regla de pagos, pooled, todos los atrasos.

## Explicación para cobranzas

- Señales principales (en lenguaje de negocio): atraso vigente de cuotas abiertas, historial de demora al pagar y
  empeoramiento reciente. Contratos en los que cada familia aparece entre sus 3 motivos: historial de atrasos y demora al pagar: 62% de los contratos; empeoramiento reciente: 50% de los contratos; cuotas abiertas / atraso vigente: 50% de los contratos.
- Motivo y acción de cobranza propuestos por alerta: motivos desde los 3 mayores aportes SHAP positivos (TreeExplainer,
  promedio de semillas), uno por familia, redactados en español; la acción sale de la familia de mayor prioridad
  y el tier (alto = top 20%, medio hasta 50%, bajo = resto: {'bajo': 246, 'medio': 147, 'alto': 99}). Banderas de contexto GPS
  (uso cayó >= 40% o >= 2 días sin señal, fuera del score): cobertura GPS: 0.8%; uso del vehículo (GPS): 3.9%. Las acciones son recomendaciones: ninguna
  sanción sin revisión humana.

## Notas

- **Hipótesis (usa el GPS antes del atraso): parcialmente respaldada, sin valor predictivo incremental.** En cuotas con
  7+ días de atraso el uso diario fue 11 pp menor en la semana previa al vencimiento
  (IC95% [-0.221, +0.022]) y 16 pp menor en la semana del vencimiento
  (IC95% [-0.322, -0.018]): la caída es más simultánea que anticipada. AUC
  univariado del cambio de km (7 vs 21 días) = 0.474 [0.444, 0.497]. Bandera "uso cayó >= 30%":
  tasa de atraso 36.8% vs 27.9%. Agregar GPS al modelo de pagos cambia el recall@20% pooled en
  +0.000 (IC95% [-0.008, 0.012]) y el AUC en
  +0.006 (IC95% [-0.002, 0.015]).
- Solo GPS: recall@20% 0.337 (azar 0.200), AUC 0.682; hay información, pero no suma nada
  una vez conocido el historial de pagos (p. ej., la conducción nocturna deja de discriminar entre contratos con historial limpio).
- Decisión del modelo: mayor recall@20% pooled entre los modelos LightGBM = 0.607; empatan (diferencia < 1 pp, unos 4 de 415 positivos): Pagos, LightGBM, Pagos + GPS (solo cambio/cobertura), LightGBM, Pagos + GPS, LightGBM; gana el más simple: Pagos, LightGBM. Mejor modelo absoluto por recall (incluye logísticos): Pagos + GPS, regresión logística (0.619), dentro del ruido (IC95% de la diferencia incluye 0). Los modelos logisticos se reportan como referencia; el entregable
  usa LightGBM para poder explicar con SHAP TreeExplainer. Los empates en el criterio principal se resuelven por
  simplicidad, por eso el modelo entregado no usa GPS. La variante pagos+GPS se entrega como archivo alterno.
- **Hallazgo bonus**: la mora se vuelve pegajosa desde los 4 días de atraso. Probabilidad de que la cuota siguiente llegue
  a 7+ días: 3.9% si la anterior fue a tiempo, 7.3% si se atraso 1-3 días,
  29.1% si 4-6 días y 68.3% si 7+ días. Solo 46% de los atrasos de
  prueba ya tenía una cuota abierta con 7+ días; 45% venía con atrasos menores visibles y
  8% con historial limpio. Conviene adelantar la gestión preventiva al día 3-4.
- Limitaciones: el recall@20% tiene un techo de 0.68 (tasa base ~30%); el corte
  2026-10-18 tiene censura parcial; probabilidades calibradas a la tasa base de entrenamiento
  (28.9%); pocos datos (9 semanas de pagos, 61 días de GPS) y folds que comparten contratos.
- Reglas de negocio parametrizadas en `eval/config.py`: [x] sí (umbral 7 días, horizonte 14 días, top
  20%, cortes). Cambiar una regla es editar esa linea y volver a ejecutar `uv run python -m models.victor.run_all`.

## Entregable 2: probabilidad por cuota (cambio de regla del 30-nov)

Regla nueva: positivo = pagada con 7+ días de atraso **o** impaga al 2026-11-30 (corte + 29 días);
se excluyen los contratos en mora al corte (>= 1 cuota con vencimiento <= corte - 7 días sin completar, incluida
`Refinanciada`); métrica recall@20% sobre las 702 filas (351 contratos x 2 cuotas); GPS permitido hasta
el corte + 7 días (2026-11-08), pagos solo hasta 2026-11-01. El Entregable 1 no cambia (`predicciones_contrato.csv`,
idéntico byte a byte a `submission.csv`, datos <= 1-nov).

Backtest walk-forward con la misma definición relativa a cada corte (folds de prueba 2026-10-04, 2026-10-11, 2026-10-18):
cuotas con vencimiento en (corte, corte + 14], contratos en mora al corte excluidos, etiqueta observable con datos al 1-nov
y GPS con la semana extra espejada (corte .. corte + 7). IC95% por bootstrap de contratos (1000 muestras).

| Variante | Capturados / positivos | recall@top20% [IC95%] | Δ vs (a) [IC95%] | AUC |
|---|---|---|---|---|
| (a) score de contrato (E1) replicado a ambas cuotas | 206 / 288 | 0.715 [0.646, 0.794] | ref. | 0.857 |
| ref. cuota, pagos, logística | 208 / 288 | 0.722 [0.653, 0.793] | +0.007 [-0.027, +0.038] | 0.863 |
| ref. cuota, solo features de contrato | 207 / 288 | 0.719 [0.648, 0.791] | +0.003 [-0.023, +0.039] | 0.856 |
| (b) cuota, solo pagos | 211 / 288 | 0.733 [0.654, 0.800] | +0.017 [-0.012, +0.036] | 0.861 |
| (c) cuota, pagos + GPS hasta el corte | 214 / 288 | 0.743 [0.667, 0.802] | +0.028 [-0.019, +0.052] | 0.870 |
| (d) cuota, pagos + GPS + semana extra | 212 / 288 | 0.736 [0.667, 0.810] | +0.021 [-0.011, +0.053] | 0.882 |

Recall@20% por corte:

| Variante | 2026-10-04 | 2026-10-11 | 2026-10-18 |
|---|---:|---:|---:|
| (a) score de contrato (E1) replicado a ambas cuotas | 0.712 | 0.694 | 0.763 |
| (b) cuota, solo pagos | 0.729 | 0.703 | 0.797 |
| (c) cuota, pagos + GPS hasta el corte | 0.720 | 0.730 | 0.814 |
| (d) cuota, pagos + GPS + semana extra | 0.712 | 0.739 | 0.780 |

Base de cada fold:

| Corte | Cuotas observables | Positivas | Tasa base | Contratos en mora excluidos |
|---|---:|---:|---:|---:|
| 2026-09-20 | 834 | 125 | 15.0% | 80 |
| 2026-09-27 | 827 | 125 | 15.1% | 84 |
| 2026-10-04 | 778 | 118 | 15.2% | 109 |
| 2026-10-11 | 748 | 111 | 14.8% | 124 |
| 2026-10-18 | 612 | 59 | 9.6% | 133 |

**Cifras conservadoras y sesgo de observabilidad.** El corte 2026-10-18 está censurado a la derecha: de sus
247 segundas cuotas observables, 0 son positivas (solo se observan las que ya estaban pagas a tiempo; las abiertas no se
pueden etiquetar), mientras que la primera cuota sí es observable (59 positivas de 365).
Por eso el titular conservador usa solo los cortes 2026-10-04, 2026-10-11 (entrenados con cortes anteriores, sin ese sesgo):

| Variante | Capturados / positivos | recall@top20% | AUC |
|---|---|---|---|
| (a) score de contrato (E1) replicado a ambas cuotas | 161 / 229 | 0.703 | 0.848 |
| (b) cuota, solo pagos | 164 / 229 | 0.716 | 0.854 |
| (c) cuota, pagos + GPS hasta el corte | 166 / 229 | 0.725 | 0.861 |
| (d) cuota, pagos + GPS + semana extra | 166 / 229 | 0.725 | 0.872 |

**v011: intentos de mejorar el E2 (ninguno adoptado).** Se probaron features que sí difieren entre las dos cuotas, formulación en dos etapas,
entrenamiento orientado al top 20%, mezcla con el score del E1, GPS previo al vencimiento por cuota y desempate entre cuotas; regla de adopción fijada de antemano:
recall pooled +0.010 o más, sin empeorar los cortes conservadores ni el AUC.

| Experimento v011 | Capturados pooled (/288) | recall@20% pooled | Δ vs ref. [IC95%] | Capturados conservador | AUC pooled |
|---|---|---|---|---|---|
| v009 `e2_pay_gps_lgbm` (referencia) | 214 | 0.743 | ref. | 166 | 0.870 |
| X1 + features que difieren entre cuotas | 209 | 0.726 | -0.017 [-0.027, +0.013] | 161 | 0.867 |
| X1 igual, sin selección de features | 213 | 0.740 | -0.003 [-0.014, +0.022] | 165 | 0.875 |
| X1 dos etapas, P(1.ª) y P(2.ª) dado el estado de la 1.ª | 209 | 0.726 | -0.017 [-0.039, +0.014] | 162 | 0.864 |
| X2 LambdaRank por corte | 202 | 0.701 | -0.042 [-0.074, +0.012] | 158 | 0.850 |
| X2 positivos con peso 3 | 214 | 0.743 | +0.000 [-0.017, +0.023] | 166 | 0.873 |
| X3 promedio de rangos con el score E1 | 210 | 0.730 | -0.013 [-0.027, +0.019] | 162 | 0.864 |
| X4 + GPS previo al vencimiento por cuota | 212 | 0.736 | -0.007 [-0.024, +0.016] | 165 | 0.876 |
| X5 desempate: la cuota más cercana primero | 214 | 0.743 | +0.000 [-0.003, +0.004] | 166 | 0.870 |

Promedio de capturados pooled con tres conjuntos de semillas: referencia 213.0; la mejor variante (x1_i2_nosel) 213.3. Ninguna supera el ruido de semillas. El desempate no cambia nada: solo 2 filas empatan en el umbral de cada corte.

**v012: técnicas nuevas de Kaggle sobre el E2.** Riesgo discreto de tiempo al evento (filas persona-período), buckets ordinales y días esperados,
cadena de Markov de estados de atraso y mezclas por rangos. Ninguna variante cumple la regla (ganancia conservadora de +0.010 o más, recall pooled y AUC sin caer, en 2 de 3 conjuntos de semillas).

| Experimento v012 | Capturados conservador (/229) | recall@20% conservador | Δ cons. [IC95%] | Capturados pooled (/288) | AUC cons. | Semillas A / B / C (cons.) |
|---|---|---|---|---|---|---|
| v009 `e2_pay_gps_lgbm` (referencia) | 166 | 0.725 | ref. | 214 | 0.861 | 166.0 / 166.0 / 163.0 |
| S1 riesgo discreto por día (persona-período) | 167 | 0.729 | +0.004 [-0.037, +0.035] | 215 | 0.859 | 167.0 / 165.0 / 167.0 |
| S2 buckets ordinales (softmax, P(7+)) | 165 | 0.721 | -0.004 [-0.016, +0.033] | 213 | 0.861 | 165.0 / 166.5 / 163.0 |
| S2 días esperados (Tweedie) | 156 | 0.681 | -0.044 [-0.071, +0.019] | 202 | 0.852 | 156.0 / 155.0 / 157.0 |
| S2 razones de continuación | 163 | 0.712 | -0.013 [-0.035, +0.033] | 210 | 0.861 | 163.0 / 162.0 / 162.0 |
| S3 cadena de Markov sola | 136 | 0.595 | -0.130 [-0.187, -0.049] | 163 | 0.817 | 136.2 / 136.2 / 136.2 |
| S3 features de Markov en el LightGBM | 164 | 0.716 | -0.009 [-0.026, +0.025] | 213 | 0.861 | 164.0 / 165.0 / 164.0 |
| S4 promedio de rangos ref. + S1 | 165 | 0.721 | -0.004 [-0.024, +0.028] | 214 | 0.863 | 165.0 / 166.0 / 163.5 |
| S4 ref. + promedio de S1, S2, S3 | 162 | 0.707 | -0.017 [-0.034, +0.023] | 209 | 0.865 | 162.0 / 162.0 / 163.0 |
| S4 peso aprendido en validación interna | 166 | 0.725 | +0.000 [+0.000, +0.000] | 214 | 0.862 | 166.0 / 166.0 / 163.0 |

Mismas ideas sobre el E1 (solo reporte; el archivo del E1 no cambia): ninguna llega a +0.02 de recall conservador.

| Variante E1 (solo reporte) | Capturados conservador (/289) | recall@20% conservador | Δ [IC95%] | AUC cons. |
|---|---|---|---|---|
| E1 oficial `pay_lgbm` (referencia) | 172 | 0.595 | ref. | 0.880 |
| + features de Markov | 172 | 0.595 | +0.000 [-0.013, +0.010] | 0.881 |
| cadena de Markov sola | 123 | 0.426 | -0.170 [-0.230, -0.104] | 0.827 |
| riesgo discreto por cuota, agregado al contrato | 171 | 0.592 | -0.003 [-0.018, +0.015] | 0.880 |
| buckets ordinales por cuota, agregado | 169 | 0.585 | -0.010 [-0.023, +0.022] | 0.882 |
| promedio de rangos 75 ref. / 25 Markov | 173 | 0.599 | +0.003 [-0.012, +0.031] | 0.883 |

Pasos pareados (recall@20% pooled): (b) vs (a) +0.017 (IC95% [-0.012, +0.036], P(Δ>0) = 0.77); (c) vs (b) +0.010 (IC95% [-0.025, +0.036], P(Δ>0) = 0.60);
(d) vs (c) -0.007 (IC95% [-0.020, +0.031], P(Δ>0) = 0.59).

- **Modelo elegido para el Entregable 2**: `e2_pay_gps_lgbm`. best pooled recall@20% is e2_pay_gps_lgbm (0.743); within 1 pp: e2_pay_gps_lgbm, e2_pay_gps_x_lgbm; simplest among them: e2_pay_gps_lgbm.
- **¿La semana extra de GPS ayuda?** NO ayuda de forma distinguible del ruido. (d) vs (c): -0.007 (IC95% [-0.020, +0.031], P(Δ>0) = 0.59); el AUC
  cambia +0.013. Las cuatro variantes quedan dentro del ruido entre sí.
- **¿Ajustamos nuestra lógica?** Sí, en dos cosas y sin tocar el Entregable 1: (1) el E2 se entrena y se evalúa solo con
  contratos que no están en mora al corte (la población oficial) y con la etiqueta nueva (7+ días de atraso o impaga a corte + 29),
  a nivel cuota, con features de la cuota (posición en la ventana, días al vencimiento, adelantos, número de cuota); (2) probamos la
  semana extra de GPS como variante explícita y, como no mejora de forma distinguible, no la usamos en el modelo entregado.
- Limitación: las dos cuotas de un contrato reciben casi el mismo score (el 14% de los contratos
  tiene scores distintos); el valor del modelo por cuota viene de la población y la etiqueta, no de separar cuotas dentro del contrato.
  El historial corto (9 semanas) y los folds que comparten contratos limitan la precisión; ver los IC.
- Archivo final: `predicciones_cuota.csv` (702 filas, columnas de la plantilla, probabilidad en [0, 1]).
  La exclusión por mora reproduce exactamente los 351 contratos de la plantilla.

## Experimento v015: ¿un modelo optimizado para atrasos nuevos rinde mejor si la métrica cuenta solo atrasos nuevos?

Pregunta abierta a Millennium: el recall@20 % del E1 podría contar todos los contratos que pasan a 7+ días de atraso en las cuotas del 2 al 15 de noviembre
(incluidos los que ya estaban en mora al 1 de noviembre) o solo los atrasos nuevos. Experimento de backtest con tres evaluaciones (cortes conservadores 2026-10-04 y 2026-10-11, pooled):
**TODOS** (etiqueta actual), **NUEVOS_A** (positivo = atraso en la ventana y no en mora al corte; los contratos en mora siguen en la lista y cuentan como negativos) y
**NUEVOS_B** (los contratos en mora al corte salen de la lista y de la métrica). "En mora al corte" usa la definición oficial del E2 (al menos una cuota con vencimiento
a 7 o más días del corte sin completar, `Refinanciada` incluida). Solo agregados; el CSV oficial no cambia.

| Modelo (mismas features de pagos del E1) | TODOS (/289) | NUEVOS_A (/156) | NUEVOS_B (/156) |
|---|---|---|---|
| M0 modelo entregado | 172 (0.595) | 60 (0.385) | 99 (0.635) |
| M1a entrenado con etiqueta de atrasos nuevos (mora = negativo) | 114 (0.394) | 110 (0.705) | 99 (0.635) |
| M1b igual, sin las filas en mora | 172 (0.595) | 62 (0.397) | 99 (0.635) |
| M2 penalización estricta (mora siempre al final) | 110 (0.381) | 110 (0.705) | 99 (0.635) |
| M2 penalización de cobertura (aprendida en entrenamiento, pérdida en TODOS <= 2 pp) | 170 (0.588) | 83 (0.532) | 99 (0.635) |
| M3 mezcla de rangos M0 + M1 aprendida | 114 (0.394) | 110 (0.705) | 99 (0.635) |

Δ recall frente a M0 [IC95 % bootstrap pareado]: estricta TODOS -0.215 [-0.303, -0.133], NUEVOS_A +0.321 [+0.215, +0.436]; cobertura TODOS -0.007 [-0.044, +0.017],
NUEVOS_A +0.147 [+0.071, +0.213]. En NUEVOS_B ninguna variante supera a M0 (mismo orden entre contratos sin mora).
Tablas completas (precisión, AUC, tres cortes, tres conjuntos de semillas, frontera de penalización) y recomendación por respuesta de Millennium en `VERSIONS.md` (v015).
Archivos candidatos (no oficiales, no se versionan): `predicciones_contrato_v015_nuevos_estricto.csv` y `predicciones_contrato_v015_cobertura.csv`.
