# Bitácora del proyecto — THE CLAUDERS

Última actualización: 2026-12-01 (hora de Lima), v015: experimento de modelo E1 para atrasos nuevos solamente (candidatos por respuesta de Millennium; CSV oficial sin cambio)

Equipo THE CLAUDERS (Hilary Cruz, Víctor Ghiggo, Leonardo Gonzales) · HACK[CIS] UNI 2026 · Track Fintech, reto "Del volante a la cuota" de Millennium.

Documento maestro del proyecto: reúne reto, datos, decisiones, resultados, versiones, entregables y pendientes en un solo lugar.
Solo contiene cifras agregadas (sin códigos de cliente ni de unidad, sin coordenadas, sin datos fila a fila). El detalle numérico de
cada experimento vive en [`RESULTS.md`](RESULTS.md) y [`VERSIONS.md`](VERSIONS.md); aquí se resume y se fechan los hechos.
Todas las horas están en hora de Lima (UTC-5). Convención de lectura: "recall@20 %" = de los atrasos reales de 7+ días, qué fracción
queda dentro del 20 % de contratos con mayor score.

---

## 1. Reto y objetivos

_Revisado: 2026-11-30._

### 1.1 Fechas clave

| Fecha | Hecho | Fuente |
|---|---|---|
| 2026-11-27 (vie.) | Millennium presenta el reto "Del volante a la cuota" (Henry Saldaña, Millennium Mobility). Al terminar los tres pitches de sponsors (desde las 8:30 p. m.) se abre la elección de track | Presentación Millennium, texto oficial del reto |
| 2026-11-28 (sáb.) 00:00 | Empieza la fase de construcción | Texto oficial del reto |
| 2026-11-29 (dom.) 12:00 m. | Plazo para que cada equipo elija su track (el líder se une y arrastra al equipo) | Texto oficial del reto |
| 2026-12-02 (mié.) 4:00 p. m. | Cierre de entrega del proyecto (los commits posteriores no cuentan) | Texto oficial del reto; README raíz |
| 2026-12-05 (sáb.) | Gran Final en el Auditorio de la FIIS de la UNI: se anuncian los 5 equipos de Fintech que hacen pitch y el ganador del track | Texto oficial del reto |

Cupos: Fintech acepta hasta la mitad de los equipos habilitados, máximo 40 (los primeros en elegirlo); todos construyen. Equipos de 2 a 4 personas.
Premio del track: S/ 1 000 en efectivo y carta oferta para trabajar en Millennium (sujeta a entrevista previa).

### 1.2 Pregunta del reto

Anticipar, por contrato, qué contratos llegarán a 7 o más días de atraso en las dos semanas siguientes al corte, y proponer una acción de
cobranza por cada alerta. En el envío real: cuotas que vencen del 2 al 15 de noviembre de 2026, corte `2026-11-01`. La hipótesis a
comprobar o refutar es que la forma de usar el vehículo cambia antes de que se deje de pagar; el reto combina GPS con historial de pagos.

### 1.3 Entregables pedidos

| Entregable | Condición |
|---|---|
| Predicciones (CSV con la plantilla de Millennium: `codigo_cliente`, `fecha_corte`, `probabilidad`) | Obligatorio. 492 filas evaluables |
| Entregable 2 (anunciado el 2026-11-30): `predicciones_cuota.csv`, una probabilidad por cuota (702 filas: `codigo_cliente`, `n_cuota`, `fecha_esperada`, `probabilidad`). Entregable 1 pasa a llamarse `predicciones_contrato.csv` (mismo contenido) | Obligatorio (cambio de regla) |
| Motivo y acción de cobranza por contrato en alerta | Recomendado |
| Explicación en lenguaje de negocio de las señales | Recomendado |
| Hallazgo que cambiaría la operación del leasing | Bonus |
| Demo (agentes, repo), video de máximo 1 minuto y PDF de máximo 7 láminas | Según el README raíz del equipo |

Nota de nombres: el texto web del reto habla de `id_contrato`; la plantilla que se usa en el repo tiene `codigo_cliente`. Se sigue la plantilla.

### 1.4 Métrica oficial y pesos del jurado

- Métrica: del 20 % de contratos marcados como más riesgosos, cuántos atrasos reales (nuevos) se capturan (recall@top 20 %). Además: mejora frente a un
  modelo que solo usa el historial de pagos (Millennium también tiene su propio prototipo) y utilidad para cobranzas (motivo y acción comprensibles).
- Pesos de la Gran Final (confirmados en las bases oficiales, hackcis.lat/bases, rúbrica de evaluación): impacto en el negocio (reto del track) 50 %,
  viabilidad técnica y prototipo 20 %, creatividad de la solución 20 %, uso de agentes de IA 5 %, calidad del pitch final 5 %.
  La presentación de Millennium no mencionó ponderación; la fuente es la página de bases de la organización. (Corregido 2026-11-30, v008.)
- Revisión previa (100 pts, bases): problema y reto del track 20, prototipo funcionando 25, uso de agentes de IA 20, viabilidad técnica y de negocio 20,
  presentación de la entrega 15.

### 1.5 Reglas

| Regla | Qué significa |
|---|---|
| Corte temporal | Solo información anterior al corte. Incumplirlo anula la solución analítica |
| Sin señal no es inactividad | Un día sin puntos GPS no es 0 km; se modela la ausencia |
| El perfil es vehículo y contrato | No es la conducta personal del titular |
| `Refinanciada` no es impaga | Nunca es etiqueta positiva por sí sola |
| Diseña para el cambio | Durante el evento cambia una regla de negocio (ejemplos del equipo: los 7 días o el horizonte de 2 semanas) |
| Datos confidenciales (Ley 29733) | Solo para el reto; no al control de versiones; al cierre, eliminar todas las copias; ninguna sanción sin revisión humana |

### 1.6 Cambio de regla: estado

- 2026-11-27: Millennium anunció que cambiará una regla de la dinámica durante el evento, sin decir cuál ni cuándo.
- 2026-11-30: Millennium anunció el cambio (resumen oficial en `02_reto/cambio_regla_2026-11-30.md` del repo de entregables local).
  Entregable 1 sin cambios (datos hasta 2026-11-01). Entregable 2: probabilidad por cuota; positivo = pagada con 7+ días de atraso **o** impaga al
  2026-11-30; se excluyen los contratos en mora al corte (>= 1 cuota con vencimiento <= 2026-10-25 sin completar, incluida `Refinanciada`);
  recall@20 % sobre 702 filas (351 contratos x 2 cuotas); se permite la semana extra de GPS (hasta 2026-11-08); pagos solo hasta 2026-11-01.
  Estado: **implementado en v009** (sección 4.9). La presentación debe decir si ajustamos la lógica y por qué (respuesta en 4.9).
- Respuesta preparada: reglas parametrizadas en `eval/config.py` (`DELAY_DAYS = 7`, `HORIZON_DAYS = 14`, `TOP_FRAC = 0.2` y los interruptores
  `REFINANCED_AS_UNPAID`, `PARTIAL_AS_LATE`, `MIN_HISTORY_INSTALLMENTS`) y prueba de robustez con 16 escenarios (sección 4.7).

---

## 2. Datos

_Revisado: 2026-11-30._

### 2.1 Fuentes y ventanas reales (verificadas el 2026-11-30)

| Fuente | Contenido | Ventana / tamaño |
|---|---|---|
| Excel de cuotas y pagos de Millennium | Cuotas semanales por contrato, corte `2026-11-01` | 498 contratos; 492 filas en la plantilla de predicciones (los otros 6 no se evalúan) |
| GPS por vehículo (API de Millennium, copiado al dataset privado de Kaggle) | Puntos GPS agregados luego a una fila por unidad y día | 2026-09-01 a 2026-10-31 (61 días; ~237 M de puntos) |
| Dataset privado de Kaggle | Parquet + plantilla de predicciones | Versión 2 |

Diferencias frente al texto del reto, a tener presentes:
- El texto web habla de GPS "desde el 2 de marzo" y de la API "del 31 ago al 1 nov". La ventana real descargada es 1-sep a 31-oct: la API
  termina el 31 de octubre a las 23:59 (hora de Lima) y **no tiene datos del 1 de noviembre**. El corte `2026-11-01` usa GPS hasta el día anterior.
- Solo hay 9 semanas de pagos y 61 días de GPS: es la principal limitación de todo el análisis.

### 2.2 Hallazgos de calidad de datos (tratamiento adoptado)

| Hallazgo | Tratamiento |
|---|---|
| Un día sin reportes no es 0 km | Una fila por unidad y día con `has_signal`; promedios solo sobre días con señal; cobertura modelada (share sin señal, racha sin señal, días desde la última señal) |
| Poca ausencia de señal en la práctica | Bandera de "sin señal" en 0.8 % de los contratos del envío final (0.4 % de días sin señal en promedio en las pruebas de v004) |
| `ignition` poco confiable | No se usa; "en movimiento" = velocidad > 3 km/h |
| Odómetro con saltos y reinicios | Suma de deltas positivos descartando saltos imposibles (> 130 km/h + 3 km) y reinicios; si no hay odómetro o el día supera 1 000 km, se usan las distancias de los segmentos |
| Reportes duplicados en el tiempo y dos modelos de rastreador (advertidos por el reto) | Agregación diaria a una fila por unidad y día en DuckDB (con caché); el detalle está en `gps_daily.py` |
| `Refinanciada` | Etiqueta 0 por sí sola; como feature solo cuando la cuota siguiente ya tenía un pago al corte |
| Cuotas completadas después del corte | Cuentan como abiertas al corte (censura de pagos); `days_late` posterior no se usa |
| Censura a la derecha del corte 2026-10-18 | Contratos con etiqueta desconocida excluidos (404 contratos con etiqueta en ese corte, frente a 498 en los otros) |
| Tasa base alta | ~28-31 % de contratos con atraso por corte; el techo de recall@20 % queda en ~0.68 |

---

## 3. Cronología de decisiones

_Revisado: 2026-12-01._

| Fecha (Lima) | Decisión | Por qué |
|---|---|---|
| 2026-11-27 | Escuchar el reto de Millennium y elegir track tras los pitches | Elección abierta a partir de las 8:30 p. m., plazo hasta el 29 a las 12:00 m. |
| 2026-11-28 | El equipo ya figura dentro del track Fintech (23 de 25 equipos con 2 cupos libres; el 2026-11-29: 23 de 27) | Fintech reparte S/ 1 000 y carta oferta. El motivo interno de la elección no está documentado en las fuentes |
| 2026-11-29 | Dataset de Kaggle **privado** (versión 2) y notebook inicial para copiar y editar; nada de datos en el repo | Ley 29733: los datos describen personas reales; el `.gitignore` bloquea parquet, Excel, CSV, tokens y `.env`; notebooks sin outputs (`nbstripout`) |
| 2026-11-29 19:43 a 19:51 | Repo de equipo con una rama por integrante (`hilary`, `victor`, `leonardo`) y protocolo de validación común en `eval/` | Comparar modelos con el mismo backtest temporal; ramas separadas evitan pisarse |
| 2026-11-29 19:44 | Reglas de negocio (7 días, 14 días, 20 %) en un solo archivo, `eval/config.py` | Millennium anunció un cambio de regla durante el evento; recalcular rápido |
| 2026-11-29 22:04 | Backtest walk-forward (nunca KFold aleatorio) con cortes 2026-10-04, 10-11 y 10-18; septiembre solo para entrenar | Evitar fuga temporal; el corte real (2026-11-01) no tiene etiquetas conocidas |
| 2026-11-29 22:05 | **Modelo final solo pagos** (LightGBM, 14 variables elegidas dentro del fold, 5 semillas). La variante pagos + GPS se entrega como archivo alterno | Pagos + GPS empata (diferencia < 1 pp, unos 4 de 415 positivos); ante el empate se elige el más simple. LightGBM permite explicar con SHAP |
| 2026-11-29 22:05 | **GPS como contexto**, fuera del score: banderas de caída de uso (3.9 % de contratos) y de falta de señal (0.8 %) | La hipótesis del reto queda parcialmente respaldada pero sin valor predictivo incremental (sección 4.4) |
| 2026-11-29 22:28 | Flujo de versiones: cada cambio sale en una rama `victor-v00N` cortada de `victor`, PR a `victor`, merge commit, ramas conservadas | Trazabilidad: cada versión documenta qué cambió |
| 2026-11-29 22:32 a 22:47 | Notebook de Kaggle "runner" delgado, fijado a un SHA del repo (`scripts/kaggle_release.py`) y código enviado como dataset privado | Reproducibilidad; el repo es privado, así que Kaggle no puede clonarlo de forma anónima |
| 2026-11-30 01:02 | Interruptores de regla en `eval/config.py` y harness de estrés `stress_test.py` | Preparación ante el cambio de regla anunciado |
| 2026-11-30 | v004: 26 variantes probadas con regla de adopción fijada de antemano; **ninguna adoptada** | Ninguna llega a +0.010 de recall ni mejora ambos cortes; todo cae dentro del ruido de semillas |
| 2026-11-30 06:32 | **Cifras conservadoras** como titular: cortes 2026-10-04 y 10-11 (0.595 vs 0.401); el agregado de 3 cortes pasa a línea secundaria | El corte 10-18 tiene censura parcial y sale optimista |
| 2026-11-30 | Pitch y app incorporan lecciones de México (cobranza en la fuente, contacto por WhatsApp desde el día 1 de mora, GPS para robo y recuperación, no para mora): dos alertas separadas (mora con pagos; pérdida de unidad con GPS) | Informe de comparables; los efectos de contactar o flexibilizar sobre la mora no están medidos y se presentan como hipótesis de piloto |
| 2026-11-30 06:43 | PDF del pitch de 7 láminas | Límite del reto |
| 2026-11-30 | Video de 58.8 s en dos versiones (2D y 3D). Voz generada con Sol AI, voz "Ciro"; mascota propia **Tico**, un taxi con faros como ojos | Límite de 1 minuto; identidad visual propia del equipo |
| 2026-12-01 | v012: técnicas nuevas de Kaggle (supervivencia discreta, ordinal / días esperados, Markov, mezclas) con regla fijada de antemano; **ninguna adoptada**, E1 y E2 oficiales sin cambio | Mejor E2 conservador 167/229 frente a 166 de referencia (+1; la regla pide +3 y que se repita); E1 169 a 173/289 frente a 172; las cuatro formulaciones de la misma etiqueta convergen al mismo techo de información |

---

## 4. Resultados y cálculos

_Revisado: 2026-11-30._

Todos los números salen de `RESULTS.md` (generado por `uv run python -m models.victor.run_all`) y de `VERSIONS.md`. Verificados el 2026-11-30.

### 4.1 Backtest por corte y pooled (modelo final = pagos, LightGBM; baseline = regla de pagos del equipo)

| Corte | Variante | recall@20 % modelo | recall@20 % regla | Mejora | AUC modelo | AUC regla |
|---|---|---|---|---:|---:|---:|
| 2026-10-04 | todos | 0.585 (83/142) | 0.415 (59/142) | +0.169 | 0.878 | 0.816 |
| 2026-10-11 | todos | 0.605 (89/147) | 0.388 (57/147) | +0.218 | 0.886 | 0.799 |
| 2026-10-18 (censura parcial) | todos | 0.635 (80/126) | 0.365 (46/126) | +0.270 | 0.951 | 0.827 |
| pooled 3 cortes | todos | 0.607 (252/415) | 0.390 (162/415) | +0.217 | 0.904 | 0.814 |
| 2026-10-04 | solo atrasos nuevos | 0.659 (54/82) | 0.604 (50/82) | +0.055 | 0.849 | 0.842 |
| 2026-10-11 | solo atrasos nuevos | 0.628 (49/78) | 0.577 (45/78) | +0.051 | 0.831 | 0.821 |
| 2026-10-18 | solo atrasos nuevos | 0.762 (48/63) | 0.667 (42/63) | +0.095 | 0.919 | 0.880 |
| pooled 3 cortes | solo atrasos nuevos | 0.677 (151/223) | 0.612 (136/223) | +0.065 | 0.862 | 0.846 |

Positivos por corte de prueba: 142, 147 y 126 (tasas base 0.285, 0.295 y 0.312). Máximo posible de recall@20 %: 0.704, 0.680 y 0.643. Los cortes
2026-09-20 y 2026-09-27 solo entrenan (137 y 141 positivos sobre 498 contratos).

### 4.2 Cifras conservadoras (titular del proyecto)

Cortes 2026-10-04 y 2026-10-11, 289 positivos y 996 contratos-corte en total:

| Métrica | Modelo (pagos, LightGBM) | Regla de pagos |
|---|---|---|
| recall@20 % | **0.595 (172/289)** | **0.401 (116/289)** |
| AUC por corte | 0.878 y 0.886 | 0.816 y 0.799 |
| Precisión@20 % (100 contratos por corte) | 0.83 y 0.89 | n. d. en esta bitácora |
| Techo de recall@20 % | 200/289 = 0.692 (con el pooled de 3 cortes, 0.677; en la comunicación, "~0.68") | |

La precisión se calcula como capturados / 100 contratos priorizados: 83/100 en el corte 10-04 y 89/100 en el 10-11. El resumen de
`VERSIONS.md` cita el AUC conjunto de ambos cortes como 0.880.

### 4.3 Comparación de modelos (pooled 3 cortes, todos los atrasos)

| Modelo | recall@20 % | AUC |
|---|---:|---:|
| Regla de pagos | 0.390 (162/415) | 0.814 |
| Pagos, regresión logística | 0.605 (251/415) | 0.902 |
| **Pagos, LightGBM (entregado)** | **0.607 (252/415)** | **0.904** |
| Solo GPS, LightGBM | 0.337 (140/415) | 0.682 |
| Pagos + GPS, LightGBM | 0.607 (252/415) | 0.910 |
| Pagos + GPS, regresión logística (mejor absoluto, dentro del ruido) | 0.619 (257/415) | 0.906 |

El azar da 0.200. Intervalos de confianza al 95 % (bootstrap por contrato) en `RESULTS.md`.

### 4.4 Veredicto de la hipótesis GPS

**Parcialmente respaldada, sin valor predictivo incremental.**

- Uso diario en cuotas con 7+ días de atraso: 11 pp menor en la semana previa al vencimiento (IC95 % [-0.221, +0.022], incluye 0) y 16 pp menor
  en la semana del vencimiento (IC95 % [-0.322, -0.018]). La caída es más simultánea que anticipada (1 961 cuotas, 443 positivas).
- AUC univariado del cambio de km (7 días vs 3 semanas previas) = 0.474 [0.444, 0.497] (0.5 = sin efecto).
- Bandera "uso cayó 30 % o más": tasa de atraso 36.8 % (299 casos) frente a 27.9 % sin bandera (riesgo relativo 1.32).
- Agregar GPS al modelo de pagos cambia el recall@20 % pooled en +0.000 (IC95 % [-0.008, 0.012]) y el AUC en +0.006 (IC95 % [-0.002, 0.015]).
- Solo GPS: recall@20 % 0.337 y AUC 0.682; hay información, pero no suma una vez conocido el historial de pagos.
- Límite honesto: con 61 días de GPS no se descarta un efecto menor.

### 4.5 Variante "solo atrasos nuevos" (excluye contratos con una cuota abierta de 7+ días al corte)

Pooled: modelo 0.677 (151/223) frente a 0.612 (136/223) de la regla (+0.065, IC95 % [+0.009, +0.113]); AUC 0.862 frente a 0.846.
Precisión@20 % de esta variante: 0.70. Es la comparación más exigente: la ventaja del modelo se reduce de +0.217 a +0.065 porque la regla ya ve los
atrasos abiertos.

### 4.6 Hallazgo bonus: la mora se vuelve pegajosa desde el día 4

Probabilidad de que la cuota siguiente llegue a 7+ días de atraso, según el atraso de la anterior (3 481 cuotas):

| Atraso de la cuota anterior | Prob. de 7+ días en la siguiente | Cuotas |
|---|---:|---:|
| a tiempo o adelantada | 3.9 % | 1 588 |
| 1 a 3 días | 7.3 % | 758 |
| 4 a 6 días | 29.1 % | 423 |
| 7+ días | 68.3 % | 712 |

De los contratos que terminaron en atraso en los cortes de prueba, 46 % ya tenía una cuota abierta con 7+ días, 45 % venía con atrasos menores visibles
y 8 % tenía historial limpio (es decir, 54 % no tenía una cuota abierta de 7+ días). Recomendación: primera gestión preventiva el día 3 o 4 de atraso de
cualquier cuota, no el día 7.

### 4.7 Robustez ante cambios de regla (16 de 16)

`stress_test.py` reejecuta el backtest completo (etiquetas, features, folds, modelos) con la regla cambiada, sobre datos reales. Resultado: el modelo de
pagos supera a la regla de pagos en 16 de 16 escenarios (0 rotos), Δ recall de +0.097 a +0.270, con el IC95 % pareado excluyendo 0 en los 16. Adaptación:
16 a 30 s editando la configuración; menos de 80 s con el pipeline completo.

| Escenario | Modelo | Regla | Δ recall |
|---|---:|---:|---:|
| ref (7 días, 14 días, top 20 %) | 0.607 | 0.390 | +0.217 |
| umbral 5 días | 0.512 | 0.341 | +0.171 |
| umbral 10 días | 0.665 | 0.484 | +0.181 |
| umbral 14 días | 0.591 | 0.495 | +0.097 |
| horizonte 7 días | 0.674 | 0.404 | +0.270 |
| horizonte 21 días | 0.552 | 0.372 | +0.180 |
| gestionar top 10 % | 0.328 | 0.145 | +0.183 |
| gestionar top 15 % | 0.477 | 0.263 | +0.214 |
| gestionar top 25 % | 0.723 | 0.513 | +0.210 |
| gestionar top 30 % | 0.795 | 0.634 | +0.161 |
| umbral 5 días y horizonte 14 | 0.512 | 0.341 | +0.171 |
| umbral 7 días y horizonte 21 | 0.552 | 0.372 | +0.180 |
| `Refinanciada` como impaga | 0.603 | 0.376 | +0.227 |
| pago parcial como atraso | 0.600 | 0.389 | +0.211 |
| mínimo 4 cuotas de historial | 0.600 | 0.390 | +0.210 |
| cortes una semana antes | 0.586 | 0.419 | +0.167 |

Lectura: cifras pooled sobre los cortes observables de cada escenario; sirven solo para comparar escenarios entre sí. Con las reglas de umbral 14 y
horizonte 21 desaparecen cortes que dejan de ser observables (se descartan solos). En umbral 10 y 14 el modelo elegido automáticamente es pagos + GPS
(ganancia máxima +0.032 [-0.028, +0.093], dentro del ruido). El titular conservador del proyecto sigue siendo el de la sección 4.2.

### 4.8 v004: 26 experimentos sin mejora y la interpretación 106/117

Seis familias de experimentos (E1 variables del día 4, E2 hazard, E3 monotonía y ajuste de hiperparámetros, E4 ensamble, E5 GPS robusto y E6 calibración,
más el chequeo de número de variables), 26 variantes en total, medidas sobre los mismos cortes (2026-10-04 y 10-11) con bootstrap pareado contra el modelo
actual (172/289). Regla de adopción fijada antes de correr: +0.010 de recall como mínimo, IC no claramente negativo, AUC sin caer y ningún corte
perdiendo capturas. Resultado: **ninguna variante la cumple**; el mejor caso (E2) gana 1 captura (173/289) y pierde 0.0025 de AUC. Con tres juegos de
semillas disjuntos la referencia se mueve entre 171 y 172, y las variantes entre 170 y 173: todo es ruido. El modelo y el CSV oficial no cambian.

Interpretación: el modelo está en una meseta. El top 20 % ya tiene 86 % de precisión (172 de 200 lugares) y el espacio restante hasta el techo de
0.692 son 28 lugares. De los 117 positivos que quedan fuera del top 20 %, **106 tienen algún atraso visible** (83 llegaron a 4+ días) y solo 11 tienen historial limpio:
pierden la competencia por los 100 lugares de cada corte frente a contratos más extremos, no son invisibles. Mejores features del mismo historial, otros
modelos, ajuste y calibración no pueden crear información que no existe. Palanca pendiente (hipótesis, sin probar): más semanas de historia.

### 4.9 Cambio de regla del 30-nov: Entregable 2 (v009)

_Revisado: 2026-12-01._

- Semana extra de GPS: descargada solo para las 351 unidades de la plantilla (2026-11-01 a 2026-11-08, 351 unidades x 8 días, sin huecos de descarga;
  8 unidades-día sin señal, tratadas como "sin señal" y no como cero km).
- La exclusión por mora aplicada al 2026-11-01 reproduce exactamente los 351 contratos de la plantilla (147 excluidos, 0 diferencias).
- Backtest por cuota (3 cortes de prueba, 2 138 cuotas observables, 288 positivas, recall@20 % pooled): (a) score de contrato replicado 0.715;
  (b) modelo por cuota solo pagos 0.733; (c) + GPS hasta el corte 0.743; (d) + semana extra 0.736. Los pasos pareados tienen IC95 % que incluyen el 0
  ((b)-(a) +0.017, (c)-(b) +0.010, (d)-(c) -0.007): las cuatro variantes son equivalentes dentro del ruido. Detalle en `RESULTS.md`.
- Modelo entregado para el E2: (c) `e2_pay_gps_lgbm` (mejor recall; la regla de empate de 1 pp no aplica). La semana extra **no ayuda** de forma distinguible.
- **¿Ajustamos nuestra lógica? Sí, en el E2 y no en el E1.** Cambiamos la población (solo contratos sin mora al corte), la etiqueta (7+ días o impaga a corte + 29 días) y la
  granularidad (cuota, con posición en la ventana, días al vencimiento, adelantos y número de cuota). El E1 y su archivo no cambian. Probamos la semana extra de GPS como variante
  explícita y la descartamos porque no mejora el recall más allá del ruido. Límite honesto: el 86 % de los contratos recibe el mismo score en sus dos cuotas.

**v011 (2026-12-01): intentamos mejorar el E2 y no adoptamos nada.** Probamos 20 variantes en cinco familias (features que difieren entre cuotas y formulación en dos etapas,
entrenamiento orientado al top 20 %, mezcla con el score del E1, GPS previo al vencimiento por cuota y desempate entre cuotas), con la regla de adopción fijada antes de correr
(recall pooled +0.010 o más, sin empeorar los cortes conservadores ni el AUC) y tres conjuntos de semillas. La mejor variante captura lo mismo que v009 (214 de 288) o menos; con semillas distintas la
referencia se mueve entre 211 y 214. Causa de fondo: las dos cuotas de un contrato tienen la misma tasa base (13-17 %) y están muy ligadas (P(2.ª atrasada | 1.ª atrasada) = 0.53 a 0.72
contra 0.05 a 0.09), así que el score de contrato ya contiene lo que la posición podría aportar; y solo 2 filas empatan en el umbral del top 20 %, así que el desempate no mueve nada.
Hallazgo de observabilidad: en el corte 2026-10-18 las segundas cuotas solo se pueden etiquetar si ya estaban pagas (247 filas, 0 positivas), por eso el titular conservador del E2 usa los cortes 2026-10-04 y 10-11:
**166 de 229 = 0.725** (AUC 0.861) frente a 161 de 229 = 0.703 del score de contrato replicado. Detalle en `VERSIONS.md` (v011) y `RESULTS.md`.

**Respuesta actualizada a "¿ajustaron su lógica?" (v011).** Sí, y lo probamos con números: ajustamos población, etiqueta y granularidad (cuota, no contrato) en el E2 y dejamos el E1 intacto. Después intentamos
separar las dos cuotas de cada contrato con cinco familias de ideas; ninguna mejoró el recall por encima del ruido, así que mantenemos el modelo más simple. Reportamos además la cifra conservadora
(0.725 en los cortes sin censura) porque el último corte de prueba no es observable para la segunda cuota. Límite honesto: cerca del 86 % de los contratos recibe el mismo score en sus dos cuotas, y los datos
disponibles no permiten separarlas mejor.

---

---

## 5. Versiones

_Revisado: 2026-12-01._

Una rama por versión (`victor-v00N`, cortada de `victor`, PR a `victor`, merge commit). El detalle de cada una está en [`VERSIONS.md`](VERSIONS.md).
Las fechas de rama de `VERSIONS.md` y las de merge de esta tabla pueden diferir en un día porque los PR se mezclaron de noche, hora de Lima.

| Versión | Fecha de merge (Lima) | PR | Estado | Contenido |
|---|---|---|---|---|
| v001 | 2026-11-29 22:29 | #1 | Fusionada | Pipeline de morosidad (pagos + GPS), backtest, modelo final solo pagos, SHAP, demo Streamlit con clientes ficticios |
| v002 | 2026-11-29 22:47 | #2 | Fusionada | Runner de Kaggle fijado a SHA y `scripts/kaggle_release.py` |
| v005 | 2026-11-30 06:32 | #3 | Fusionada | Playbook día 1-7, simulador de cuota flexible, plantillas de WhatsApp, lista de riesgo creciente, página de piloto y equidad |
| v004 | 2026-11-30 06:40 | #4 | Fusionada | Experimentos E1-E6: sin cambio adoptado |
| v003 | 2026-11-30 06:38 | #5 | Fusionada | Robustez ante cambio de regla (estrés, 16 escenarios, interruptores de config) |
| v006 | 2026-11-30 06:46 | #6 y #7 (pin del runner, 07:10) | Fusionada | Pulido: titular conservador en Hallazgos, bloque de robustez, ajuste de la página 9 |
| v007 | 2026-11-30 | PR de esta bitácora | Fusionada | Esta bitácora maestra; solo documentación |
| v008 | 2026-11-30 | #9 | Fusionada | Corrección de pesos del jurado y rúbrica previa |
| v009 | 2026-11-30 | #10 | Integrado | Cambio de regla: Entregable 2 `predicciones_cuota.csv`, semana extra de GPS, `--deliverable` |
| v011 | 2026-12-01 | #13 | Integrado | Experimentos X1-X5 sobre el E2 (20 variantes), cifra conservadora y chequeo de observabilidad; sin cambio de modelo ni de CSV |
| v012 | 2026-12-01 | #14 | Integrado | Técnicas nuevas de Kaggle (riesgo discreto de tiempo al evento, buckets ordinales, cadena de Markov, mezclas) sobre E2 y E1; ninguna cumple la regla; sin cambio de modelo ni de CSV |
| v013 | 2026-12-01 | #15 | Integrado | Guía de preguntas del jurado y página "Impacto en cobranza" (tasas de captura reales; soles solo con supuestos); sin cambio de modelo ni de CSV |
| v015 | 2026-12-01 | PR a `victor` (sin fusionar) | En revisión | Experimento E1 "atrasos nuevos" (TODOS / NUEVOS_A / NUEVOS_B, M0-M4): dos candidatos fuera del repo según la respuesta de Millennium; CSV oficial sin cambio |

---

## 6. Entregables y estado (al 2026-11-30)

_Revisado: 2026-11-30._

| Entregable | Estado | Fecha | Notas |
|---|---|---|---|
| CSV de predicciones (492 filas más encabezado) | Generado | 2026-11-29 22:05 | **Ruta local confidencial, no va a GitHub.** Mismo contenido (hash idéntico) en la corrida local y en las corridas de Kaggle v002 y v006. Probabilidad media 0.323; niveles de alerta: 99 alto, 147 medio, 246 bajo. Modelo `pay_lgbm`; variante alterna pagos + GPS con correlación 0.996 y 98 % de coincidencia en el top 20 %. Falta la subida final a Millennium antes del 2026-12-02 4:00 p. m. |
| `predicciones_contrato.csv` (Entregable 1) | Generado | 2026-11-30 (v009) | Byte a byte idéntico a `submission.csv` (hash `5454309...`), regenerado con datos <= 2026-11-01 también desde un caché de GPS reconstruido. |
| `predicciones_cuota.csv` (Entregable 2) | Generado | 2026-11-30 (v009) | 702 filas con las columnas de la plantilla, probabilidad en [0, 1], sin NaN; modelo `e2_pay_gps_lgbm`; probabilidad media 0.163. Falta la subida final a Millennium antes del 2026-12-02 4:00 p. m. |
| Alertas con motivo y acción | Generadas | 2026-11-29 (corrida local) | Tres motivos por contrato (SHAP traducido); archivos locales confidenciales |
| PDF del pitch (7 láminas, 960 x 540) | Listo | 2026-11-30 06:43 | Hay una versión anterior (v1, 06:41). Fuente HTML en el repo de entregables local |
| Video 2D (58.8 s) | Listo | 2026-11-30 07:33 | Voz Sol AI "Ciro", mascota Tico; hay versión anterior (v1, 07:17) |
| Video 3D (58.8 s) | Listo | 2026-11-30 06:32 | Misma narración; hay versión anterior (v1, 07:17) y una previa |
| App Streamlit (clientes ficticios) | Operativa | 2026-11-30 (v006) | Páginas 1-9; los datos reales no se muestran por defecto; túnel con `cloudflared` solo con datos ficticios |
| Runner en Kaggle | `victor-v006` fijado a `00a723f` | 2026-11-30 (pin 07:10) | Corrida de 22 min con tres cortes de prueba y sin cortes descartados; el dataset de código se versiona por release |
| Repo | Privado, con ramas y PR | 2026-11-30 | El README raíz todavía dice "público": ver pendientes |

Afirmaciones finales del pitch (verificadas contra esta bitácora): 54 % de los atrasos llega sin cuota abierta de 7+ días; ~60 % de los atrasos dentro del 20 % priorizado frente
a ~40 % de la regla; mora pegajosa desde el día 3-4; 16 de 16 escenarios; "8 de 10 alertas fueron atrasos reales" (precisión de 0.83 a 0.89 en los cortes sin sesgo);
GPS como contexto, no como predictor. Contexto de mercado (informes de investigación): en los comparables globales falla la cuota fija frente a un ingreso variable
y la cobranza dura, no el pago semanal; en México los operadores cobran en la fuente y usan el GPS para robo y recuperación; ningún comparable publica su efecto en la mora.

---

## 7. Pendientes y riesgos

_Revisado: 2026-11-30._

| Tema | Estado y acción |
|---|---|
| Cambio de regla de Millennium | Pendiente de anuncio. Plan: editar la línea de `eval/config.py`, ejecutar `uv run python -m models.victor.run_all`, validar que el CSV tenga 492 filas, publicar una versión `victor-v00N` y volver a liberar en Kaggle |
| Respuesta de Millennium sobre atrasos nuevos | Pendiente. Si el recall del E1 cuenta solo atrasos nuevos con los contratos en mora dentro de la lista (NUEVOS_A), el archivo oficial rinde 0.385 (60/156) en el backtest conservador frente a 0.705 (110/156) del candidato estricto, que a su vez cae a 0.381 (110/289) si la métrica cuenta todos los atrasos. Candidatos y regla de decisión en `VERSIONS.md` (v015). Decidir antes del 2026-12-02 4:00 p. m. |
| Métrica del prototipo de Millennium | No se conoce su valor ni su definición exacta; solo se sabe que compara contra un modelo de historial de pagos. La referencia local es la regla de pagos del equipo (0.390 pooled, 0.401 conservador) |
| Subida del CSV | Confirmar formato (`codigo_cliente`, `fecha_corte`, `probabilidad`) y canal de entrega antes del 2026-12-02 4:00 p. m. |
| Techo de datos | Solo 9 semanas de pagos y 61 días de GPS; el corte 2026-10-18 tiene censura parcial; las probabilidades están calibradas a la tasa base de entrenamiento (28.9 %), el ranking es lo fiable |
| Efecto GPS | No descartable con más datos; no se afirma que el GPS no sirva, solo que hoy no mejora la decisión |
| Efectos de contacto y flexibilidad | No medidos; se plantean como piloto aleatorizado de 8 semanas (día 4, contacto humano vs mensaje automático) |
| Borrar datos al cierre | Obligatorio (Ley 29733): eliminar copias locales, datos y outputs de Kaggle, caché de GPS y archivos del CSV. Ver quién ejecuta y cuándo |
| Repo | Es privado, pero el README raíz dice "público"; corregir el texto o confirmar la visibilidad antes de la final |
| Pesos del jurado | Resuelto 2026-11-30: confirmados en las bases oficiales (sección 1.4) |
| Entregables en revisión | Los videos y el PDF tienen versiones previas; confirmar cuál es la definitiva antes de la entrega |
| Final | 2026-12-05: pitch en la FIIS si el equipo queda entre los 5 de Fintech |

---

## 8. Cómo actualizar esta bitácora

_Revisado: 2026-11-30._

1. Con cada versión nueva (`victor-v00N`), agrega **una entrada fechada** (formato `YYYY-MM-DD`, hora de Lima) al final de la sección 9 y actualiza la línea "Última actualización".
2. La entrada dice qué cambió, por qué, qué cifras cambiaron (solo agregados) y el PR. Si hay números nuevos, cópialos de `RESULTS.md` o `VERSIONS.md`; no los escribas de memoria.
3. Actualiza las tablas vivas: versiones (sección 5), entregables (sección 6) y pendientes (sección 7). Cada fila nueva lleva fecha.
4. Si se anuncia el cambio de regla, regístralo en la sección 1.6 con la fecha y la hora.
5. Antes del commit: sin códigos de cliente ni de unidad, sin coordenadas, sin tokens, sin rutas absolutas, sin datos. Tests con `uv run pytest -q`.
6. Flujo: rama `victor-v00N` desde `victor`, commit convencional, PR a `victor`, merge con merge commit. Copia la versión final al repo de entregables local si el equipo la necesita.

---

## 9. Registro por versión (anexos fechados)

_Revisado: 2026-12-01._

| Fecha | Versión | Entrada |
|---|---|---|
| 2026-11-29 | v001 | Primer pipeline de extremo a extremo y modelo oficial solo pagos: 0.595 (172/289) frente a 0.401 (116/289) en los cortes conservadores |
| 2026-11-29 | v002 | Ejecución reproducible en Kaggle (runner fijado a SHA); sin cambio de modelo |
| 2026-11-30 | v003 | Robustez ante cambio de regla: 16 de 16 escenarios, Δ recall +0.097 a +0.270; el CSV por defecto es idéntico al oficial |
| 2026-11-30 | v004 | 26 variantes sin mejora; interpretación 106/117; sin nuevo CSV |
| 2026-11-30 | v005 | "Aportes extra" de los comparables mexicanos en la app; todo es propuesta a validar en piloto |
| 2026-11-30 | v006 | Pulido: titular conservador, bloque de robustez, runner fijado a `00a723f` |
| 2026-11-30 | v007 | Bitácora maestra (`models/victor/BITACORA.md`); solo documentación; sin cambios en pipeline, configuración ni CSV oficial |
| 2026-11-30 | v008 | Corrección de pesos del jurado y rúbrica previa; solo documentación |
| 2026-11-30 | v009 | Cambio de regla: Entregable 2 `predicciones_cuota.csv` (702 filas, recall@20 % 0.743 en backtest por cuota), semana extra de GPS sin mejora distinguible, E1 idéntico byte a byte |
| 2026-12-01 | v011 | Experimentos X1-X5 sobre el E2: ninguna variante supera el ruido (mejor 214/288 = v009); cifra conservadora 166/229 = 0.725 (cortes 10-04 y 10-11); la segunda cuota del corte 10-18 está censurada (247 filas, 0 positivas); modelo y CSV oficiales sin cambio |
| 2026-12-01 | v012 | Técnicas nuevas de Kaggle (30 búsquedas, 9 notebooks leídos) probadas con la regla de adopción fijada antes de correr: E2 conservador 166/229 (referencia) frente a 167 como mejor variante (riesgo discreto, +1, sin repetirse en 2 de 3 semillas y con AUC menor); E1 169 a 173 de 289 frente a 172; la cadena de Markov sola llega a 136/229 en E2 pero no suma sobre el LightGBM; modelo y CSV oficiales sin cambio |
| 2026-12-01 | v013 | Guía de preguntas del jurado (`PREGUNTAS_JURADO.md`: 44 preguntas en 12 grupos, cada una con respuesta corta y prueba con fuente) y página 10 de la app, "Impacto en cobranza": con 498 contratos y 20 % de capacidad, 100 contactos alcanzan 86.0 atrasos con el modelo frente a 58.0 con la regla y 28.9 al azar (tasas de captura reales 0.595 / 0.401 / 0.200); los montos en soles solo aparecen con supuestos del usuario (efecto de contactar no medido, 0 por defecto); modelo y CSV oficiales sin cambio |
| 2026-12-01 | v015 | Experimento sobre qué cuenta la métrica del E1: en el backtest conservador los contratos en mora al corte ocupan 59 y 66 de los 100 cupos del 20 % superior y valen 0 bajo "solo atrasos nuevos" (NUEVOS_A). Penalizarlos al final da recall 0.705 (110/156) frente a 0.385 (60/156) bajo NUEVOS_A pero 0.381 frente a 0.595 (110 frente a 172 de 289) bajo TODOS; la penalización de cobertura (0.15) mantiene TODOS dentro del ruido (170/289) y sube NUEVOS_A a 0.532 (83/156); bajo NUEVOS_B nada cambia. Entrenar con la etiqueta nueva no aporta ranking distinto al de la penalización. Dos candidatos de 492 filas validados; CSV oficial sin cambio (md5 `64ffbe4efa0043670307b6a700302412`) |

## Revisiones independientes por versión (registro, 2026-12-01)

Antes de integrar cada versión a `victor`, una revisión automatizada con contexto limpio (un agente distinto del que escribió el código, sin su historial) verificó el PR. Hallazgos y correcciones relevantes:

| Versión | Qué se revisó | Resultado |
|---|---|---|
| v001 | Fuga temporal (features, etiquetas, walk-forward); recálculo manual de 11 features en 12 pares contrato-fecha; reproducción del CSV | Sin fuga. CSV reproducible (mismo md5). Se detectó que el corte del 18 oct es optimista: se adoptaron cifras conservadoras |
| v001 | Seguridad antes del primer push (tokens, códigos reales, coordenadas) | Se retiró del historial un archivo con agregados confidenciales antes de publicar |
| v003 | Comportamiento por defecto y fuga en los interruptores de regla | CSV idéntico byte a byte; sin fuga |
| v004 | Refactor de censura de pagos | Salidas idénticas byte a byte |
| v005 | App (9 páginas abiertas en navegador), cifras, seguridad | Se corrigió el titular a la cifra conservadora |
| v009 | Cambio de regla: E1 sin leer GPS de noviembre; exclusión y etiquetas de E2 recalculadas con código propio | Sin fuga; exclusión = 351 contratos de la plantilla; ambos CSV reproducibles |
| v013 | Verificación de las 44 respuestas de la guía del jurado | 7 correcciones (p. ej., E2 0,725 vs 0,703 dentro del ruido; modelo de Andrés es comparación, no verificación) |

Además, cada PR pasó `uv run pytest -q` y un escaneo de tokens, códigos reales y rutas absolutas. No hubo auditoría humana externa.
