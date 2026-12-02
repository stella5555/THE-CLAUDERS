# Preguntas del jurado: guía de preparación con evidencia

THE CLAUDERS · HACK[CIS] UNI 2026 · Track Fintech, reto "Del volante a la cuota" (Millennium) · Fecha: 2026-12-01 (hora de Lima)

Formato de la Gran Final (bases oficiales, hackcis.lat/bases, sección 03): pitch de **hasta 4 minutos** y **hasta 2 minutos** de preguntas. Pesos de la
final: impacto en el negocio 50 %, viabilidad técnica y prototipo 20 %, creatividad 20 %, agentes de IA 5 %, pitch 5 % (bases, sección 05).
Por eso la sección 1 (negocio) y la 11 (implementación) pesan más que el resto.

**Reglas de esta guía.** Cada respuesta tiene una cifra exacta y su fuente. Solo agregados: sin códigos de cliente ni de unidad, sin coordenadas, sin filas.
Si una cifra no está respaldada, la respuesta lo dice ("no lo medimos"). Nunca se presenta como medido un efecto que es supuesto.

Claves de fuentes (todas en `models/victor/` salvo indicación): **BIT** = `BITACORA.md`; **RES** = `RESULTS.md`; **VER** = `VERSIONS.md`; **README** = `README.md`;
**EVAL** = `eval/README.md` y `eval/config.py`; **RAÍZ** = `README.md` de la raíz del repo. Informes de investigación del equipo: **INF-MX** = "México lecciones para
Millennium", **INF-MIL** = "Millennium clientes y métricas", **INF-GLO** = "Comparables globales de Millennium". **Reto** = texto oficial del reto y `cambio_regla_2026-11-30`.
Versiones y PR (repo de equipo, privado): v001 #1 · v002 #2 · v005 #3 · v004 #4 · v003 #5 · v006 #6 y #7 · v007 #8 · v008 #9 · v009 #10 · v010 #12 · v011 #13 · v012 #14 · v013 esta guía y la página de impacto.

---

## Las 5 cifras que todos deben saber de memoria

1. **0.595 frente a 0.401.** Con el 20 % de contratos priorizado capturamos **172 de 289** atrasos de 7+ días; la regla de pagos captura **116 de 289**. Cifra conservadora: cortes del 4 y 11 de octubre. (RES, "Tabla del template"; BIT §4.2; v001)
2. **Día 4, no día 7; 54 %.** La probabilidad de que la cuota siguiente llegue a 7+ días pasa de **3.9 %** (a tiempo) a **7.3 %** (1-3 días), **29.1 %** (4-6 días) y **68.3 %** (7+). El **54 %** de los atrasos llega sin ninguna cuota abierta de 7+ días. (RES, "Hallazgo bonus"; BIT §4.6)
3. **Techo 0.68 y precisión 0.86.** Con ~29 % de contratos en atraso, el 20 % priorizado no puede capturar más de **~0.68** (200/289 = 0.692 en los cortes conservadores; 0.677 pooled). Dentro de ese 20 %, **172 de 200** alertas (**86 %**) fueron atrasos reales; si solo se cuentan atrasos nuevos, la precisión baja a **0.70** (RES, "solo atrasos nuevos"). (BIT §4.2, §4.5 y §4.8; VER v004)
4. **GPS: +0.000.** Agregar GPS al modelo de pagos cambia el recall@20 % en **+0.000** (IC95 % [−0.008, +0.012]). Solo GPS llega a **0.337** (azar: 0.200): hay información, pero no suma sobre los pagos. La caída de uso es simultánea, no anticipada. (RES, "Notas"; BIT §4.4)
5. **Cambio de regla: 351 exactos y 16 de 16.** La exclusión por mora reproduce **exactamente los 351** contratos de la plantilla (147 excluidos, 0 diferencias). En el Entregable 2 el modelo por cuota captura **166 de 229 = 0.725** frente a 0.703 del score de contrato replicado (5 capturas más: dentro del ruido, ver pregunta 6.2). El modelo supera a la regla de pagos en **16 de 16** escenarios de regla (Δ recall +0.097 a +0.270). (BIT §4.9 y §4.7; VER v009, v011, v003)

## Respuesta de cierre (30 segundos)

> "Cobranzas hoy llama cuando el cliente ya está tarde. Nosotros le decimos a quién llamar antes: con el 20 % de contratos capturamos 6 de cada 10 atrasos, frente a 4 de cada 10 de la regla de pagos, y 86 de cada 100 alertas fueron atrasos reales. La mora se vuelve pegajosa desde el día 4, así que la gestión empieza ahí, con revisión humana y sin sanciones automáticas. Fuimos honestos con los límites: el GPS no mejora la predicción, el techo de información es real, y el efecto de contactar lo mediría un piloto de 8 semanas, no lo asumimos."

Fuentes de cada frase: cifra 1 y 3 arriba; día 4 en cifra 2; "sin sanciones automáticas" en RAÍZ ("Datos confidenciales") y Reto ("Uso responsable"); piloto en README de la app y BIT §7.

---

## 1. Negocio e impacto (4 preguntas)

**1.1 ¿Por qué esto le importa a Millennium?**
- **Respuesta corta:** Millennium dijo en la presentación que hoy evalúa a los clientes cuando ya empiezan a caer en mora y quiere pasar de una acción reactiva a una preventiva. Nosotros anticipamos a quién gestionar antes del atraso.
- **Prueba:** Transcripción de la presentación de Millennium (01_transcripcion), [00:03:07]-[00:03:16] y [00:04:25]-[00:04:34]: "solemos evaluar a los clientes cuando empiezan a caer en mora", "acción preventiva en vez de una acción reactiva". Hallazgo propio: el 54 % de los atrasos no tenía una cuota abierta de 7+ días (RES; BIT §4.6; v001).
- **Si repreguntan:** el pago es semanal (transcripción [00:04:15]), por eso un atraso de 4 días ya es una señal fuerte: 29.1 % de probabilidad de llegar a 7+ en la cuota siguiente.

**1.2 ¿Cómo usaría esto una persona de cobranzas el lunes?**
- **Respuesta corta:** Abre una bandeja ordenada por riesgo; cada alerta trae tres motivos en lenguaje claro y una acción sugerida, y la persona decide. Con capacidad limitada, llama primero al top de la lista.
- **Prueba:** La app muestra 99 contratos en nivel alto, 147 medio y 246 bajo sobre 492 (RES, "Explicación para cobranzas"; `final_summary.json`: `n_alto` 99). Motivos desde SHAP traducido a familias (atraso vigente, historial de demora, empeoramiento reciente). Páginas 1, 2 y 6 de la app (README, "Demo app"; v001, v005 #3). Escalera día 1-3 mensaje automático, día 4 contacto humano, día 7+ reestructura: propuesta a validar (v005).
- **Si repreguntan:** la escalera y las plantillas son propuestas; el historial no registra contactos, así que no prueba que contactar reduzca la mora (BIT §7).

**1.3 ¿Cuál es el retorno (ROI) de esto?**
- **Respuesta corta:** Podemos cuantificar, con las tasas del backtest, cuántos atrasos más se alcanzan con la misma capacidad: 86 frente a 58 por cada 100 contactos en una cartera como la de los 498 contratos del reto (no es la cartera actual de Millennium). No podemos cuantificar soles, porque no conocemos el costo de un contacto ni el de un atraso, ni cuántos atrasos evita una llamada.
- **Prueba:** Página 10 de la app, "Impacto en cobranza" (v013): 20 % de 498 = 100 contactos; atrasos esperados 498 × 29 % (289/996 contrato-cortes) ≈ 144.5; modelo 0.595 → 86.0; regla 0.401 → 58.0; azar 28.9 (`impact.py`, `tests/test_victor_impact.py`). Los montos en soles solo aparecen con supuestos del usuario y con la fórmula visible. Brecha reconocida: la cartera, la mora actual por cohorte y la cobranza de Millennium no son públicas (INF-MIL, "Brechas de datos", puntos 1, 2 y 7).
- **Si repreguntan:** la calculadora da el punto de equilibrio sin suponer efecto: `% evitado mínimo = costo por contacto / (precisión × costo de un atraso)`. Ejemplo ilustrativo, no medido: S/ 5 por contacto y S/ 200 por atraso exigen evitar 2.9 % de los atrasos alcanzados con el modelo, frente a 4.3 % con la regla.

**1.4 ¿Cuánto cuesta un contacto frente a un atraso de 7+ días?**
- **Respuesta corta:** No lo sabemos y no lo inventamos: ningún comparable publica esos costos ni su efecto en mora. Dejamos ambos como supuestos editables y calculamos cuánto debería evitar un contacto para pagarse.
- **Prueba:** INF-MX §5 ("Qué NO decir"): "No afirmar que la flexibilidad o el contacto temprano reducen la mora"; "no hay mora ni recovery publicados por ningún comparable mexicano". INF-MIL, "Brechas", punto 7 (política de cobranza, canales y tasa de contacto sin datos públicos). Página 7 (simulador de cuota flexible, v005 #3) usa la misma lógica de punto de equilibrio, `δ* = S·d·w / L` (VER v005).
- **Si repreguntan:** ofrecemos medirlo: piloto aleatorizado de 8 semanas (pregunta 11.1).

## 2. Datos (4 preguntas)

**2.1 ¿Qué problemas de calidad encontraron en los datos y qué hicieron?**
- **Respuesta corta:** Cinco principales: la API termina el 31 de octubre y no el 1 de noviembre, hay reportes duplicados, `ignition` no es confiable, hay días sin señal que no son 0 km, y el atraso de una cuota completada después del corte no puede usarse. Cada uno tiene un tratamiento documentado y probado.
- **Prueba:** BIT §2.2 (tabla de hallazgos y tratamiento); RES, "Features" y "Modelo" (agregación diaria, `has_signal`, "en movimiento" = velocidad > 3 km/h); EVAL, "Reglas de etiquetado" (reglas 1 y 2: estado reconstruido al corte, censura a la derecha). Tests en `tests/test_victor_leakage.py` (por ejemplo `test_no_signal_days_are_not_zero_km`, `test_open_installment_is_open_even_if_paid_later`); v001 #1.

**2.2 ¿Por qué el GPS llega solo hasta el 31 de octubre si el corte es el 1 de noviembre?**
- **Respuesta corta:** La API de Millennium termina el 31 de octubre a las 23:59 (Lima) y no tiene datos del 1 de noviembre; el corte usa GPS hasta el día anterior, como exige el corte temporal.
- **Prueba:** BIT §2.1: "La ventana real descargada es 1-sep a 31-oct (61 días; ~237 M de puntos)"; el texto web del reto mencionaba "31 ago al 1 nov" y GPS "desde el 2 de marzo", pero lo disponible es 1-sep a 31-oct. EVAL, "Información permitida". RAÍZ, "Datos".
- **Si repreguntan:** con el cambio de regla se permite una semana extra de GPS (hasta el 2026-11-08, solo para las 351 unidades de la plantilla); la probamos y no ayuda de forma distinguible del ruido (pregunta 6.3).

**2.3 ¿Por qué solo 9 semanas de pagos y 61 días de GPS? ¿Por qué no usaron GPS desde marzo?**
- **Respuesta corta:** Porque eso es lo que entregaron los datos y la API; no pudimos pedir más historia. Es la principal limitación del análisis y lo decimos de frente.
- **Prueba:** BIT §2.1 ("Solo hay 9 semanas de pagos y 61 días de GPS: es la principal limitación de todo el análisis"); Reto: API con "Rango del 31 ago al 1 nov 2026". RES, "Notas": "pocos datos (9 semanas de pagos, 61 días de GPS)". Palanca pendiente: más semanas de historia (VER v004, "Interpretación").

**2.4 ¿Cómo manejan la anonimización y la confidencialidad?**
- **Respuesta corta:** Los datos están anonimizados por Millennium y los tratamos como confidenciales: dataset privado de Kaggle, nada de datos en el repositorio, y la demo usa clientes ficticios. Al cierre se eliminan todas las copias.
- **Prueba:** RAÍZ, "Datos confidenciales (Ley 29733)": el `.gitignore` bloquea parquet, Excel, CSV y tokens; notebooks sin outputs (`nbstripout`). BIT §3 (2026-11-29: dataset privado versión 2). README de la app: ~150 contratos ficticios (`DEMO0001`...), el modo real es solo local y desactiva el LLM. Consulta privada del equipo a Millennium (no está documentada en el repo): Kaggle permitido si es privado, sin publicar salidas, sin credenciales, y borrar al final. Pendiente documentado: quién borra y cuándo (BIT §7, "Borrar datos al cierre").

## 3. Modelo (4 preguntas)

**3.1 ¿Por qué LightGBM y por qué solo pagos para el Entregable 1?**
- **Respuesta corta:** LightGBM captura relaciones no lineales con pocas filas y permite explicar con SHAP. Pagos solos y pagos más GPS empatan; ante el empate elegimos el más simple.
- **Prueba:** RES, "Comparación de modelos" (pooled 3 cortes): pagos LightGBM 252/415 = 0.607 [0.547, 0.672]; pagos + GPS LightGBM 252/415 = 0.607; regresión logística de pagos 251/415 = 0.605. Regla de decisión: empate dentro de 1 pp, gana el más simple (RES, "Decisión del modelo"; BIT §3, 2026-11-29 22:05; v001). La regresión logística de pagos + GPS (257/415 = 0.619) es el mejor absoluto, dentro del ruido (Δ +0.012, IC95 % [−0.013, +0.025]).

**3.2 ¿Qué variables usa el modelo? ¿Cómo eligieron las 14?**
- **Respuesta corta:** Son 14 variables de historial de pagos: último atraso, demora al primer pago, historial de atrasos, tendencia reciente y cuotas abiertas. Se eligen por ganancia dentro del fold de entrenamiento, nunca con datos de prueba.
- **Prueba:** `final_summary.json` (aggregate): `features_kept` con 14 entradas, todas con prefijo `pay_` (las de mayor |SHAP|: `pay_settled_late_last` 0.394, `pay_d2fp_mean` 0.325). RES, "Modelo": LightGBM de 160 árboles, 4 hojas, profundidad 3, `min_child_samples` 40, λ L2 20, 5 semillas; "top 14 por ganancia en modelos de pagos". Variantes con 8, 10, 20 o todas las variables: 170-172/289 (VER v004, "Extra").

**3.3 ¿Por qué no deep learning?**
- **Respuesta corta:** Con ~500 contratos y ~2,400 filas de entrenamiento, una red no tiene información suficiente para ganar; y no podríamos explicar cada alerta a cobranzas. Además probamos técnicas más ricas y todas convergen al mismo techo.
- **Prueba:** `final_summary.json`: `n_train` 2,396. VER v012: de los notebooks públicos revisados, se descartó el transformer de AMEX (571 votos) porque "~500 contratos is too little for a network". Tres formulaciones (binaria, tiempo al evento, ordinal) dan 164-167/229 en el E2, y la cadena de Markov sola llega a 136/229 (0.595) pero no suma sobre el LightGBM (VER v012, "Interpretation" y tabla E2).

**3.4 ¿Las probabilidades están calibradas?**
- **Respuesta corta:** El ranking es lo fiable y está bien calibrado: ECE 0.013. Pero las probabilidades reflejan la tasa base de entrenamiento (28.9 % en el E1), que en noviembre puede diferir.
- **Prueba:** VER v004, "E6 Calibration": ECE 0.013 con 5 bins por cuantiles (de 0.07 predicho frente a 0.065 observado, a 0.84 frente a 0.86); Platt lo baja a 0.003 sin cambiar el ranking, dentro del ruido; isotónica empeora. BIT §7 ("las probabilidades están calibradas a la tasa base de entrenamiento (28.9 %), el ranking es lo fiable"). El E2 tiene tasa base distinta (14.2 % en el entrenamiento final, `e2_summary.json`).

## 4. Validación (5 preguntas)

**4.1 ¿Cómo validaron sin tener las etiquetas de noviembre?**
- **Respuesta corta:** Simulamos el reto dentro del historial: nos ponemos en un corte pasado, usamos solo lo que se sabía entonces y predecimos las dos semanas siguientes. Siempre hacia adelante en el tiempo, nunca con KFold aleatorio.
- **Prueba:** EVAL ("Por qué un backtest"): "No conocemos las etiquetas reales de las cuotas del 2 al 15 de noviembre". RES, "Validación": cortes de prueba 2026-10-04, 10-11 y 10-18; 09-20 y 09-27 solo entrenan; cada corte se entrena solo con cortes anteriores. BIT §3 (2026-11-29 22:04). Sensibilidad purgada (solo cortes con etiquetas ya conocidas): recall pooled 0.615 frente a 0.377 de la regla (RES, "Sensibilidad").
- **Si repreguntan:** los folds comparten contratos, así que el bootstrap de IC95 % remuestrea por contrato (1,000 remuestreos), no por fila (RES; `settings.py`).

**4.2 ¿Cómo saben que no hay fuga de información (leakage)?**
- **Respuesta corta:** Con reglas y con tests: los pagos se reconstruyen al corte (una cuota pagada después cuenta como abierta) y el GPS solo usa días anteriores. Hay tests que fallan si una variable cambia con hechos posteriores al corte.
- **Prueba:** RES, "Features": "Confirmación de corte temporal: sí". `tests/test_victor_leakage.py` (16 tests, entre ellos `test_payment_features_ignore_everything_after_as_of`, `test_gps_rows_on_or_after_as_of_are_ignored`, `test_final_cutoff_features_use_only_prior_gps`, `test_hazard_table_counts_only_outcomes_known_at_as_of`); `tests/test_victor_e2.py` (sin pagos posteriores al corte, sin GPS más allá del corte + 7). v001, v004, v009.
- **Límite honesto:** no hay una auditoría externa humana ni revisión formal de terceros. Lo que sí hubo: los tests, el paso "Review" del flujo del equipo en cada versión (tests en verde, chequeo de fuga y de secretos; README, "Flujo de versiones"), revisiones de código automatizadas con contexto limpio sobre cada PR (fuga y seguridad) y la reproducción byte a byte en Kaggle (pregunta 11.3). Esas revisiones automatizadas las hizo el equipo y no son un tercero.

**4.3 ¿Por qué la cifra titular es 0.595 y no 0.607? ¿El corte del 18 de octubre es optimista?**
- **Respuesta corta:** Sí, el corte del 18 de octubre tiene censura a la derecha y sale optimista, así que el titular usa solo los cortes del 4 y 11 de octubre (0.595); el promedio de 3 cortes (0.607) es línea secundaria.
- **Prueba:** BIT §3 (2026-11-30 06:32) y §4.2; RES, "Tabla del template": 10-04 → 83/142, 10-11 → 89/147, 10-18 → 80/126 (0.635, con 404 contratos etiquetados en vez de 498). Regla de pagos: 0.401 conservador, 0.390 pooled. La mejora conservadora es +0.194 (172 − 116 = 56 atrasos sobre 289); VER v004, tabla de resultados. v006 #6.

**4.4 ¿Qué tan seguros son esos números? ¿Hay ruido?**
- **Respuesta corta:** Hay ruido y lo medimos: con tres juegos de semillas disjuntos la referencia se mueve entre 171 y 172 de 289, y los intervalos de confianza están publicados. La diferencia frente a la regla (+0.217 pooled) excluye el 0.
- **Prueba:** RES, "Comparación de modelos": regla de pagos 0.390 [0.327, 0.448] frente a modelo 0.607 [0.547, 0.672]; Δ −0.217 [−0.286, −0.159]. VER v004, "Noise floor": referencia entre 171 y 172, variantes entre 170 y 173. VER v011/v012: en el E2 la referencia se mueve entre 163 y 166 según la semilla.
- **Si repreguntan:** en "solo atrasos nuevos" la ventaja es menor (+0.065 [+0.009, +0.113]) pero sigue excluyendo 0 (RES).

**4.5 ¿Por qué el recall@20 % no puede pasar de ~0.68?**
- **Respuesta corta:** Porque ~29-30 % de los contratos cae en atraso y solo se puede marcar el 20 %: aun perfecto, el modelo captura como máximo 200 de 289. Por eso reportamos también el AUC y la precisión.
- **Prueba:** RES, "Validación": techo por corte 0.704, 0.680 y 0.643; BIT §4.2: "Techo de recall@20 %: 200/289 = 0.692 (con el pooled de 3 cortes, 0.677; en la comunicación, '~0.68')". Escenarios top 25 % (0.723) y top 30 % (0.795): RES, "Robustez".

## 5. Hipótesis GPS (3 preguntas)

**5.1 ¿Por qué el GPS no lidera el modelo si el reto lo propone?**
- **Respuesta corta:** Lo probamos con datos y no mejora la predicción una vez conocido el historial de pagos: +0.000 de recall (IC95 % [−0.008, +0.012]) y +0.006 de AUC. Tampoco decimos que el GPS no sirva: con 61 días no se descarta un efecto menor.
- **Prueba:** RES, "Notas" y BIT §4.4. Solo GPS: recall 0.337 [0.296, 0.386], AUC 0.682 (azar 0.200) (RES, "Comparación de modelos"). v004 E5 (GPS robusto, interacciones, apilado): 171-172/289, dentro del ruido; v011 X4 (GPS previo al vencimiento): AUC +0.006 pero 212 capturas frente a 214.

**5.2 ¿Qué significa que la caída de uso sea "simultánea"?**
- **Respuesta corta:** En las cuotas que llegaron a 7+ días, el uso diario fue 11 pp menor en la semana previa al vencimiento (el intervalo incluye 0) y 16 pp menor en la semana del vencimiento. Es decir, cae junto con el atraso, no lo avisa con antelación.
- **Prueba:** RES, "Notas": IC95 % [−0.221, +0.022] y [−0.322, −0.018] sobre 1,961 cuotas (443 positivas); AUC univariado del cambio de km 0.474 [0.444, 0.497] (0.5 = sin efecto). BIT §4.4. Bandera "uso cayó 30 % o más": atraso 36.8 % frente a 27.9 % (riesgo relativo 1.32).

**5.3 Entonces, ¿para qué sirve el GPS? ¿Y qué dice la evidencia de México?**
- **Respuesta corta:** Como contexto para cobranzas, fuera del puntaje: caída fuerte de uso (3.9 % de contratos) o días sin señal (0.8 %), que se revisan antes de cobrar. En los comparables mexicanos el GPS se usa para robo y recuperación, no para anticipar mora.
- **Prueba:** RES, "Explicación para cobranzas" (banderas de contexto 3.9 % y 0.8 %). INF-MX, lección 5: Mi Nave usa geocercas y paro de motor (~1 robo por semana en 1,200 unidades, autoinformado de un proveedor, sin fecha); Expansión 14-may-2026: los jammers hacen que las flotillas ya no confíen solo en el GPS. Propuesta de dos alertas separadas, mora (pagos) y pérdida de unidad (GPS), en v005.
- **No decir:** el dato de Mi Nave es del proveedor de GPS y no es verificable (INF-MX §5).

## 6. Cambio de regla (4 preguntas)

**6.1 ¿Qué cambió y cuándo?**
- **Respuesta corta:** El 30 de noviembre Millennium anunció un Entregable 2: una probabilidad por cuota (702 filas, 351 contratos × 2 cuotas), con positivo = pagada con 7+ días de atraso o impaga al 30 de noviembre, y sin los contratos en mora al corte. El Entregable 1 no cambia.
- **Prueba:** Reto, `cambio_regla_2026-11-30.md`; BIT §1.6. También se permite la semana extra de GPS (hasta el 8 de noviembre); los pagos siguen solo hasta el 1 de noviembre. Implementado en v009 (#10; commit del 2026-11-30 21:37, Lima). Según una nota interna del equipo el anuncio fue el 30 de noviembre a las 20:32 (Lima); no hay captura oficial de esa hora.

**6.2 ¿Ajustaron su lógica por el cambio, y por qué?**
- **Respuesta corta:** Sí, en el Entregable 2 y no en el 1: cambiamos la población (solo contratos sin mora al corte), la etiqueta (7+ días o impaga a corte + 29) y la granularidad (cuota, no contrato). Después intentamos separar mejor las dos cuotas y no mejoró, así que mantuvimos el modelo más simple.
- **Prueba:** BIT §4.9 y RES, "Entregable 2". La exclusión por mora aplicada al 2026-11-01 reproduce **exactamente los 351 contratos** (147 excluidos, 0 diferencias; VER v009). Backtest conservador: modelo por cuota 166/229 = 0.725 frente a 161/229 = 0.703 del score de contrato replicado. v011 (20 variantes, ninguna adoptada) y v012 (técnicas de Kaggle, ninguna adoptada).
- **Límite honesto:** el 86 % de los contratos recibe casi el mismo score en sus dos cuotas (solo el 14.2 % tiene scores distintos; `e2_summary.json`, `share_contracts_with_distinct_installment_scores`). El valor viene de la población y la etiqueta, no de separar cuotas.
- **Si repreguntan (¿es significativa la mejora de 0.725 sobre 0.703?):** no. Son 5 capturas más sobre 229; en el agregado de 3 cortes la diferencia entre el modelo por cuota con GPS y el score de contrato replicado es +0.028 con IC95 % [−0.019, +0.052], que incluye 0 (RES, "Entregable 2"). Las variantes son equivalentes dentro del ruido; lo que cambia es que el modelo respeta la población y la etiqueta nuevas.
- **Si repreguntan (¿hay otro modelo por cuota con mejor cifra?):** hay una rama del equipo (Andrés, `models/andres/RESULTS.md`, PR #11 fusionado): regresión logística por cuota solo con pagos, 167/228 = 0.732 en los mismos cortes 10-04 y 10-11. No es comparable con nuestro 0.725: su regla de pagos es otra (151/228 = 0.662 frente a nuestro 161/229 = 0.703 del score replicado), reutiliza las variables de pagos de Victor, se eligió con los mismos cortes con que se reporta (cifra algo optimista, lo dice su propio RESULTS) y sus IC incluyen 0 frente a la regla (+0.055 [−0.005, +0.116]) y frente al enfoque por contrato (+0.023 [−0.009, +0.065]). No es el modelo entregado ni lo verificamos de forma independiente.

**6.3 ¿Probaron la semana extra de GPS? ¿Ayudó?**
- **Respuesta corta:** Sí, como variante explícita, y no ayuda de forma distinguible del ruido: −0.007 de recall (IC95 % [−0.020, +0.031]); el AUC sube +0.013 pero eso es mejor ranking global, no mejor top 20 %. No la usamos en el modelo entregado.
- **Prueba:** RES, "Entregable 2": (c) 214/288 = 0.743 frente a (d) 212/288 = 0.736; conservador 166/229 en ambos; `e2_summary.json` (`extra_week_helps: false`). v009 #10.

**6.4 ¿Cuánto tardan en adaptarse a otro cambio de regla?**
- **Respuesta corta:** Editar una línea de `eval/config.py` y reentrenar toma 16 a 30 segundos en el arnés de prueba, y menos de 80 segundos con el pipeline completo. Ya lo ejercitamos con 16 escenarios.
- **Prueba:** BIT §4.7; VER v003 (#5); `stress_summary.md` (columna de segundos por escenario: 16-30). README, "Plan de respuesta al cambio de regla" (5 pasos).
- **No decir:** eso mide el cómputo, no el tiempo humano de entender una regla nueva (por ejemplo, el E2 requirió código nuevo, `installment.py`).

## 7. Robustez (2 preguntas)

**7.1 ¿Qué pasa si Millennium cambia el umbral, el horizonte o la capacidad?**
- **Respuesta corta:** Probamos 16 escenarios sobre datos reales y el modelo supera a la regla de pagos en los 16, con Δ recall de +0.097 a +0.270 y el IC95 % pareado excluyendo 0 en todos.
- **Prueba:** RES, "Robustez ante cambios de regla" (umbral 5/7/10/14 días, horizonte 7/14/21, top 10/15/25/30 %, `Refinanciada` como impaga, pago parcial como atraso, mínimo de historial, cortes una semana antes). BIT §4.7; v003 #5. Ejemplos: umbral 10 días 0.665 frente a 0.484; top 30 % 0.795 frente a 0.634.

**7.2 ¿Dónde es más débil el resultado?**
- **Respuesta corta:** En la comparación más exigente, "solo atrasos nuevos" (sin los contratos que ya tenían 7+ días abiertos): la ventaja baja a +0.065, y con umbral de 14 días a +0.097 con un intervalo que casi toca 0.
- **Prueba:** RES, "Comparación de modelos (solo atrasos nuevos)": 0.677 (151/223) frente a 0.612 (136/223), Δ +0.065 [+0.009, +0.113]; "Robustez": `delay_14` Δ +0.097 [+0.003, +0.268] con solo 93 positivos y el corte 10-18 descartado.

## 8. Techo y experimentos fallidos (3 preguntas)

**8.1 ¿Cuántos experimentos probaron y qué encontraron?**
- **Respuesta corta:** Unas 70 variantes en tres rondas, con regla de adopción fijada antes de correr, y ninguna se adoptó: todas caen dentro del ruido de semillas. El modelo está en una meseta.
- **Prueba:** v004: 26 variantes en seis familias (mejor caso +1 captura, 173/289); v011: 20 variantes sobre el E2 (la mejor iguala a v009, 214/288); v012: 17 variantes E2 y 9 E1 con tres conjuntos de semillas (mejor E2 conservador 167/229 frente a 166, +1, no se repite en 2 de 3 semillas y con menor AUC). (VER v004, v011, v012; PR #4, #13, #14.)
- **Si repreguntan:** la regla evita elegir la mejor de muchas pruebas: por ejemplo, v004 exigía +0.010 de recall mínimo y que ningún corte perdiera capturas.

**8.2 ¿Por qué convergen todos a ~164-167 de 229? ¿Qué significa?**
- **Respuesta corta:** Tres formulaciones distintas de la misma etiqueta (binaria, tiempo al evento, ordinal) llegan al mismo resultado, y la cadena de Markov, usada como variables dentro del LightGBM, también (164/229): es un techo de información en ~1,500 filas de historial, no un problema del algoritmo. La cadena de Markov sola queda en 136/229.
- **Prueba:** VER v012, "Interpretation": 164-167 de 229 cuando están bien reguladas y 156-160 cuando persiguen severidad. VER v004: de los 117 positivos fuera del top 20 %, 106 tenían algún atraso visible y 11 historial limpio: pierden contra contratos más extremos, no son invisibles.

**8.3 ¿Qué mejoraría el modelo?**
- **Respuesta corta:** Más semanas de historia, datos de ingreso de plataforma y registro de contactos de cobranza. Son hipótesis: no las probamos porque no tenemos esos datos.
- **Prueba:** VER v004 ("A lever that might matter, untested here (hypothesis), is more history"); BIT §7 (efecto GPS no descartable con más datos; "sin ese registro no se puede medir impacto" en la tarjeta del piloto, `playbook.PILOT_CARD`); INF-MX, lección 6 (en RappiCard México, los datos transaccionales de la plataforma aportan solo 0.026 de AUC; es tarjeta, no leasing, solo dirección). INF-MIL sugiere que Lizzo Yango usa datos de actividad de Yango (inferencia; el acuerdo no es público).
- **No decir:** que los datos de ingreso mejorarían la predicción; no hay evidencia propia.

## 9. Agentes de IA (3 preguntas)

**9.1 ¿Qué hace el agente y qué no puede hacer?**
- **Respuesta corta:** Explica el riesgo de un contrato y redacta el WhatsApp o el guion de llamada. No cambia el puntaje ni el nivel, no propone sanciones, y toda salida termina con una nota de revisión humana.
- **Prueba:** `app/agent.py` (docstring y `SYSTEM_PROMPT`): "No cambias, recalculas ni cuestionas la probabilidad ni el nivel"; "No propones ni insinúas sanciones, bloqueos, embargos, reportes a centrales de riesgo, visitas intimidatorias ni amenazas"; no menciona ubicación ni coordenadas al cliente. Prueba de las plantillas: `FORBIDDEN_WORDS` en `app/playbook.py` y `tests/test_victor_playbook.py`. Modelo: `claude-sonnet-5-5` (README, "Demo app"). v001, v005.

**9.2 ¿Qué datos salen de la máquina? ¿Qué pasa en modo real?**
- **Respuesta corta:** En modo demo, con clave de API, el agente recibe solo las variables, motivos y acción de un contrato ficticio. Con datos reales el LLM está desactivado y se usa una plantilla local; sin clave o ante cualquier error también hay plantilla determinista.
- **Prueba:** `agent.build_context` ("The ONLY information sent to the LLM"); `agent.llm_available`: `(not real_mode) and bool(ANTHROPIC_API_KEY)`; README, "Demo app": "sends ONLY the selected fictitious contract's features, reasons and action"; modo real con banner rojo y LLM desactivado (`app.py`, `banner`).

**9.3 ¿Por qué la solución necesita un agente? ¿Con qué se construyó?**
- **Respuesta corta:** El modelo dice a quién y por qué; el agente convierte esos motivos en un mensaje o guion claro, con tono respetuoso y opciones, para quien no es analista. El puntaje y las decisiones siguen siendo del modelo y de la persona.
- **Prueba:** BIT §1.3 (alertas con motivo y acción: recomendado por el reto; "cada alerta debe entenderse sin ayuda"); `agent.py` (reglas de tono, tres salidas: pagar, pausar, hablar con un asesor, `playbook.render_template`). RAÍZ, "Prototipo interactivo": el flujo del equipo se apoya en pedirle a Claude el prototipo en Streamlit.
- **Si repreguntan:** el 5 % de la final y el 20 % de la revisión previa se evalúan por qué hace el agente, con qué herramientas y por qué la solución lo necesita (bases, sección 05). No medimos la calidad de los mensajes con clientes reales.

## 10. Ética y regulación (3 preguntas)

**10.1 ¿Cumplen la Ley 29733? ¿Hay decisiones automáticas?**
- **Respuesta corta:** Tratamos los datos como confidenciales y nada es automático: cada alerta es una recomendación sujeta a revisión humana, sin sanciones. Un score de crédito es un perfilado, así que exige transparencia: por eso cada alerta trae motivos.
- **Prueba:** RAÍZ y Reto, "Uso responsable de los datos": "ninguna sanción se aplica sin revisión de una persona". `explain.HUMAN_REVIEW` (nota en cada alerta y en el agente). INF-MIL, "Regulación": el nuevo Reglamento de la Ley 29733 (DS 016-2024-JUS) regula decisiones automatizadas y perfilado con obligación de transparencia [V]; "cualquier score de IA debe tener consentimiento explícito, explicación y revisión humana" [I, inferencia del equipo].
- **No decir:** que un abogado revisó el cumplimiento; no está documentado. La validación legal es un paso pendiente con el equipo legal de Millennium.

**10.2 ¿El modelo discrimina a los migrantes? ¿Hay sesgo por nacionalidad?**
- **Respuesta corta:** El modelo usa solo 14 variables de historial de pagos: ninguna es nacionalidad, edad, zona ni un proxy conocido. Pero todavía no medimos el desempeño por segmento: esa auditoría está planteada, no hecha.
- **Prueba:** `final_summary.json` (`features_kept`: 14 variables `pay_*`); `playbook.fairness_audit` revisa nombres de variables contra una lista de atributos protegidos y proxies (página 9, v005 #3). La tabla de desempeño por nacionalidad, zona y antigüedad está en "pendiente" (`playbook.SEGMENT_PLACEHOLDER`). Contexto: Millennium declara 82 % de clientes inmigrantes y 92 % sin historial crediticio en Lima Bikes, autoinformado y sin verificación independiente (INF-GLO, "Clientes inmigrantes"; INF-MX, aporte H).
- **Si repreguntan:** la ausencia de variables protegidas no garantiza ausencia de sesgo (por ejemplo, el historial de pagos puede reflejar choques de ingreso desiguales); por eso la propuesta de reportar recall y falsos positivos por segmento.

**10.3 ¿Qué pasa con el riesgo de retirar el vehículo (repossession)?**
- **Respuesta corta:** No lo recomendamos: las acciones propuestas son recordatorio, llamada, reprogramación o fraccionamiento, sin acciones coercitivas. En los comparables, la reestructura temprana se prefiere a recuperar el vehículo, que es costoso y legalmente incierto.
- **Prueba:** `explain.ACTIONS` y `findings.md`, sección 4 (acciones por familia de motivo; las de conducción dicen "sin acción coercitiva"); INF-MX, lección 9 y §5: "Ni la ley ni el costo de repossession en Perú fueron investigados"; INF-MIL, "Regulación": D. Leg. 1400, art. 49.4 fija una penalidad mínima de 2 veces el valor del bien si el acreedor toma posesión fuera de lo pactado [V]; protocolo de Santander Consumer con carta previa y vehículo detenido [V].
- **No decir:** el costo ni la tasa de éxito de una recuperación; no se investigaron.

## 11. Implementación (3 preguntas)

**11.1 ¿Cómo mediríamos si esto reduce la mora de verdad?**
- **Respuesta corta:** Con un piloto aleatorizado de 8 semanas: contactos que llegan al día 4 de atraso, mitad con contacto humano y oferta, mitad solo con el mensaje automático; nadie queda sin ayuda. La métrica es la proporción cuya cuota siguiente llega a 7+ días.
- **Prueba:** `playbook.PILOT_CARD` y página 9 (v005 #3). Tamaño de muestra, prueba de dos proporciones bilateral con α 5 % y potencia 80 % (`playbook.sample_size_two_proportions`): detectar una baja de 29 % a 19 % requiere **286 contratos por grupo (572 en total)**; de 29 % a 24 %, 1,222 por grupo. Hoy no hay contactos registrados: el piloto exige empezar a registrarlos (BIT §7).
- **Si repreguntan:** con 498 contratos, la duración y el tamaño dependen de cuántos contratos lleguen al día 4 por semana; eso no lo tenemos calculado.

**11.2 ¿Cómo se integra el re-puntaje semanal?**
- **Respuesta corta:** El pipeline vuelve a puntuar la cartera con los pagos de cada semana en cerca de un minuto con el GPS en caché, y la página 8 lista los contratos que suben de nivel frente a la semana anterior.
- **Prueba:** README ("`run_all` ... cerca de 1 minuto con el GPS en caché", plan de respuesta); `playbook.previous_week` y `watchlist_frame` (v005). Referencia de práctica: Kovi revalida el estatus del conductor cada mes (INF-MX, lección 7). Corrida completa en Kaggle: 22 minutos con tres cortes de prueba (BIT §6).
- **No decir:** costo de infraestructura ni de tiempo de personal; no lo estimamos.

**11.3 ¿Es reproducible? ¿Quién puede ejecutarlo?**
- **Respuesta corta:** Sí, byte a byte: el notebook de Kaggle ejecuta el repositorio fijado a un SHA exacto y produce los mismos dos CSV que la corrida local. El repositorio es privado, y las bases dicen que las soluciones quedan con licencia MIT para que el sponsor las evalúe y las pilotee.
- **Prueba:** `predicciones_contrato.csv` md5 `64ffbe4efa0043670307b6a700302412` y `predicciones_cuota.csv` md5 `b8cab98c4e59900f4f2e876c89a005df`, idénticos en la corrida local y en la corrida de Kaggle del runner victor-v009 (comparados el 2026-12-01). README ("Release to Kaggle", runner fijado a SHA; v002 #2, v009, v010 #12). Bases, sección 06: "Open source con licencia MIT". Kaggle permitido si es privado (consulta privada del equipo a Millennium, no documentada en el repo).
- **No decir:** que un tercero lo reprodujo; lo ejecutó el equipo.

## 12. Preguntas trampa (6 preguntas)

**12.1 "¿Su modelo solo copia el atraso actual?"**
- **Respuesta corta:** En parte, y lo medimos: si quitamos los contratos que ya tenían 7+ días abiertos, el modelo sigue ganando a la regla (0.677 frente a 0.612) pero la ventaja baja de +0.217 a +0.065. Además, el 54 % de los atrasos llega sin ninguna cuota abierta de 7+ días.
- **Prueba:** RES, "Comparación de modelos (solo atrasos nuevos)": 151/223 frente a 136/223, Δ +0.065 [+0.009, +0.113], AUC 0.862 frente a 0.846. BIT §4.5 y §4.6 (46 % ya tenía 7+ días abiertos, 45 % atrasos menores visibles, 8 % historial limpio).

**12.2 "¿Por qué no 90 % de recall?"**
- **Respuesta corta:** Es matemáticamente imposible con el 20 %: casi 3 de cada 10 contratos caen en atraso, así que el máximo es ~0.69. Con 30 % de capacidad llegamos a 0.795, pero la regla de negocio es 20 %.
- **Prueba:** BIT §4.2 (200/289 = 0.692); RES, "Robustez": top 25 % 0.723 (300/415), top 30 % 0.795 (330/415). Precisión 172/200 = 86 %.

**12.3 "¿Por qué creerles si ustedes mismos dicen que el GPS no sirve?"**
- **Respuesta corta:** Justamente por eso: probamos la hipótesis, publicamos el resultado nulo con su intervalo y no inflamos el modelo con una señal que no suma. Un equipo que reporta lo que no funcionó es más confiable cuando dice lo que sí funciona.
- **Prueba:** RES, "Notas" (hipótesis "parcialmente respaldada, sin valor predictivo incremental", IC publicados); v004 E5 (el único indicio, la caída de días trabajados, afecta a solo 23 contrato-cortes y el apilado con las tres banderas captura lo mismo: 172/289). Límite explícito: "con 61 días de GPS no se descarta un efecto menor" (BIT §4.4).

**12.4 "¿Qué pasa con los contratos nuevos sin historia?"**
- **Respuesta corta:** Son el punto más débil: sin cuotas vencidas no hay historial de pagos y el modelo, que usa solo pagos, tiene poca señal. No medimos su desempeño por separado.
- **Prueba:** EVAL, "Reglas de etiquetado", regla 5 (contratos sin cuotas en la ventana se excluyen del backtest); la familia de motivo "historial corto" propone un recordatorio y una llamada de bienvenida (`explain.ACTIONS`); el escenario `min_hist_4` (se excluyen contratos con menos de 4 cuotas) da 0.600 (249/415) frente a 0.390 (RES, "Robustez"): sin ellos el resultado casi no cambia, pero eso no mide cuán bien se puntúan.
- **No decir:** que el modelo funciona igual con contratos nuevos; no hay evidencia.

**12.5 "¿Overfitting con 500 contratos?"**
- **Respuesta corta:** Es el riesgo central y lo atacamos con un modelo pequeño (4 hojas, profundidad 3, regularización fuerte), validación hacia adelante y una cifra conservadora. Además, ningún ajuste fino ayudó: eso indica que no hay nada que sobreajustar.
- **Prueba:** RES, "Modelo" (hiperparámetros); 2,396 filas de entrenamiento (498 contratos × varios cortes) y 415 positivos de prueba (`final_summary.json`; RES). VER v004 E3: la búsqueda de hiperparámetros elige configuraciones distintas en cada partición interna (3 a 6 hojas, 100 a 260 árboles), "a sign that there is nothing stable to tune"; sensibilidad purgada: 0.615 pooled (RES). Folds que comparten contratos: bootstrap por contrato.
- **Si repreguntan:** el ranking con solo 8 variables da 170-172/289 (VER v004), así que el resultado no depende de afinar.

**12.6 "¿Cómo saben que contactar a esos clientes reduce la mora?"**
- **Respuesta corta:** No lo sabemos y no lo afirmamos: el historial no tiene contactos registrados. Lo que sí demostramos es a quién conviene llamar primero; el efecto de la llamada es la hipótesis del piloto.
- **Prueba:** BIT §7 ("Efectos de contacto y flexibilidad: no medidos"); INF-MX §5; `pages_v005.LIMITS`; página 10 (v013): el % de atrasos evitados no tiene valor por defecto.

---

## Afirmaciones que no podemos respaldar (no decirlas)

| Tema | Por qué |
|---|---|
| Efecto de contactar o de flexibilizar sobre la mora | No hay registro de contactos ni comparable que lo publique (INF-MX §5) |
| Costo de un contacto, costo de un atraso 7+, soles de ahorro | Millennium no publica esos datos (INF-MIL, "Brechas") |
| Revisión externa humana o auditoría formal del modelo | No existe; sí hubo tests, revisiones automatizadas con contexto limpio hechas por el equipo y reproducción en Kaggle |
| Desempeño por nacionalidad o segmento; cumplimiento legal validado | La auditoría por segmento está "pendiente"; no hubo revisión legal documentada |
| Desempeño en contratos nuevos sin historia | No se midió por separado |
| Mora, recovery o ROI de comparables mexicanos; costo y ley de repossession en Perú | No publicados / no investigados (INF-MX §5) |
| Tiempo humano de adaptación al cambio de regla | No documentado; solo la nota interna del anuncio (20:32 Lima) y el commit de v009 (2026-11-30 21:37 Lima) |
| Que el segundo modelo por cuota (rama Andrés, 0.732) sea mejor que el nuestro | Otra definición de regla de pagos, elegido con los mismos cortes, IC que incluyen 0 |
| Costo de infraestructura, del LLM o de personal para operar | No estimado |
| Que el GPS "no sirve" | Solo se afirma: sin valor incremental con 61 días de datos |
