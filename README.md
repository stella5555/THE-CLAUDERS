# The clauders · Del volante a la cuota

**HACK[CIS] UNI 2026 · Track IA & Fintech (Millennium)**

Anticipamos qué contratos de leasing vehicular llegarán a **7 o más días de atraso en las próximas 2 semanas**
y le damos a cobranzas, por cada alerta, un **motivo en lenguaje de negocio y una acción concreta**. Un agente de IA
redacta la gestión, pero **ninguna acción sale sin aprobación humana**.

![Licencia MIT](https://img.shields.io/badge/licencia-MIT-F2B705) ![Python 3.12](https://img.shields.io/badge/python-3.12-16263D) ![Recall top 20%](https://img.shields.io/badge/recall%40top20%25-0.61%20vs%200.39-3DBE7A) ![Revisión humana](https://img.shields.io/badge/IA-con%20aprobaci%C3%B3n%20humana-4C8DF6)

**🌐 Página del proyecto:** https://stella5555.github.io/THE-CLAUDERS/ · **🧭 Demo en vivo (clientes ficticios):** https://the-clauders-l8wzsku7rjlzktmfohbkha.streamlit.app

```mermaid
flowchart LR
    A[Historial de pagos] --> C[Modelo LightGBM<br/>sin fuga temporal]
    B[GPS del vehículo<br/>como contexto] --> C
    C --> D[Riesgo por contrato<br/>y por cuota]
    D --> E[Motivo en español<br/>SHAP]
    E --> F[Agente redacta<br/>WhatsApp o llamada]
    F --> G{Gestor aprueba}
    G -->|sí| H[Gestión preventiva]
    G -->|no| I[Se descarta]
```

## Resultados en 30 segundos

| | Nuestro modelo | Regla de solo pagos | Techo posible |
|---|---:|---:|---:|
| **Entregable 1** (por contrato): recall@top 20 % | **0.61** (252/415) | 0.39 (162/415) | 0.68 |
| **Entregable 2** (por cuota, regla del 30-nov): recall@top 20 % | **0.72** | — | — |
| Robustez ante cambios de regla | Gana en **16 de 16** escenarios | | |

- Las cifras salen de un **backtest walk-forward**: cada corte se predice entrenando solo con cortes anteriores, nunca
  con una división aleatoria. Los intervalos de confianza se calcularon por bootstrap de contratos.
- El techo es 0.68 porque cerca del 30 % de los contratos se atrasa y el top 20 % no alcanza a cubrirlos a todos.
- **Hipótesis de Millennium (el GPS cambia antes del atraso): se respalda en parte.** El uso del vehículo sí cae, pero
  casi al mismo tiempo que el atraso y no antes. Un modelo con solo GPS supera al azar (0.34 frente a 0.20), pero una vez
  conocido el historial de pagos **el GPS no suma**. Por eso lo usamos como **contexto** para el gestor y no como predictor.

## Hallazgo bonus: la mora se vuelve "pegajosa" desde el día 4

| Atraso de la cuota anterior | Probabilidad de que la siguiente llegue a 7+ días |
|---|---:|
| A tiempo | 3.9 % |
| 1 a 3 días | 7.3 % |
| **4 a 6 días** | **29.1 %** |
| 7 o más días | 68.3 % |

Solo el 46 % de los nuevos atrasos ya tenía una cuota con 7+ días abierta; el resto venía con atrasos menores o con
historial limpio. **Propuesta: adelantar la gestión preventiva al día 3 o 4 de atraso**, antes de que la mora se
vuelva difícil de revertir.

## Qué hay en el repositorio

| Ruta | Qué es | Autor |
|---|---|---|
| [`models/victor/`](models/victor/) | **Pipeline oficial**: variables de pagos y GPS sin fuga temporal, LightGBM, backtest walk-forward, explicaciones SHAP, motivos y acciones, prueba de estrés de reglas | Víctor |
| [`models/victor/app/`](models/victor/app/) | **App Streamlit** para cobranzas: bandeja de alertas, ficha del contrato, agente redactor, simulador de cambio de regla e impacto | Víctor |
| [`models/andres/`](models/andres/) | Modelo por cuota (Entregable 2) y **agente de cobranza con aprobación humana** (propone, una persona aprueba o rechaza, no envía mensajes) | Andrés |
| [`models/leonardo/`](models/leonardo/) | **Verificación independiente** del modelo oficial con otro enfoque (Random Forest + regresión logística): coincide en el 92 % (Entregable 1) y el 89 % (Entregable 2) de los contratos y cuotas de prioridad alta. Incluye una app simple para cobranzas, la alerta "Conductor en apuros" y un asistente de IA que corre en local, sin enviar datos a terceros | Leonardo |
| [`eval/`](eval/) | Protocolo de validación, métricas y **reglas de negocio parametrizadas** (`config.py`) | Equipo |
| [`tests/`](tests/) | Tests, incluidos los guardas contra fuga temporal (`test_victor_leakage.py`) | Equipo |
| [`ingest/`](ingest/) | Descarga del GPS desde la API y conversión a parquet | Equipo |

Documentación de detalle:
- Resultados completos: [`models/victor/RESULTS.md`](models/victor/RESULTS.md) y [`models/andres/RESULTS.md`](models/andres/RESULTS.md).
- Bitácora y decisiones: [`models/victor/BITACORA.md`](models/victor/BITACORA.md).
- Experimentos descartados: [`models/victor/VERSIONS.md`](models/victor/VERSIONS.md).
- Preguntas frecuentes del jurado: [`models/victor/PREGUNTAS_JURADO.md`](models/victor/PREGUNTAS_JURADO.md).

## Cómo funciona

1. **Variables sin fuga temporal.** Para cada fecha de corte solo usamos pagos y GPS anteriores a ella. Una cuota
   pagada después del corte se trata como abierta. Hay tests que lo verifican.
2. **Historial de pagos:** atraso vigente, atrasos recientes, tendencia, pagos parciales y días hasta el primer pago.
3. **GPS como contexto:** km, horas en movimiento, días trabajados y cambio de uso en ventanas de 7, 14 y 28 días.
   "Sin señal" **no** se trata como 0 km: la cobertura se modela aparte. No usamos `ignition` porque no es confiable.
4. **Modelo:** LightGBM muy regularizado, promedio de 5 semillas. Cuando dos modelos empatan dentro del ruido,
   elegimos el más simple.
5. **Explicación:** SHAP convierte cada predicción en un motivo en español y en una acción de cobranza recomendada.
6. **Agente:** redacta la explicación y los borradores de WhatsApp o de llamada. Las sanciones, como el bloqueo
   remoto, **nunca** se proponen sin revisión humana.

El perfil es del **vehículo y su contrato**, no de la persona: no usamos nacionalidad ni variables que la sustituyan.

## Cambio de regla de negocio

Las reglas (7 días, horizonte de 14 días, top 20 %, tratamiento de `Refinanciada`, pagos parciales y fechas de corte)
están en [`eval/config.py`](eval/config.py). Cambiar una regla es editar una línea y volver a ejecutar el pipeline.
Probamos 16 escenarios con datos reales, entre ellos otro umbral de atraso, un horizonte de 21 días, un top del
15 % al 30 % y cortes una semana antes. En todos el modelo supera a la regla de pagos, con un intervalo de confianza
que excluye el cero.

## Cómo ejecutarlo

Requiere [uv](https://docs.astral.sh/uv/) y Python 3.12+.

```bash
uv sync
uv run pytest -q                                      # tests, incluidos los de fuga temporal

# Demo con ~150 contratos FICTICIOS (no necesita datos reales)
uv run streamlit run models/victor/app/app.py         # http://localhost:8501

# Pipeline completo (necesita los datos confidenciales de Millennium fuera del repo)
cp .env.example .env                                  # definir DATA_DIR
uv run python -m models.victor.run_all

# Agente de cobranza con aprobación humana (modo por reglas)
uv run python -m models.andres.agente reglas --demo
```

Con `ANTHROPIC_API_KEY` definida, el agente de la app usa Claude y solo le envía datos del contrato ficticio
seleccionado. Sin clave, usa una plantilla determinista y la demo funciona igual.

## Datos y privacidad (Ley 29733)

Los datos de Millennium son **confidenciales y no están en este repositorio**: ni el Excel ni el GPS. La única
excepción es la carpeta [`predicciones/`](predicciones/) (`predicciones_contrato.csv` y `predicciones_cuota.csv`), que
el reto pide incluir: solo tiene el código anonimizado del cliente, la fecha y la probabilidad. El resto de los
resultados se escribe fuera del repo (`$OUTPUT_DIR`), los documentos versionados solo contienen métricas agregadas y la
app pública usa exclusivamente clientes ficticios.

## Licencia

[MIT](LICENSE) © 2026 The clauders.
