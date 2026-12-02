# models/leonardo · Prototipo de cobranza preventiva

Trabajo de **Leonardo** (rama `leonardo`): un prototipo web **simple y visual** para cobranzas, con un modelo propio
para cada entregable, un asistente de IA **local y gratuito** y la alerta **🚕 Conductor en apuros**.
Sirve además como **verificación independiente** del pipeline oficial de `models/victor/`.

> Los archivos de entrega oficiales del equipo salen del pipeline de `models/victor/`. Este modelo se construyó por
> separado y coincide con él en el **92 %** (Entregable 1) y el **89 %** (Entregable 2) de los casos de prioridad
> alta (top 20 %), que es lo que mide el jurado.

## Qué hace la app (`src/app_simple.py`)

- **Dos botones**: Entregable 1 (por cliente, regla original) y Entregable 2 (por cuota, regla del 30-nov).
- **Cuatro números grandes**: evaluados, prioridad alta, conductores en apuros y "X de cada 10 atrasos detectados".
- **📋 Lista** de a quién llamar, con riesgo, motivo en lenguaje simple y acción. En el Entregable 2, además, qué día
  vence la cuota y qué día conviene llamar (2 días antes).
- **🔎 Cliente**: riesgo, motivos, historial de pagos y uso del vehículo (km/día, sin ubicaciones).
- **🤖 Asistente**: chat en español que consulta el modelo con herramientas. Corre en la laptop con Ollama
  (`qwen2.5:3b`), sin enviar datos a terceros; quedó listo para Grok vía API compatible con OpenAI.
- **📥 Descargas** de los dos archivos de entrega.
- **🛰️ Interruptor de GPS** y guía **📖 ¿Cómo leer esta app?**. Se adapta a teléfono (la lista pasa a tarjetas).

## Resultados (validación walk-forward, sin fuga temporal)

| | Este modelo | Regla simple de pagos |
|---|---:|---:|
| Entregable 1 · captura en el top 20 % | 0.58 | 0.53 |
| Entregable 2 · recall@20 % (702 cuotas) | 0.70 | — |

Detalle, variantes descartadas y hallazgos en [`RESULTS.md`](RESULTS.md).

## Estructura

| Ruta | Qué es |
|---|---|
| `src/app_simple.py` | **App final** (Streamlit). `app.py`, `app_v2.py` y `app_v3.py` son las versiones anteriores |
| `src/modelo.py`, `src/modelo_v2.py` | Modelo por contrato (Entregable 1): ensamble Random Forest + Regresión Logística |
| `src/cuota.py`, `src/modelo_cuota.py` | Modelo por cuota (Entregable 2): población al día, etiqueta del 30-nov, GPS hasta el 8-nov |
| `src/entregables.py` | Genera los dos CSV: `python src/entregables.py` |
| `src/diferenciales.py` | 🚕 Conductor en apuros (uso del vehículo ≤ 60 % de lo habitual) |
| `src/agente.py`, `agente_v2.py`, `agente_v3.py` | Asistente con herramientas; seudonimiza los códigos (C-###) antes de un proveedor externo |
| `src/config.py` | Reglas de negocio parametrizadas (umbral, horizonte, refinanciada) |
| `src/experiment*.py` | Experimentos: 8 modelos, robustez ante cambios de regla, v1 vs v2, por cuota |
| `tests/` | 14 pruebas, entre ellas **no fuga temporal** y que la población reproduce las 702 cuotas oficiales |
| `scripts/` | Prender/apagar el prototipo (Ollama + app + túnel Cloudflare) y guardar claves fuera del repo |
| `docs/Investigacion_Modelos_ML_Millennium.pdf` | Investigación inicial (Kaggle, 8 modelos, piloto GPS). Solo métricas agregadas |

## Cómo ejecutarlo

Los datos de Millennium **no están en el repo**. Colócalos así (las rutas ya están en `.gitignore`):

```
models/leonardo/millennium-cuotas-y-pagos-1nov.xlsx
models/leonardo/data/millennium/      # dataset privado del equipo en Kaggle (parquet + plantillas)
```

```bash
cd models/leonardo
pip install -r requirements.txt
python src/gps_diario.py && python src/gps_diario.py nov   # tablas diarias de GPS (sep-oct y 1-8 nov)
python src/entregables.py                                   # data/predicciones_contrato.csv y data/predicciones_cuota.csv
python -m pytest tests -q                                   # 14 pruebas (necesitan los datos)
streamlit run src/app_simple.py                             # http://localhost:8501
```

La app pide una contraseña de equipo: `scripts/guardar_clave_app.ps1` guarda solo su hash en `~/.millennium/`.
`scripts/iniciar_prototipo.ps1` levanta Ollama, la app y un túnel de Cloudflare con contraseña.

## Versión pública con datos de prueba

Si el Excel real no está (por ejemplo en Streamlit Community Cloud), la app pasa sola a **modo prueba**: genera en
~3 s datos **100 % ficticios** con `demo/generar_demo.py` (320 clientes inventados, cuotas, pagos y km por día con
patrones parecidos a los reales), entrena los modelos con ellos y muestra un aviso arriba. Así el jurado puede usar
la app completa sin que ningún dato de Millennium salga de las máquinas del equipo. El asistente de IA queda apagado
en esa versión (corre en local con Ollama).

```bash
MILLENNIUM_DATOS_PRUEBA=1 streamlit run src/app_simple.py   # forzar el modo prueba aunque estén los datos reales
```

En Streamlit Community Cloud: *Main file path* = `models/leonardo/src/app_simple.py`, Python 3.12
(las dependencias se leen de `src/requirements.txt`).

## Privacidad (Ley 29733)

- Nada de datos, CSV, modelos entrenados ni claves en el repo. Las claves (contraseña, API key) viven en `~/.millennium/`.
- La app solo muestra métricas diarias agregadas del vehículo (km/día), nunca ubicaciones.
- El asistente corre local; si se usa un proveedor externo, recibe alias `C-###` en lugar de los códigos reales.

El código y los comentarios están en español por el tiempo del evento.
