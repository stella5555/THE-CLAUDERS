# THE-CLAUDERS
El cambio que anunciarán es de una regla de negocio, por ejemplo cambiar los 7 días o el horizonte de 2 semanas. No necesariamente van a quitar columnas. Igual conviene dejar esos valores como parámetros en el código para recalcular rápido.

> Los valores de negocio (7 días, 14 días, 20 %) están en [`eval/config.py`](eval/config.py). Impórtalos, no los escribas a mano.

**Reto "Del volante a la cuota"** (HACK[CIS] UNI 2026, track Fintech de Millennium): predecir, por
contrato, la probabilidad de llegar a **7 o más días de atraso** en las cuotas que vencen del
**2 al 15 de noviembre de 2026**, y proponer una acción de cobranza por cada alerta.

**Fecha límite: miércoles 2 de diciembre de 2026, 4:00 p. m. (Lima).** Los commits posteriores no cuentan.

## Empieza aquí (equipo)

1. Pide acceso al dataset privado de Kaggle y abre el notebook inicial (**Copy & Edit**):
   - Dataset (versión 2): <https://www.kaggle.com/datasets/victor123456789/the-clauders-millennium-hackcis>
   - Notebook: <https://www.kaggle.com/code/victor123456789/the-clauders-millennium-starter>
2. Clona el repo y cámbiate a **tu rama** (`hilary`, `victor` o `leonardo`).
3. Entrena en Kaggle. Exporta el notebook a `models/<tu-nombre>/` y haz commit.
4. Valida con el protocolo común de [`eval/README.md`](eval/README.md) y anota todo en `models/<tu-nombre>/RESULTS.md`.

## Qué hay que entregar

| Entregable | Detalle |
|---|---|
| Predicciones (obligatorio) | CSV con la plantilla de Millennium `plantilla_predicciones.csv`: `codigo_cliente`, `fecha_corte` (`2026-11-01`), `probabilidad`. **492 filas** (un contrato por fila; los otros 6 no se evalúan). Encabezado en [`docs/templates/`](docs/templates/plantilla_predicciones_header.csv) |
| Recomendado | Motivo y acción de cobranza por contrato en alerta, y explicación en lenguaje de negocio |
| Bonus | Un hallazgo que cambiaría cómo opera el leasing |
| Demo | Agentes, repo, video de máximo 1 minuto y PDF de máximo 7 láminas |

## Cómo se evalúa

- **Métrica:** de los atrasos reales de 7+ días, qué porcentaje queda dentro del **20 % de contratos más riesgosos** (recall@top20 %).
- **Mejora** frente a un modelo que usa solo el historial de pagos (Millennium también tiene su propio prototipo).
- Cada alerta debe entenderse sin ayuda (motivo + acción).
- **Puntaje final:** impacto de negocio 50 %, prototipo 20 %, creatividad 20 %, agentes de IA 5 %, pitch 5 %.

## Datos

- **Excel** de cuotas y pagos: 498 contratos, cuotas semanales, corte `2026-11-01`.
- **GPS por vehículo:** `2026-09-01` a `2026-10-31` (la ventana de la API termina el 31 oct 23:59 hora de Lima).
- Documentación de columnas: `DATASET_README.md` **dentro del dataset privado de Kaggle** (no se publica aquí porque describe la data confidencial). Texto del reto: [`docs/reto.md`](docs/reto.md). API: [`docs/api_docs.md`](docs/api_docs.md).
- Normalmente se usa el dataset de Kaggle. La descarga cruda desde la API solo la hace el líder del equipo (ver abajo).

## Reglas que no se negocian

| Regla | Qué significa |
|---|---|
| Corte temporal estricto | Solo información anterior al corte (`2026-11-01`). Incumplirlo anula la solución |
| Sin señal no es inactividad | Un día sin puntos GPS no es 0 km. Modela la ausencia (`coverage.has_signal`) |
| El perfil es vehículo + contrato | No es la conducta personal del titular |
| `Refinanciada` no es impaga | No la trates como cuota no pagada |
| Cambio de regla de negocio | Se anunciará durante el evento. Mantén las reglas en config |

## Datos confidenciales (Ley 29733)

- **Nunca** subas al repo datos, parquet, Excel, CSV, submissions, tokens ni `.env` (el `.gitignore` los bloquea, pero revisa antes de cada commit).
- **Limpia los outputs de los notebooks** antes de hacer commit: `uv run nbstripout <archivo.ipynb>` (o `uv run nbstripout --install` una vez por clon). Un `df.head()` guardado en el notebook filtra datos.
- No intentes identificar personas ni reconstruir domicilios o rutinas. Trabaja con rasgos agregados de comportamiento.
- Ninguna sanción se aplica sin revisión humana: las acciones son gestiones de cobranza.
- Al cierre del evento, **elimina todas tus copias** (locales, Kaggle y outputs).
- El repo es **privado** (desde el 2026-11-30; antes fue público). Igual trátalo como si pudiera publicarse: si algo sensible se subió por error, avisa de inmediato al líder, porque borrar el último commit no basta.

## Flujo de trabajo con ramas

Una rama por integrante: `hilary`, `victor`, `leonardo`. Cada quien trabaja solo en
`models/<su-nombre>/` de su rama.

```bash
git clone https://github.com/stella5555/THE-CLAUDERS.git
cd THE-CLAUDERS
git switch <tu-nombre>                      # hilary | victor | leonardo
# ...trabaja en models/<tu-nombre>/ ...
git add models/<tu-nombre>
git commit -m "feat(models): <qué hiciste>" # commits chicos y frecuentes
git push origin <tu-nombre>
```

**Resultados:** copia [`docs/templates/RESULTS_TEMPLATE.md`](docs/templates/RESULTS_TEMPLATE.md) a
`models/<tu-nombre>/RESULTS.md` y completa: modelo, features, métrica recall@top20 % del backtest,
comparación con el baseline de pagos y notas.

**Prototipo interactivo (cada uno, en su rama):** cuando tengas un modelo, pídele a Claude:

1. Crear un **prototipo funcional en Streamlit** con tu modelo, usando **clientes ficticios** (datos sintéticos que imitan el esquema, nunca la data real), en `models/<tu-nombre>/app/`.
2. Crear un **túnel público con `cloudflared`** para ese Streamlit y compartir el enlace con el equipo, así todos podemos interactuar con lo que cada uno va creando.

```bash
uv add streamlit                                         # en tu rama
uv run streamlit run models/<tu-nombre>/app/app.py       # http://localhost:8501
cloudflared tunnel --url http://localhost:8501           # imprime un https://*.trycloudflare.com
```

El enlace de `trycloudflare.com` es **público**: cualquiera que lo tenga puede abrir la app. Por eso
el prototipo solo usa clientes ficticios. El túnel se cierra al detener el comando (`Ctrl+C`).

**Elección final:** el equipo compara los `RESULTS.md`, elige el mejor modelo y lo integra a `main`
mediante un Pull Request (con revisión de al menos otra persona).

**¿Se une un cuarto integrante?** Crea su rama y su carpeta desde `main`:

```bash
git switch main && git pull
git switch -c <nuevo-nombre>
mkdir -p models/<nuevo-nombre>      # copia models/hilary/README.md como base y ajusta el nombre
git add models/<nuevo-nombre> && git commit -m "chore(models): add <nuevo-nombre> workspace"
git push -u origin <nuevo-nombre>
```

Commits en inglés con [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `chore:`).

## Configuración local

Requiere [uv](https://docs.astral.sh/uv/) y Python 3.12+.

```bash
uv sync                      # crea .venv con las dependencias fijadas en uv.lock
cp .env.example .env         # solo si vas a descargar desde la API (necesitas el token)
uv run pytest -q             # verifica que las métricas pasan sus tests
```

### Descarga cruda de GPS (solo el líder, opcional)

Requiere `MILLENNIUM_API_KEY` en `.env` y el Excel del reto en `data_real/` (carpeta ignorada por git).
El Excel debe llamarse `data_real/millennium-cuotas-y-pagos-1nov.xlsx`.

```bash
uv run ingest/download_gps.py          # reanudable; escribe data_real/gps_raw/
uv run ingest/status.py --watch        # progreso
uv run ingest/build_parquet.py         # convierte a parquet en data_real/parquet/
```

El límite de la API es 240 peticiones por minuto y se comparte entre todo el equipo. No la uses si
puedes leer el dataset de Kaggle.

## Estructura del repo

| Ruta | Contenido |
|---|---|
| `models/<nombre>/` | Trabajo de cada integrante (notebook exportado, scripts, `RESULTS.md`) |
| `eval/` | Protocolo de validación, `config.py` con las reglas de negocio y `metrics.py` |
| `tests/` | Tests de las métricas |
| `ingest/` | Scripts de descarga de GPS y construcción de parquet |
| `notebooks/starter/` | Notebook inicial y `kernel-metadata.json` de Kaggle |
| `docs/` | Texto del reto, data card, docs de la API y plantillas |

No se incluye `synth/` (generador sintético): usa un esquema desactualizado respecto a los datos reales.
