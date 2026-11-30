# Protocolo de validación compartido

Todos los modelos se comparan con **el mismo backtest temporal**. Así los números de
`models/<nombre>/RESULTS.md` son comparables y el equipo elige el mejor modelo con criterio.

## Por qué un backtest

No conocemos las etiquetas reales de las cuotas del 2 al 15 de noviembre. Simulamos el reto
dentro del historial: nos ponemos en una fecha de corte pasada, usamos solo lo que se sabía
entonces y predecimos lo que pasó en las 2 semanas siguientes.

## Protocolo (resumen)

| Elemento | Definición |
|---|---|
| Corte principal | `2026-10-18` (`eval/config.py: BACKTEST_CUTOFF`) |
| Cuotas a predecir | las que vencen del `2026-10-19` al `2026-11-01` (horizonte de 14 días) |
| Información permitida | pagos con fecha `<= corte`; GPS hasta el día anterior al corte (igual que el real: GPS hasta el 31 oct, corte 1 nov) |
| Etiqueta (cuota) | `days_late >= 7` (`DELAY_DAYS`) |
| Etiqueta (contrato) | `1` si alguna cuota de la ventana es positiva, `0` en otro caso |
| Métrica principal | **recall@top20%**: de todos los atrasos de 7+ días, qué fracción cae en el 20% de contratos con mayor score |
| Métrica secundaria | ROC AUC |
| Baseline | modelo solo con historial de pagos (ver abajo) |
| Mejora a reportar | `recall@top20% (modelo) - recall@top20% (baseline)` |

Las reglas de negocio (`7` días, `14` días, `20%`) viven en `eval/config.py`. **No las escriban
en otros archivos**: Millennium anunciará un cambio de regla durante el evento y debemos poder
recalcular rápido.

## Reglas de etiquetado (lo delicado)

1. **Reconstruir el estado al corte.** `cuotas.parquet` es una foto al 1 nov. Para un corte
   anterior, una cuota está "completada" solo si `completed_date <= corte`. Si no, está abierta
   y su atraso conocido es `corte - due_date`. Nunca uses `days_late` de una cuota completada
   después del corte como feature.
2. **Censura a la derecha.** Con el corte 18 oct, la foto llega hasta el 1 nov. Una cuota con
   vencimiento `d` y `not_completed_at_cutoff` solo se puede declarar positiva si
   `2026-11-01 - d >= 7`, es decir `d <= 2026-10-25`. Si vence después y sigue abierta el 1 nov,
   su etiqueta es **desconocida**: se excluye (ni positiva ni negativa).
3. **Cuota completada:** positiva si `days_late >= 7`, negativa si `days_late < 7`.
4. **`Refinanciada` no es impaga** (`is_refinanced`): nunca cuenta como positiva (etiqueta 0).
5. **Contratos sin etiqueta** (sin cuotas en la ventana, o todas desconocidas y ninguna
   positiva) se excluyen del backtest.
6. **Atrasos "nuevos".** Reporta también la variante que excluye los contratos que ya tenían
   una cuota abierta con 7+ días de atraso al corte (en el reto se miden "nuevos atrasos").
   Indica en `RESULTS.md` cuál variante usaste; por defecto, ambas.

## Folds extra (recomendado)

El corte 18 oct tiene censura parcial. Para robustez, repite con `2026-10-04` y `2026-10-11`
(`EXTRA_BACKTEST_CUTOFFS`), que casi no tienen censura pero tienen menos historial de GPS
(el GPS empieza el 1 sep). Reporta el promedio y los valores por fold.

## Baseline de solo pagos

Un score simple, determinista y sin GPS, calculado con la información al corte:

1. mayor atraso actual entre las cuotas abiertas (`corte - due_date`);
2. desempate: número de cuotas pagadas con atraso en las últimas 4 semanas;
3. desempate: atraso medio histórico.

Todo modelo con GPS debe superar este baseline para que el GPS justifique su valor.
(Millennium tiene su propio prototipo; el baseline del equipo es solo la referencia local.)

## Uso de las métricas

```python
from eval.metrics import recall_at_top_k, roc_auc
from eval.config import TOP_FRAC

recall = recall_at_top_k(y_true, y_score, frac=TOP_FRAC)  # 0.2 por defecto
auc = roc_auc(y_true, y_score)
```

`recall_at_top_k` toma `ceil(frac * n)` contratos; los empates en el borde se reparten por valor
esperado, así que el resultado no depende del orden de las filas. Devuelve `nan` si no hay
positivos. Tests: `uv run pytest -q`.

## Checklist antes de reportar resultados

- [ ] Features calculadas solo con información al corte (nada posterior).
- [ ] Sin señal GPS no se trata como 0 km: se modela la ausencia (`coverage.has_signal`).
- [ ] `Refinanciada` no cuenta como impaga; cuotas censuradas excluidas.
- [ ] recall@top20% y AUC con el mismo corte y las mismas reglas de `eval/config.py`.
- [ ] Comparación contra el baseline de pagos.

## Nota sobre `synth/`

La carpeta `synth/` (generador sintético) **no se incluye** en este repo: usa un esquema
desactualizado que no coincide con los datos reales.
