# Resultados: <nombre> / <nombre del modelo>

Copia este archivo a `models/<tu-nombre>/RESULTS.md` y actualízalo en cada experimento relevante
(agrega una sección por versión; no borres las anteriores).

## Resumen

| Campo | Valor |
|---|---|
| Autor / rama | `<nombre>` |
| Fecha | AAAA-MM-DD |
| Commit | `<hash corto>` |
| Notebook / script | `models/<nombre>/<archivo>` |
| Versión del dataset Kaggle | 2 |

## Modelo

- Algoritmo e hiperparámetros clave:
- Cómo se maneja "sin señal GPS" (no es 0 km):
- Cómo se trata `Refinanciada` (no es impaga):

## Features

| Grupo | Features | Ventana | Usa GPS / pagos |
|---|---|---|---|
| ej. uso del vehículo | km/día, horas activas, días trabajados | últimas 2 y 4 semanas | GPS |
| ej. historial de pagos | atraso actual, cuotas pagadas con atraso | últimas 4 semanas | pagos |

Confirmación de corte temporal (ninguna feature usa información posterior al corte): [ ] sí

## Validación (protocolo de `eval/README.md`)

| Corte | Variante | recall@top20% modelo | recall@top20% baseline pagos | Mejora | AUC modelo | AUC baseline |
|---|---|---:|---:|---:|---:|---:|
| 2026-10-18 | todos |  |  |  |  |  |
| 2026-10-18 | solo atrasos nuevos |  |  |  |  |  |
| 2026-10-11 | todos |  |  |  |  |  |
| 2026-10-04 | todos |  |  |  |  |  |

## Explicación para cobranzas

- Señales principales (en lenguaje de negocio):
- Motivo y acción de cobranza propuestos por alerta:

## Notas

- Hallazgos (posible bonus), limitaciones, ideas pendientes:
- Reglas de negocio parametrizadas en `eval/config.py`: [ ] sí
