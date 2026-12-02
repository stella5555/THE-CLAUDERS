"""Genera los DOS entregables de forma reproducible:

  python src/entregables.py

- Entregable 1: data/predicciones_contrato.csv  -> regla ORIGINAL, solo datos hasta el 1-nov
  (modelo por contrato v2; no lee el GPS de noviembre ni ningun dato posterior al corte).
- Entregable 2: data/predicciones_cuota.csv     -> regla del 30-nov, por cuota, GPS hasta el 8-nov.
"""
import sys
import pandas as pd
from config import Rules
from modelo_v2 import ModeloV2
from cuota import DATA


def entregable_1():
    M = ModeloV2(Rules()).entrenar(validar=False)   # regla original: >=7 dias en 14 dias, refinanciada no es impaga
    pred = M.predecir()
    path, t = M.csv_entrega(pred, DATA / "predicciones_contrato.csv")
    return path, t


def entregable_2():
    from modelo_cuota import ModeloCuota
    M = ModeloCuota().entrenar()
    M.pred = M.predecir()
    return M.csv_entrega(M.pred)


if __name__ == "__main__":
    quien = sys.argv[1:] or ["1", "2"]
    if "1" in quien:
        p, t = entregable_1()
        print(f"Entregable 1: {p} ({len(t)} contratos, prob. media {t.probabilidad.mean():.3f})")
    if "2" in quien:
        p, t = entregable_2()
        print(f"Entregable 2: {p} ({len(t)} cuotas, prob. media {t.probabilidad.mean():.3f})")
