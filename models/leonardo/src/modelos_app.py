"""Los 4 modelos que usa la app simple (Entregable 1/2, con o sin GPS), guardados en cache."""
from pathlib import Path
import joblib

DATA = Path(__file__).resolve().parent.parent / "data"
CACHE = DATA / "cache_simple"


def cuota(usar_gps=True):
    from modelo_cuota import ModeloCuota          # tambien carga las frases en lenguaje simple
    return ModeloCuota.cargar_o_entrenar(usar_gps)


def contrato(usar_gps=False):
    import modelo_cuota  # noqa: F401  (frases simples para los motivos)
    from modelo import Modelo
    f = CACHE / f"contrato_{'gps' if usar_gps else 'pagos'}.joblib"
    if f.exists():
        return joblib.load(f)
    M = Modelo(usar_gps=usar_gps).entrenar()
    M.pred = M.predecir()
    f.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(M, f, compress=3)
    return M


if __name__ == "__main__":
    import time
    for nombre, fn, g in [("cuota con GPS", cuota, True), ("cuota sin GPS", cuota, False),
                          ("contrato sin GPS", contrato, False), ("contrato con GPS", contrato, True)]:
        t0 = time.time(); M = fn(g)
        print(f"{nombre}: {len(M.pred)} filas, {time.time() - t0:.0f} s")
