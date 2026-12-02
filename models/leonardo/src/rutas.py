"""Rutas de datos. Con MILLENNIUM_DATOS_PRUEBA=1 todo se lee de demo/ (datos 100 % ficticios, publicables)."""
import os
from pathlib import Path

CODIGO = Path(__file__).resolve().parent.parent
# sin el Excel real (por ejemplo en la nube, donde los datos confidenciales nunca se suben) se usan los ficticios
PRUEBA = os.environ.get("MILLENNIUM_DATOS_PRUEBA") == "1" or not (CODIGO / "millennium-cuotas-y-pagos-1nov.xlsx").exists()
RAIZ = CODIGO / "demo" if PRUEBA else CODIGO
DATA = RAIZ / "data"

if PRUEBA and not (DATA / "gps_diario_nov.parquet").exists():
    # los datos ficticios no se versionan (el .gitignore del equipo bloquea xlsx/parquet): se generan aquí en ~3 s
    import importlib.util
    _spec = importlib.util.spec_from_file_location("generar_demo", CODIGO / "demo" / "generar_demo.py")
    _mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod); _mod.generar()
