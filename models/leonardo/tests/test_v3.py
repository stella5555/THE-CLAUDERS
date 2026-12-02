"""Pruebas v3 (regla del 30-nov).  Ejecutar:  python -m pytest tests -q"""
import sys
from pathlib import Path
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))
from data import cargar  # noqa: E402
from cuota import filas_cuota, en_mora, panel_cuota, CORTE_E2, FECHA_DATOS, PLANTILLA_CUOTA  # noqa: E402

EXCEL = SRC.parent / "millennium-cuotas-y-pagos-1nov.xlsx"


@pytest.fixture(scope="module")
def d():
    return cargar(EXCEL)


@pytest.fixture(scope="module")
def M3():
    from modelo_cuota import ModeloCuota
    return ModeloCuota.cargar_o_entrenar()


def test_poblacion_reproduce_la_plantilla(d):
    """Nuestra definicion (clientes al dia, 2 cuotas del 2 al 15-nov) = las 702 cuotas oficiales."""
    c = filas_cuota(d, CORTE_E2, con_etiqueta=False)
    t = pd.read_csv(PLANTILLA_CUOTA, encoding="utf-8-sig")
    assert set(zip(c.cli, c.n)) == set(zip(t.codigo_cliente, t.n_cuota))
    assert len(t) == 702 and t.codigo_cliente.nunique() == 351
    assert not (set(t.codigo_cliente) & en_mora(d, CORTE_E2))  # ningun cliente en mora


def test_etiquetas_de_entrenamiento_observables(d):
    P = panel_cuota(d)
    assert (P.fexp + pd.Timedelta(days=7) <= FECHA_DATOS).all()     # desenlace conocido al 1-nov
    for T, g in P.groupby("corte"):
        assert not (set(g.cli) & en_mora(d, T))                       # misma poblacion en cada corte historico


def test_gps_de_entrenamiento_no_pasa_de_octubre(M3):
    """El entrenamiento usa GPS hasta corte+7 <= 25-oct; la semana 1-8 nov solo se usa para predecir."""
    assert M3.P.corte.max() + pd.Timedelta(days=7) <= pd.Timestamp("2026-10-31")


def test_csv_entregable_2(M3, tmp_path):
    _, t = M3.csv_entrega(M3.pred, tmp_path / "c.csv")
    pl = pd.read_csv(PLANTILLA_CUOTA, encoding="utf-8-sig")
    assert list(t.columns) == ["codigo_cliente", "n_cuota", "fecha_esperada", "probabilidad"]
    assert t[["codigo_cliente", "n_cuota"]].equals(pl[["codigo_cliente", "n_cuota"]])   # mismo orden que la plantilla
    assert t.probabilidad.between(0, 1).all() and t.probabilidad.notna().all()


def test_entregable_1_sin_datos_nuevos():
    """El Entregable 1 usa la regla original y ninguna variable de GPS (ni de la semana 1-8 nov)."""
    from config import Rules
    from modelo_v2 import ModeloV2
    M = ModeloV2(Rules())
    assert M.r.umbral_dias == 7 and M.r.horizonte_dias == 14 and not M.r.refinanciada_es_impaga
    assert M.G is None and not M.usar_gps


def test_modelo_cuota_supera_al_azar(M3):
    assert M3.validacion.recall20.mean() > 0.5      # al azar seria 0.20
