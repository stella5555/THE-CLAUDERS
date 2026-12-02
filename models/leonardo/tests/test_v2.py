"""Pruebas automaticas v2.  Ejecutar:  python -m pytest tests -q"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))
from config import Rules  # noqa: E402
from data import cargar, features_pagos  # noqa: E402
from features_v2 import features_extra  # noqa: E402

EXCEL = SRC.parent / "millennium-cuotas-y-pagos-1nov.xlsx"
PLANTILLA = SRC.parent / "data" / "millennium" / "plantilla_predicciones.csv"


@pytest.fixture(scope="module")
def d():
    return cargar(EXCEL)


@pytest.fixture(scope="module")
def M():
    from modelo_v2 import ModeloV2
    return ModeloV2.cargar_o_entrenar()


def _futuro_alterado(d, T):
    """Cambia TODO lo que ocurre despues de T: si las variables cambian, hay fuga temporal."""
    x = d.copy()
    rng = np.random.RandomState(0)
    f1_fut = x.f1 > T
    x.loc[f1_fut, "f1"] = x.loc[f1_fut, "f1"] + pd.to_timedelta(rng.randint(1, 9, f1_fut.sum()), "D")
    fc_fut = x.fcomp > T
    x.loc[fc_fut, "fcomp"] = pd.NaT
    no_cerrada_en_T = ~(x.fcomp.notna() & (x.fcomp <= T))
    x.loc[no_cerrada_en_T, "npag"] = rng.randint(0, 5, no_cerrada_en_T.sum())
    x.loc[no_cerrada_en_T, "com"] = "Fraccionada (acuerdo de pago), completada"
    return x


@pytest.mark.parametrize("T", ["2026-09-20", "2026-10-11", "2026-10-25"])
def test_sin_fuga_temporal(d, T):
    T = pd.Timestamp(T)
    alt = _futuro_alterado(d, T)
    for f in (features_pagos, features_extra):
        a, b = f(d, T), f(alt, T)
        pd.testing.assert_frame_equal(a.sort_index(), b.sort_index(), check_dtype=False, obj=f.__name__)


def test_cortes_respetan_el_desenlace():
    for r in (Rules(), Rules(umbral_dias=10), Rules(horizonte_dias=7), Rules(horizonte_dias=28, umbral_dias=10)):
        for c in r.cortes_entrenables():
            assert c + pd.Timedelta(days=r.horizonte_dias + r.umbral_dias) <= r.fecha_datos


def test_csv_de_entrega(M, tmp_path):
    _, t = M.csv_entrega(M.pred, tmp_path / "p.csv")
    plantilla = pd.read_csv(PLANTILLA, encoding="utf-8-sig")
    assert list(t.columns) == ["codigo_cliente", "fecha_corte", "probabilidad"]
    assert len(t) == len(plantilla) == 492
    assert set(t.codigo_cliente) == set(plantilla.codigo_cliente)
    assert t.probabilidad.between(0, 1).all() and t.probabilidad.notna().all()
    assert (t.fecha_corte == "2026-11-01").all()


def test_seudonimos_no_filtran_codigos(M):
    import json, re
    from agente_v2 import AgenteV2
    a = AgenteV2(M, M.pred, proveedor="ollama")
    salida = json.dumps(a.seud.ocultar([a.plan_cobranza(), a.contratos_empeorando(10), a.lista_prioridad(20),
                                        a.detalle_contrato(M.pred.index[0])]), ensure_ascii=False, default=str)
    assert not re.search(r"CLI\d{5}", salida)
    c = M.pred.index[5]
    assert a.seud.revelar(a.seud.ocultar(f"contrato {c}")) == f"contrato {c}"


def test_plan_respeta_capacidad(M):
    from negocio import plan_por_capacidad
    A = plan_por_capacidad(M.pred, M, gestores=2, llamadas_dia=10, dias=5)
    assert A.groupby("dia_contacto").size().max() <= 20
    assert len(A) <= 100 and A.index.is_unique
    assert A.probabilidad.min() >= M.pred.probabilidad.iloc[len(A) - 1] - 1e-9  # se eligen los de mayor riesgo


def test_modelo_supera_regla_simple(M):
    met = M.metricas
    assert met.loc["Ensamble RF+LogReg", "captura20"] > met.loc["Regla: racha+abiertas", "captura20"]
