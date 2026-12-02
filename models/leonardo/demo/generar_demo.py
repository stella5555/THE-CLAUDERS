"""Genera DATOS DE PRUEBA 100 % ficticios para publicar la app sin datos de Millennium.

Imita solo la FORMA de los datos (11 cuotas semanales por cliente, pagos con atraso, km por día) con patrones
inventados: clientes con distinta propensión a atrasarse, atrasos que se repiten y conductores que bajan el uso de su
vehículo antes de atrasarse. Ningún cliente, vehículo ni valor corresponde a una persona real.

Uso:  python demo/generar_demo.py      ->  demo/millennium-cuotas-y-pagos-1nov.xlsx y demo/data/gps_diario*.parquet
"""
from pathlib import Path
import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
CORTE = pd.Timestamp("2026-11-01")
N = 320
rng = np.random.default_rng(2026)

DOW_P = np.array([0.06, 0.2, 0.19, 0.19, 0.19, 0.16, 0.01])   # día de vencimiento (lun..dom)
DIAS_GPS = pd.date_range("2026-09-01", "2026-11-08", freq="D")


def clientes():
    c = pd.DataFrame({"cli": [f"DEMO{i:04d}" for i in range(1, N + 1)],
                      "code": [f"UNID-D{i:04d}" for i in range(1, N + 1)]})
    c["riesgo"] = rng.beta(1.1, 5.0, N)
    c["dow"] = rng.choice(7, N, p=DOW_P)
    c["n0"] = np.clip(rng.lognormal(3.6, 0.8, N).astype(int), 2, 230)
    c["km_base"] = np.clip(rng.normal(165, 45, N), 60, 320)
    # episodio de "apuros": baja fuerte del uso del vehículo durante 1-3 semanas
    tiene = rng.random(N) < 0.14 + 0.35 * c.riesgo
    ini = pd.to_datetime("2026-09-08") + pd.to_timedelta(rng.integers(0, 61, N), "D")
    c["apuro_ini"] = pd.Series(ini).where(tiene)
    c["apuro_fin"] = c.apuro_ini + pd.to_timedelta(rng.integers(7, 22, N), "D")
    c["apuro_factor"] = rng.uniform(0.05, 0.5, N)
    return c


def gps(c):
    filas = []
    for _, r in c.iterrows():
        dow_f = np.array([1.0, 1.0, 1.0, 1.05, 1.15, 1.25, 0.8])
        for dia in DIAS_GPS:
            km = r.km_base * dow_f[dia.dayofweek] * rng.lognormal(0, 0.28)
            if pd.notna(r.apuro_ini) and r.apuro_ini <= dia <= r.apuro_fin:
                km *= r.apuro_factor
            senal = rng.random() > 0.06
            pts = int(rng.integers(900, 2200)) if senal else int(rng.integers(0, 600))
            km_med = km if senal else km * rng.uniform(0, 0.3)
            filas.append((r.code, dia, pts, senal, km_med, km_med / rng.uniform(22, 32), rng.uniform(55, 105),
                          max(1.0, round(km_med / rng.uniform(10, 25))), km_med * rng.uniform(0.03, 0.3),
                          float(rng.poisson(1.5)), float(rng.poisson(0.8)), 0.0, float(rng.random() < 0.01),
                          float(rng.random() < 0.05), float(rng.random() < 0.02), 0.0, 0.0, 0.0))
    g = pd.DataFrame(filas, columns=["unit_code", "dia", "n_points", "con_senal", "km", "h_mov", "vmax", "n_viajes",
                                     "km_noche", "brusco", "exceso", "ev_manipulacion", "ev_desconexion",
                                     "ev_parado_largo", "ev_bateria_baja", "ev_choque", "pts_bloq", "bloq"])
    g["n_points"] = g.n_points.astype("int32")
    for col in ["km", "vmax", "km_noche"]:
        g[col] = g[col].astype("float32")
    return g


def cuotas(c):
    filas = []
    for _, r in c.iterrows():
        prim = pd.Timestamp("2026-08-31") + pd.Timedelta(days=int((r.dow - 0) % 7))
        prev = 0
        for k in range(11):
            fexp = prim + pd.Timedelta(days=7 * k)
            apuro = pd.notna(r.apuro_ini) and (r.apuro_ini - pd.Timedelta(days=3)) <= fexp <= (r.apuro_fin + pd.Timedelta(days=10))
            p_grave = np.clip(0.02 + 0.5 * r.riesgo + 0.22 * apuro + 0.3 * (prev >= 7) + 0.1 * (4 <= prev < 7), 0, 0.92)
            p_leve = np.clip(0.18 + 0.45 * r.riesgo, 0, 0.9)
            u = rng.random()
            if u < p_grave:
                atr = 7 + int(rng.geometric(0.18))
            elif u < p_grave + (1 - p_grave) * p_leve:
                atr = int(rng.integers(1, 7))
            else:
                atr = -int(rng.choice([0, 0, 0, 1, 1, 2, 3]))
            fcomp = fexp + pd.Timedelta(days=atr)
            parcial = atr >= 4 and rng.random() < 0.12
            f1 = fexp + pd.Timedelta(days=int(rng.integers(0, max(1, atr - 1)))) if parcial else fcomp
            npag = int(rng.integers(2, 4)) if parcial else 1
            com = ""
            if parcial:
                com = "Fraccionada (acuerdo de pago), completada"
            if fcomp > CORTE:                       # lo que pasa después del 1-nov no se ve en el archivo
                if parcial and f1 <= CORTE:
                    npag, fcomp, com = 1, pd.NaT, "Fraccionada (acuerdo de pago), en curso al 1 nov"
                else:
                    npag, f1, fcomp, com = 0, pd.NaT, pd.NaT, ""
                if fexp <= CORTE - pd.Timedelta(days=20) and rng.random() < 0.15:
                    com = "Refinanciada"
            d1 = int((f1 - fexp).days) if pd.notna(f1) else "No aplica"
            atraso = int((fcomp - fexp).days) if pd.notna(fcomp) else "No aplica"
            filas.append((r.cli, r.code, int(r.n0 + k), fexp, npag, f1, fcomp, d1, atraso, com or np.nan))
            prev = atr
    return pd.DataFrame(filas, columns=["Código de cliente", "Código de unidad (API)", "Nº de cuota", "Fecha esperada de pago",
                                        "Nº de pagos", "Fecha del primer pago", "Fecha en que se completó",
                                        "Días hasta el primer pago", "Días de atraso (hasta completar)", "Comentario"])


def generar():
    c = clientes()
    (AQUI / "data").mkdir(parents=True, exist_ok=True)
    g = gps(c)
    g[g.dia <= "2026-10-31"].to_parquet(AQUI / "data" / "gps_diario.parquet", index=False)
    g[g.dia > "2026-10-31"].to_parquet(AQUI / "data" / "gps_diario_nov.parquet", index=False)
    q = cuotas(c)
    with pd.ExcelWriter(AQUI / "millennium-cuotas-y-pagos-1nov.xlsx") as w:
        q.to_excel(w, sheet_name="Cuotas y pagos", index=False)
        pd.DataFrame({"Aviso": ["DATOS DE PRUEBA 100% FICTICIOS: no corresponden a clientes reales."]}).to_excel(w, sheet_name="Aviso", index=False)
    v = pd.to_numeric(q["Días de atraso (hasta completar)"], errors="coerce")
    print(f"{len(c)} clientes · {len(q)} cuotas · {len(g)} días GPS · atraso 7+: {(v >= 7).mean():.1%}")


if __name__ == "__main__":
    generar()
