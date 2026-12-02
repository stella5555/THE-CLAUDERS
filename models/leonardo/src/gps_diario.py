"""Tabla diaria por unidad (498 x 61) a partir del dataset del equipo (data/millennium).

Usa segments (km y horas de manejo), coverage (senal explicita), events (alertas)
y positions solo para el bloqueo remoto. No guarda coordenadas.
Salida: data/gps_diario.parquet  (unit_code, dia, km, h_mov, km_noche, con_senal, n_points, ...)
"""
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc

RAIZ = Path(__file__).resolve().parent.parent
M = RAIZ / "data" / "millennium"
OUT = RAIZ / "data" / "gps_diario.parquet"
PUNTOS_SENAL = 720  # ~2 h de reportes (1 punto cada ~10 s) = dia "con senal"


def main(M=M, OUT=OUT):
    cov = pd.read_parquet(M / "coverage.parquet", columns=["unit_code", "date", "n_points", "has_signal"])
    cov["dia"] = pd.to_datetime(cov.date)
    base = cov[["unit_code", "dia", "n_points"]].copy()
    base["con_senal"] = cov.has_signal & (cov.n_points >= PUNTOS_SENAL)

    s = pd.read_parquet(M / "segments.parquet", columns=["unit_code", "status", "start_ts", "distance_km", "duration_s", "max_speed_kmh"])
    s = s[s.status == "drive"]
    s["dia"] = s.start_ts.dt.normalize()
    s["noche"] = s.start_ts.dt.hour.isin([22, 23, 0, 1, 2, 3, 4, 5])
    g = s.groupby(["unit_code", "dia"])
    seg = pd.DataFrame({"km": g.distance_km.sum(), "h_mov": g.duration_s.sum() / 3600, "vmax": g.max_speed_kmh.max(),
                        "n_viajes": g.size()})
    seg["km_noche"] = s[s.noche].groupby(["unit_code", "dia"]).distance_km.sum()

    e = pd.read_parquet(M / "events.parquet", columns=["unit_code", "type", "message", "time_local"])
    e["dia"] = e.time_local.dt.normalize()
    msg = e.message.fillna("").str.strip().str.lower()
    e["brusco"] = msg.str.contains("brusc")
    e["exceso"] = e.type.eq("overspeed") | msg.str.startswith("exceso")
    e["ev_manipulacion"] = msg.str.contains("manipulac")
    e["ev_desconexion"] = e.type.isin(["offline_duration"]) | msg.str.contains("externa desconectada|error cobertura")
    e["ev_parado_largo"] = e.type.eq("stop_duration")
    e["ev_bateria_baja"] = msg.str.contains("bateria baja")
    e["ev_choque"] = msg.str.contains("crash")
    ev = e.groupby(["unit_code", "dia"])[["brusco", "exceso", "ev_manipulacion", "ev_desconexion",
                                         "ev_parado_largo", "ev_bateria_baja", "ev_choque"]].sum()

    # bloqueo remoto (inmovilizador): dias con algun punto lock=True, leyendo solo 3 columnas por archivo
    bl = []
    for f in sorted((M / "positions").glob("*.parquet")):
        t = pq.read_table(f, columns=["unit_code", "ts_local", "lock"], filters=[("lock", "==", True)])
        if t.num_rows:
            d = t.to_pandas()
            d["dia"] = d.ts_local.dt.normalize()
            bl.append(d.groupby(["unit_code", "dia"]).size().rename("pts_bloq"))
    bloq = pd.concat(bl) if bl else pd.Series(dtype=float, name="pts_bloq")

    D = base.set_index(["unit_code", "dia"]).join(seg).join(ev).join(bloq)
    for c in ["km", "h_mov", "km_noche", "n_viajes", "brusco", "exceso", "ev_manipulacion", "ev_desconexion",
              "ev_parado_largo", "ev_bateria_baja", "ev_choque", "pts_bloq"]:
        D[c] = D[c].fillna(0)
    # sin senal != cero km: en dias sin senal los km quedan como desconocidos
    D.loc[~D.con_senal, ["km", "h_mov", "km_noche"]] = float("nan")
    D["bloq"] = (D.pts_bloq > 0).astype(float)
    D.reset_index().to_parquet(OUT, index=False)
    print(f"{OUT.name}: {len(D):,} filas, {D.index.get_level_values(0).nunique()} unidades, "
          f"dias con senal {D.con_senal.mean():.1%}, dias con bloqueo {D.bloq.mean():.2%}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "nov":
        # semana extra 1-8 nov (regla del 30-nov): SOLO para el Entregable 2, archivo aparte
        main(M / "parquet_nov", RAIZ / "data" / "gps_diario_nov.parquet")
    else:
        main()
