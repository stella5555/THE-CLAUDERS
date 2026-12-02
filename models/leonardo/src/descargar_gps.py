"""Descarga el GPS por unidad y por DIA, y guarda solo agregados compactos (no el crudo).

Por que: un dia de una unidad pesa 2-5 MB (un punto cada ~5-8 s). El crudo de 498 unidades
x 62 dias seria ~90 GB. Guardamos por hora: km, minutos en movimiento, cobertura de senal,
velocidad, bloqueo, bateria, maniobras bruscas; y los eventos SIN coordenadas ni direccion
(Ley 29733: no reconstruimos rutinas ni domicilios).

- Token: ~/.millennium/token (nunca se imprime ni entra al proyecto).
- Limite compartido 240/min: usamos <= ~100/min con pocos hilos y obedecemos Retry-After.
- Reanudable: un dia ya procesado no se vuelve a pedir.
Uso:
  python descargar_gps.py --unidades 60 --hilos 4      (piloto)
  python descargar_gps.py --hilos 4                     (todas)
"""
import argparse, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import requests

BASE = "https://millenniumtracker.com/api/integrations/v1/code/{code}"
RAIZ = Path(__file__).resolve().parent.parent
OUT = RAIZ / "data" / "gps"
DESDE, HASTA = pd.Timestamp("2026-09-01"), pd.Timestamp("2026-10-31")  # dias inclusive, hora Lima (la API corta el 31 oct 23:59 Lima)
MAX_POR_MIN = 100


def token():
    t = (Path.home() / ".millennium" / "token").read_text().strip()
    if not t:
        sys.exit("Token vacio en ~/.millennium/token")
    return t


class Limitador:
    def __init__(self, por_min):
        self.intervalo, self.lock, self.prox = 60.0 / por_min, threading.Lock(), 0.0

    def esperar(self):
        with self.lock:
            ahora = time.time()
            t = max(ahora, self.prox)
            self.prox = t + self.intervalo
        time.sleep(max(0, t - time.time()))


LIM = Limitador(MAX_POR_MIN)
_local = threading.local()


def sesion():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def pedir(code, dia, tk, page=1):
    p = {"from": f"{dia:%Y-%m-%d}T00:00:00-05:00", "to": f"{dia:%Y-%m-%d}T23:59:59-05:00", "limit": 2000, "page": page}
    for intento in range(6):
        LIM.esperar()
        try:
            r = sesion().get(BASE.format(code=code), params=p, headers={"X-API-Key": tk}, timeout=300)
        except requests.RequestException:
            time.sleep(5 * (intento + 1)); continue
        if r.status_code == 429:
            time.sleep(int(r.headers.get("Retry-After", "15")) + 1); continue
        if r.status_code >= 500:
            time.sleep(5 * (intento + 1)); continue
        return r
    return None


def num(v):
    try:
        return float(str(v).split()[0].replace(",", "."))
    except Exception:
        return np.nan


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def resumir(code, dia, j):
    """JSON de un dia -> (agregados por hora, tramos, eventos), sin coordenadas."""
    pos = [p for it in j.get("historial", {}).get("items", []) for p in (it.get("positions") or [])]
    horas = pd.DataFrame()
    if pos:
        df = pd.DataFrame({
            "t": pd.to_datetime([p.get("t") for p in pos], errors="coerce"),
            "s": [num(p.get("s")) for p in pos],
            "lat": [p.get("lat") for p in pos], "lng": [p.get("lng") for p in pos],
            "ign": [(p.get("sensores") or {}).get("Encendido") == "ON" for p in pos],
            "mov": [(p.get("sensores") or {}).get("Movimiento") == "ON" for p in pos],
            "gnss": [(p.get("sensores") or {}).get("GNSS / GPS") == "Con ubicación" for p in pos],
            "bloq": [(p.get("sensores") or {}).get("Bloqueo") == "ON" for p in pos],
            "bat": [num((p.get("sensores") or {}).get("Batería Ext")) for p in pos],
            "odo": [num((p.get("sensores") or {}).get("Odómetro Total")) for p in pos],
            "brusco": [any(k in (p.get("sensores") or {}) for k in ("Aceleracion Brusca", "Frenado brusco", "Giro brusco")) for p in pos],
        }).dropna(subset=["t"]).sort_values("t").drop_duplicates("t")
        dt = df.t.diff().dt.total_seconds().fillna(0).clip(0, 120)  # huecos > 2 min no cuentan como tiempo
        dist = haversine(df.lat.shift(), df.lng.shift(), df.lat, df.lng).fillna(0)
        dist = np.where((df.gnss & df.gnss.shift(fill_value=False)) & (dist < 2), dist, 0)  # sin saltos GPS
        df["km"] = dist
        df["seg_mov"] = np.where(df.s > 3, dt, 0)
        df["seg_ign"] = np.where(df.ign, dt, 0)
        df["seg_cob"] = dt
        df["hora"] = df.t.dt.floor("h")
        g = df.groupby("hora")
        horas = pd.DataFrame({
            "n_pts": g.size(), "km": g.km.sum(), "seg_mov": g.seg_mov.sum(), "seg_ign": g.seg_ign.sum(),
            "seg_cob": g.seg_cob.sum(), "vmax": g.s.max(), "vmed_mov": g.s.apply(lambda x: x[x > 3].mean()),
            "frac_gnss": g.gnss.mean(), "bloq": g.bloq.max(), "bat_min": g.bat.min(), "odo_max": g.odo.max(),
            "n_brusco": g.brusco.sum(), "n_exceso": g.s.apply(lambda x: (x > 90).sum()),
        }).reset_index()
        horas.insert(0, "code", code)
    tramos = pd.DataFrame([{
        "code": code, "status": it.get("status"), "inicio": (it.get("start") or {}).get("time"),
        "fin": (it.get("end") or {}).get("time"),
        **{s.get("key"): s.get("value") for s in (it.get("stats") or []) if isinstance(s, dict)},
    } for it in j.get("historial", {}).get("items", [])])
    ev = pd.DataFrame([{
        "code": code, "type": e.get("type"), "message": e.get("message"), "time": e.get("time"),
        "speed": e.get("speed"), "duration_seconds": e.get("duration_seconds"),
    } for e in j.get("eventos", {}).get("items", [])])
    stats = {s.get("key"): s.get("value") for s in (j.get("historial", {}).get("stats") or []) if isinstance(s, dict)}
    dia_row = pd.DataFrame([{"code": code, "dia": dia, "n_pts": len(pos), **stats}])
    return horas, tramos, ev, dia_row


def procesar_dia(code, dia, tk):
    d = OUT / code
    marca = d / f"{dia:%Y%m%d}.ok"
    if marca.exists():
        return "ya"
    r = pedir(code, dia, tk)
    if r is None or r.status_code != 200:
        return f"error {getattr(r, 'status_code', 'red')} {getattr(r, 'text', '')[:120]}"
    j = r.json()
    page, ev = 1, j.get("eventos", {})
    while ev.get("hasMore"):
        page += 1
        r2 = pedir(code, dia, tk, page)
        ev = r2.json().get("eventos", {}) if r2 is not None and r2.status_code == 200 else {}
        j["eventos"]["items"].extend(ev.get("items", []))
    horas, tramos, eventos, dia_row = resumir(code, dia, j)
    d.mkdir(parents=True, exist_ok=True)
    for nombre, df in (("horas", horas), ("tramos", tramos), ("eventos", eventos), ("dias", dia_row)):
        if len(df):
            df.to_parquet(d / f"{dia:%Y%m%d}_{nombre}.parquet", index=False)
    marca.write_text("ok")
    return "nuevo"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unidades", type=int, default=0, help="solo las primeras N (piloto)")
    ap.add_argument("--hilos", type=int, default=4)
    a = ap.parse_args()
    tk = token()
    ex = pd.read_excel(RAIZ / "millennium-cuotas-y-pagos-1nov.xlsx", sheet_name="Cuotas y pagos")
    codes = ex.iloc[:, 1].drop_duplicates()
    codes = codes.sample(frac=1, random_state=7).tolist()  # orden aleatorio fijo -> piloto representativo
    if a.unidades:
        codes = codes[: a.unidades]
    dias = pd.date_range(DESDE, HASTA, freq="D")
    tareas = [(c, d) for c in codes for d in dias]
    t0, hechos, errores = time.time(), 0, 0
    print(f"{len(codes)} unidades x {len(dias)} dias = {len(tareas)} peticiones (max {MAX_POR_MIN}/min, {a.hilos} hilos)", flush=True)
    with ThreadPoolExecutor(a.hilos) as pool:
        futs = {pool.submit(procesar_dia, c, d, tk): (c, d) for c, d in tareas}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                res = f.result()
            except Exception as e:
                res = f"error {e}"
            if res.startswith("error"):
                errores += 1
                print("  ", futs[f][0], f"{futs[f][1]:%m-%d}", res, flush=True)
            hechos += 1
            if i % 100 == 0:
                el = time.time() - t0
                print(f"{i}/{len(tareas)}  {el/60:.1f} min  ~{el/i*(len(tareas)-i)/60:.0f} min restantes  errores={errores}", flush=True)
    print(f"Listo: {hechos} dias, {errores} errores, {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
