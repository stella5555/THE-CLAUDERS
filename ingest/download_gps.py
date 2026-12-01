"""Download raw GPS history for every unit in the Millennium Excel, one week per request.

Resumable: existing files are skipped. Raw responses are stored gzipped under
data_real/gps_raw/<code>/<from_date>.json.gz (gitignored, confidential).

Defaults reproduce the original Sep-Oct download. Extra week (rule change 2026-11-30)::

    python -m ingest.download_gps --start 2026-11-01 --end 2026-11-09 --span-days 8 \
        --template plantilla_predicciones_cuota.csv --out data_real/gps_raw_nov

``--template`` / ``--codes-file`` restrict the units (template client codes are mapped to unit
codes through ``parquet/cuotas.parquet``). ``--end`` is exclusive (Lima midnight).
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import gzip
import json
import os
import pathlib
import sys
import threading
import time

import pandas as pd
import requests
from tqdm import tqdm

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXCEL = ROOT / "data_real" / "millennium-cuotas-y-pagos-1nov.xlsx"
OUT = ROOT / "data_real" / "gps_raw"
LOG = ROOT / "data_real" / "gps_download_log.csv"
BASE = "https://millenniumtracker.com/api/integrations/v1/code/{code}"
START = dt.date(2026, 9, 1)  # API rejects earlier "from" values
END = dt.date(2026, 11, 1)   # exclusive: API token data ends 31 Oct 23:59 Lima
WORKERS = int(os.environ.get("WORKERS", "8"))
MAX_RETRIES = 5
# Server is much faster on short ranges; weekly files are assembled from daily calls.
CHUNK_DAYS = int(os.environ.get("CHUNK_DAYS", "1"))
REQUEST_TIMEOUT = 300
# Fallback for units whose event pagination keeps failing: save events up to the failure.
EVENTS_PARTIAL_OK = os.environ.get("EVENTS_PARTIAL_OK") == "1"

log_lock = threading.Lock()


def api_key() -> str:
    """Read the token from the MILLENNIUM_API_KEY env var or from <repo root>/.env."""
    key = os.environ.get("MILLENNIUM_API_KEY")
    if key:
        return key
    env_file = ROOT / ".env"
    if not env_file.exists():
        sys.exit("Missing MILLENNIUM_API_KEY: copy .env.example to .env and fill it in.")
    env = dict(l.strip().split("=", 1) for l in env_file.read_text().splitlines() if "=" in l)
    return env["MILLENNIUM_API_KEY"]


def week_ranges(start: dt.date | None = None, end: dt.date | None = None, span: int = 7):
    start, end = start or START, end or END
    d = start
    while d < end:
        yield d, min(d + dt.timedelta(days=span), end)
        d += dt.timedelta(days=span)


def log(row: list) -> None:
    with log_lock, open(LOG, "a") as f:
        f.write(",".join(str(x) for x in row) + "\n")


def get_range(session: requests.Session, key: str, code: str, frm: dt.date, to: dt.date):
    """Fetch one [frm, to) range with retries. Returns (payload, bytes) or (None, status)."""
    params = {"from": f"{frm}T00:00:00-05:00", "to": f"{to}T00:00:00-05:00", "limit": 2000}
    for attempt in range(1, MAX_RETRIES + 1):
        t0 = time.time()
        try:
            r = session.get(BASE.format(code=code), params=params,
                            headers={"X-API-Key": key}, timeout=REQUEST_TIMEOUT)
        except requests.RequestException as exc:
            log([code, frm, "error", 0, round(time.time() - t0, 1), type(exc).__name__])
            time.sleep(5 * attempt)
            continue
        if r.status_code == 429:
            time.sleep(int(r.headers.get("Retry-After", 30)))
            continue
        if r.status_code >= 500:
            log([code, frm, r.status_code, len(r.content), round(time.time() - t0, 1), "retry"])
            time.sleep(10 * attempt)
            continue
        if r.status_code != 200:
            log([code, frm, r.status_code, len(r.content), round(time.time() - t0, 1), r.text[:80].replace(",", ";")])
            return None, f"http_{r.status_code}"
        payload = r.json()
        # Events are paginated; fetch remaining pages if any.
        events = payload.get("eventos") or {}
        page = 1
        try:
            while events.get("hasMore"):
                page += 1
                more = session.get(BASE.format(code=code), params={**params, "page": page},
                                   headers={"X-API-Key": key}, timeout=REQUEST_TIMEOUT).json()
                more_ev = more.get("eventos") or {}
                payload["eventos"]["items"].extend(more_ev.get("items") or [])
                events = more_ev
        except (requests.RequestException, ValueError) as exc:
            log([code, frm, "error", 0, round(time.time() - t0, 1), f"events_page_{page}_{type(exc).__name__}"])
            if EVENTS_PARTIAL_OK:
                # Keep the full GPS track and the event pages fetched so far.
                payload["eventos"]["truncated"] = True
                payload["eventos"]["pages_fetched"] = page - 1
                return payload, len(r.content)
            time.sleep(5 * attempt)
            continue
        return payload, len(r.content)
    return None, "failed"


def merge_days(days: list) -> dict:
    """Combine daily payloads into one weekly payload with the same shape.

    historial.items and eventos.items are concatenated; per-day totals are kept
    in historial.stats_by_day because range totals cannot be summed blindly.
    """
    merged = days[0]
    hist = merged.setdefault("historial", {}) or {}
    merged["historial"] = hist
    hist["stats_by_day"] = [hist.get("stats")]
    hist.setdefault("items", [])
    ev = merged.setdefault("eventos", {}) or {}
    merged["eventos"] = ev
    ev.setdefault("items", [])
    for day in days[1:]:
        h = day.get("historial") or {}
        hist["items"].extend(h.get("items") or [])
        hist["stats_by_day"].append(h.get("stats"))
        ev["items"].extend((day.get("eventos") or {}).get("items") or [])
        merged["hasta"] = day.get("hasta", merged.get("hasta"))
    ev["count"] = len(ev["items"])
    merged["chunked_by_day"] = True
    return merged


def fetch(session: requests.Session, key: str, code: str, frm: dt.date, to: dt.date,
          out: pathlib.Path | None = None) -> str:
    path = (out or OUT) / code / f"{frm.isoformat()}.json.gz"
    if path.exists():
        return "skip"
    t0 = time.time()
    if CHUNK_DAYS >= 7:
        payload, info = get_range(session, key, code, frm, to)
        if payload is None:
            return info
        size = info
    else:
        days, size, d = [], 0, frm
        while d < to:
            nxt = min(d + dt.timedelta(days=CHUNK_DAYS), to)
            day_payload, info = get_range(session, key, code, d, nxt)
            if day_payload is None:
                return info
            days.append(day_payload)
            size += info
            d = nxt
        payload = merge_days(days)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    tmp.rename(path)
    log([code, frm, 200, size, round(time.time() - t0, 1), "ok"])
    return "ok"


def units_from_codes(data_dir: pathlib.Path, template: str | None, codes_file: str | None):
    """Unit codes for a client-code template CSV (via cuotas.parquet) or a plain text file."""
    if codes_file:
        return sorted({l.strip() for l in open(codes_file) if l.strip()})
    t = pd.read_csv(template, usecols=["codigo_cliente"])
    cu = pd.read_parquet(data_dir / "parquet" / "cuotas.parquet", columns=["client_code", "unit_code"])
    m = cu.drop_duplicates().set_index("client_code")["unit_code"]
    missing = sorted(set(t["codigo_cliente"]) - set(m.index))
    if missing:
        sys.exit(f"{len(missing)} template clients have no unit code")
    return sorted(m.reindex(t["codigo_cliente"].unique()).dropna().unique())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("limit", nargs="?", type=int, help="only the first N units (smoke test)")
    ap.add_argument("--start", type=dt.date.fromisoformat, default=START)
    ap.add_argument("--end", type=dt.date.fromisoformat, default=END, help="exclusive")
    ap.add_argument("--span-days", type=int, default=7, help="days per output file")
    ap.add_argument("--data-dir", type=pathlib.Path, default=ROOT / "data_real")
    ap.add_argument("--template", help="client-code template CSV; restricts units to its contracts")
    ap.add_argument("--codes-file", help="text file with one unit code per line")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="output folder (default gps_raw)")
    args = ap.parse_args()
    out = args.out or (args.data_dir / "gps_raw")
    if args.template or args.codes_file:
        codes = units_from_codes(args.data_dir, args.template, args.codes_file)
    else:
        df = pd.read_excel(args.data_dir / EXCEL.name, sheet_name="Cuotas y pagos")
        codes = sorted(df["Código de unidad (API)"].dropna().unique())
    if args.limit:
        codes = codes[:args.limit]
    global LOG
    LOG = args.data_dir / ("gps_download_log.csv" if out.name == "gps_raw" else f"{out.name}_download_log.csv")
    weeks = list(week_ranges(args.start, args.end, args.span_days))
    all_jobs = [(c, f, t) for c in codes for f, t in weeks]
    jobs = [j for j in all_jobs if not (out / j[0] / f"{j[1].isoformat()}.json.gz").exists()]
    print(f"units={len(codes)} total={len(all_jobs)} pending={len(jobs)} workers={WORKERS}", flush=True)
    key = api_key()
    session = requests.Session()
    counts = {}
    bar = tqdm(total=len(all_jobs), initial=len(all_jobs) - len(jobs), unit="file", desc="GPS", smoothing=0.05)
    with cf.ThreadPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(fetch, session, key, *j, out) for j in jobs]
        for fut in cf.as_completed(futures):
            res = fut.result()
            counts[res] = counts.get(res, 0) + 1
            bar.update(1)
            bar.set_postfix(counts)
    bar.close()
    print(f"DONE {counts}", flush=True)


if __name__ == "__main__":
    main()
