#!/usr/bin/env python
"""Convert the raw Millennium GPS JSON dumps and the Excel into compact Parquet tables.

Inputs (all under ``data_real/``):
  gps_raw/<unit_code>/<week_start>.json.gz   one file per unit and week (Lima local weeks)
  millennium-cuotas-y-pagos-1nov.xlsx        sheets: Cuotas y pagos / Diccionario / Definiciones

Outputs (``data_real/parquet/``):
  positions/positions-NN.parquet   one row per GPS point, typed sensor columns
  segments.parquet                 drive / stop / event segments with parsed stats
  events.parquet                   platform events (alerts)
  range_stats.parquet              range totals per unit-week (or per unit-day when chunked)
  coverage.parquet                 one row per unit per Lima calendar day (explicit "no signal")
  cuotas.parquet                   the "Cuotas y pagos" sheet, snake_case English columns
  diccionario.csv, definiciones.csv, cuotas_column_mapping.csv
  build_report.json                row counts, dedupe counts, anomalies seen while parsing

Memory model: units are processed in a multiprocessing pool, one unit (9 weekly files) at a
time. Each worker writes small per-unit parts into ``parquet/_work``; a second pass combines
them (positions into a few shards, everything else into single files). The raw JSON is never
modified.

Usage:
  uv run ingest/build_parquet.py                        # full build, 12 workers
  uv run ingest/build_parquet.py --units AAAAAA0000     # only some units (smoke test)
  uv run ingest/build_parquet.py --phase combine        # re-run only the combine pass
  uv run ingest/build_parquet.py --phase cuotas         # only the Excel tables
  uv run ingest/build_parquet.py --phase verify         # print the verification report

Extra GPS week (rule change 2026-11-30), same schemas, separate folder (``cuotas`` is skipped):
  uv run ingest/build_parquet.py --raw data_real/gps_raw_nov --out data_real/parquet_nov \
      --date-min 2026-11-01 --date-max 2026-11-08
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import gc
import gzip
import json
import math
import multiprocessing as mp
import shutil
import sys
import time
import traceback
from collections import Counter
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data_real"
RAW = DATA / "gps_raw"
EXCEL = DATA / "millennium-cuotas-y-pagos-1nov.xlsx"
OUT = DATA / "parquet"
WORK = OUT / "_work"

# Lima is UTC-5 all year (no DST), so naive local time == UTC - 5h.
LIMA_OFFSET = np.timedelta64(5, "h")
DATE_MIN = dt.date(2026, 9, 1)
DATE_MAX = dt.date(2026, 10, 31)  # API window ends 2026-10-31 23:59 Lima
ALL_DAYS = pd.date_range(DATE_MIN, DATE_MAX, freq="D")


def configure(raw: Path | None = None, out: Path | None = None, date_min=None, date_max=None) -> None:
    """Override input/output folders and the day grid. Also exported through environment
    variables so that spawned worker processes (which re-import this module) agree."""
    global RAW, OUT, WORK, DATE_MIN, DATE_MAX, ALL_DAYS
    if raw is not None:
        RAW = Path(raw).resolve()
        os.environ["BUILD_RAW"] = str(RAW)
    if out is not None:
        OUT = Path(out).resolve()
        WORK = OUT / "_work"
        os.environ["BUILD_OUT"] = str(OUT)
    if date_min is not None:
        DATE_MIN = dt.date.fromisoformat(str(date_min))
        os.environ["BUILD_DATE_MIN"] = DATE_MIN.isoformat()
    if date_max is not None:
        DATE_MAX = dt.date.fromisoformat(str(date_max))
        os.environ["BUILD_DATE_MAX"] = DATE_MAX.isoformat()
    ALL_DAYS = pd.date_range(DATE_MIN, DATE_MAX, freq="D")


configure(os.environ.get("BUILD_RAW"), os.environ.get("BUILD_OUT"),
          os.environ.get("BUILD_DATE_MIN"), os.environ.get("BUILD_DATE_MAX"))

# (unit_code, week_start) -> Lima dates whose events were truncated by the download
# (event pagination failed). The per-day merge in download_gps.py drops the "truncated"
# flag of every day except the first. Unit codes are not versioned in the repo: list the
# known gaps in the optional, git-ignored file data_real/known_truncated_event_days.json:
#   {"<UNIT_CODE>|2026-10-20": ["2026-10-23", "2026-10-24"]}
def _load_known_truncated() -> dict:
    path = DATA / "known_truncated_event_days.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for key, days in raw.items():
        unit, week = key.split("|", 1)
        out[(unit, week)] = {dt.date.fromisoformat(d) for d in days}
    return out


KNOWN_TRUNCATED_EVENT_DAYS = _load_known_truncated()

ZSTD_TMP = 1  # temp parts: fast
ZSTD_FINAL = 9

# ----------------------------------------------------------------------------------------
# Schemas
# ----------------------------------------------------------------------------------------

POS_SCHEMA = pa.schema(
    [
        ("unit_code", pa.string()),
        ("point_id", pa.int64()),
        ("ts_local", pa.timestamp("ms")),
        ("speed_kmh", pa.float32()),
        ("course_color", pa.string()),
        ("lat", pa.float64()),
        ("lng", pa.float64()),
        ("week_start", pa.date32()),
        ("seg_index", pa.int32()),
        ("seg_status", pa.string()),
        ("ignition", pa.bool_()),
        ("movement", pa.bool_()),
        ("satellites", pa.int16()),
        ("ext_battery_v", pa.float32()),
        ("int_battery_v", pa.float32()),
        ("signal_pct", pa.int16()),
        ("operator", pa.string()),
        ("engine_hours", pa.float32()),
        ("odometer_km", pa.float64()),
        ("gnss_valid", pa.bool_()),
        ("gps_cpu_active", pa.bool_()),
        ("lock", pa.bool_()),
        ("harsh_accel", pa.bool_()),
        ("harsh_brake", pa.bool_()),
        ("harsh_turn", pa.bool_()),
        ("sensors_extra_json", pa.string()),
    ]
)

SEG_SCHEMA = pa.schema(
    [
        ("unit_code", pa.string()),
        ("week_start", pa.date32()),
        ("seg_index", pa.int32()),
        ("status", pa.string()),
        ("title", pa.string()),
        ("start_ts", pa.timestamp("ms")),
        ("end_ts", pa.timestamp("ms")),
        ("start_lat", pa.float64()),
        ("start_lng", pa.float64()),
        ("end_lat", pa.float64()),
        ("end_lng", pa.float64()),
        ("distance_km", pa.float32()),
        ("duration_s", pa.int64()),
        ("max_speed_kmh", pa.float32()),
        ("speed_kmh", pa.float32()),
        ("altitude_m", pa.float32()),
        ("n_positions", pa.int32()),
        ("stats_extra_json", pa.string()),
    ]
)

EVT_SCHEMA = pa.schema(
    [
        ("unit_code", pa.string()),
        ("event_id", pa.int64()),
        ("week_start", pa.date32()),
        ("type", pa.string()),
        ("type_title", pa.string()),
        ("message", pa.string()),
        ("time_utc", pa.timestamp("ms")),
        ("time_local", pa.timestamp("ms")),
        ("alert_id", pa.int32()),
        ("latitude", pa.float64()),
        ("longitude", pa.float64()),
        ("speed", pa.float32()),
        ("address", pa.string()),
        ("duration_seconds", pa.int64()),
        ("additional", pa.string()),
        ("events_truncated", pa.bool_()),
    ]
)

RANGE_SCHEMA = pa.schema(
    [
        ("unit_code", pa.string()),
        ("week_start", pa.date32()),
        ("day", pa.date32()),
        ("chunked_by_day", pa.bool_()),
        ("distance_km", pa.float32()),
        ("drive_duration_s", pa.int64()),
        ("stop_duration_s", pa.int64()),
        ("max_speed_kmh", pa.float32()),
        ("stats_raw_json", pa.string()),
    ]
)

COV_SCHEMA = pa.schema(
    [
        ("unit_code", pa.string()),
        ("date", pa.date32()),
        ("n_points", pa.int32()),
        ("n_points_gnss_valid", pa.int32()),
        ("has_signal", pa.bool_()),
        ("first_ts", pa.timestamp("ms")),
        ("last_ts", pa.timestamp("ms")),
        ("events_truncated", pa.bool_()),
    ]
)

# Columns dropped from the final table when they hold no value at all.
OPTIONAL_COLS = {
    "positions": ["sensors_extra_json"],
    "segments": ["stats_extra_json"],
    "events": ["address"],
}

# Column encodings for the final positions shards (sorted by unit, then time).
POS_DELTA_COLS = ["point_id", "ts_local", "seg_index", "week_start"]
POS_BSS_COLS = ["lat", "lng", "odometer_km"]
POS_DICT_COLS = [
    "unit_code",
    "speed_kmh",
    "course_color",
    "seg_status",
    "satellites",
    "ext_battery_v",
    "int_battery_v",
    "signal_pct",
    "operator",
    "engine_hours",
]

# ----------------------------------------------------------------------------------------
# Sensor / stat parsing
# ----------------------------------------------------------------------------------------

KNOWN_SENSORS = frozenset(
    [
        "Encendido",
        "Movimiento",
        "Satelites",
        "Batería Ext",
        "Batería Int",
        "Potencia Señal",
        "Operador",
        "Horas de motor",
        "Odómetro Total",
        "GPS / CPU",
        "GNSS / GPS",
        "Bloqueo",
        "Aceleracion Brusca",
        "Frenado brusco",
        "Giro brusco",
    ]
)

ONOFF = {"ON": True, "OFF": False}
GNSS = {"Con ubicación": True, "Sin ubicación": False}
GPSCPU = {"Activo": True}  # any other value is kept raw in sensors_extra_json


def _conv_volts(v: str) -> float:
    num, unit = v.split()
    if unit != "v":
        raise ValueError(unit)
    return float(num)


def _conv_pct(v: str) -> int:
    num, unit = v.split()
    if unit != "%":
        raise ValueError(unit)
    return int(float(num))


def _conv_hours(v: str) -> float:
    num, unit = v.split()
    if unit != "hrs":
        raise ValueError(unit)
    return float(num)


def _conv_km(v: str) -> float:
    num, unit = v.split()
    if unit.lower() != "km":
        raise ValueError(unit)
    return float(num)


def _conv_int(v: str) -> int:
    return int(float(v))


def _cached(cache: dict, conv, v):
    """Memoised conversion; returns (value, ok). None input -> (None, True)."""
    if v is None:
        return None, True
    try:
        return cache[v]
    except KeyError:
        pass
    try:
        res = (conv(v), True)
    except (ValueError, TypeError, AttributeError):
        res = (None, False)
    if len(cache) < 100_000:
        cache[v] = res
    return res


_C_VOLT_EXT: dict = {}
_C_VOLT_INT: dict = {}
_C_PCT: dict = {}
_C_HRS: dict = {}
_C_KM: dict = {}
_C_SAT: dict = {}
_C_SPEED: dict = {}


def _dur_to_s(v: str) -> int:
    """'HH:MM:SS' (hours may exceed 24) -> seconds."""
    parts = v.split(":")
    if len(parts) != 3:
        raise ValueError(v)
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])


def _num_unit(unit: str):
    def conv(v: str) -> float:
        num, u = v.split()
        if u.lower() != unit:
            raise ValueError(u)
        return float(num)

    return conv


# stat key -> (output column, converter) ; the same key can mean different columns for the
# range-level stats (drive_duration etc.), those use RANGE_STAT_MAP.
SEG_STAT_MAP = {
    "distance": ("distance_km", _num_unit("km")),
    "duration": ("duration_s", _dur_to_s),
    "speed_max": ("max_speed_kmh", _num_unit("kph")),
    "speed": ("speed_kmh", _num_unit("kph")),
    "altitude": ("altitude_m", _num_unit("m")),
}
RANGE_STAT_MAP = {
    "distance": ("distance_km", _num_unit("km")),
    "drive_duration": ("drive_duration_s", _dur_to_s),
    "stop_duration": ("stop_duration_s", _dur_to_s),
    "speed_max": ("max_speed_kmh", _num_unit("kph")),
}


def parse_stats(stats, mapping: dict) -> tuple[dict, dict]:
    """Return (parsed columns, unparsed raw extras) for a [{key,title,value}] list."""
    parsed: dict = {}
    extra: dict = {}
    for s in stats or []:
        key, val = s.get("key"), s.get("value")
        spec = mapping.get(key)
        if spec is None:
            extra[str(key)] = val
            continue
        col, conv = spec
        try:
            parsed[col] = conv(val)
        except (ValueError, TypeError, AttributeError):
            extra[str(key)] = val
    return parsed, extra


def j(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def formatted_to_local(t: dict | None) -> np.datetime64 | None:
    """Segment time dict -> Lima-local naive datetime64[ms].

    The API's epoch ``timestamp`` is NOT usable: it equals local time + 10 h (verified against
    ``positions[].t``), so the ``formatted`` string ("dd-mm-YYYY HH:MM:SS", Lima local) is parsed.
    """
    f = (t or {}).get("formatted")
    if not f:
        return None
    try:
        return np.datetime64(f"{f[6:10]}-{f[3:5]}-{f[0:2]}T{f[11:19]}", "ms")
    except ValueError:
        return None


# ----------------------------------------------------------------------------------------
# Per-file extraction
# ----------------------------------------------------------------------------------------


def _int_ids(ids: list, bad: Counter) -> pa.Array:
    """String ids -> int64; an empty/missing id becomes null (seen once in the raw data)."""
    try:
        return pa.array(np.array(ids, dtype="int64"))
    except ValueError:
        out = []
        for i in ids:
            if i in ("", None):
                bad["positions_null_id"] += 1
                out.append(None)
            else:
                out.append(int(i))
        return pa.array(out, pa.int64())


def extract_positions(unit: str, week: str, items: list, bad: Counter) -> pa.Table | None:
    ids, ts, spd, course, lat, lng = [], [], [], [], [], []
    seg_idx: list[int] = []
    seg_st: list[str] = []
    ign, mov, sat, bext, bint, sig, op = [], [], [], [], [], [], []
    eh, odo, gnss, gcpu, lock, ha, hb, ht, extra = [], [], [], [], [], [], [], [], []
    ts_append, ids_append = ts.append, ids.append

    for si, it in enumerate(items):
        pos = it.get("positions")
        if not pos:
            continue
        n = len(pos)
        seg_idx.extend(repeat(si, n))
        seg_st.extend(repeat(it.get("status"), n))
        for p in pos:
            ids_append(p["id"])
            ts_append(p["t"])
            sv = p.get("s")
            r, ok = _cached(_C_SPEED, float, sv)
            if not ok:
                bad["speed"] += 1
            spd.append(r)
            course.append(p.get("c"))
            lat.append(p.get("lat"))
            lng.append(p.get("lng"))
            sn = p.get("sensores") or {}
            g = sn.get
            ex = None

            v = g("Encendido")
            r = ONOFF.get(v)
            if r is None and v is not None:
                (ex := ex or {})["Encendido"] = v
            ign.append(r)
            v = g("Movimiento")
            r = ONOFF.get(v)
            if r is None and v is not None:
                (ex := ex or {})["Movimiento"] = v
            mov.append(r)
            v = g("Satelites")
            r, ok = _cached(_C_SAT, _conv_int, v)
            if not ok:
                (ex := ex or {})["Satelites"] = v
            sat.append(r)
            v = g("Batería Ext")
            r, ok = _cached(_C_VOLT_EXT, _conv_volts, v)
            if not ok:
                (ex := ex or {})["Batería Ext"] = v
            bext.append(r)
            v = g("Batería Int")
            r, ok = _cached(_C_VOLT_INT, _conv_volts, v)
            if not ok:
                (ex := ex or {})["Batería Int"] = v
            bint.append(r)
            v = g("Potencia Señal")
            r, ok = _cached(_C_PCT, _conv_pct, v)
            if not ok:
                (ex := ex or {})["Potencia Señal"] = v
            sig.append(r)
            op.append(g("Operador"))
            v = g("Horas de motor")
            r, ok = _cached(_C_HRS, _conv_hours, v)
            if not ok:
                (ex := ex or {})["Horas de motor"] = v
            eh.append(r)
            v = g("Odómetro Total")
            r, ok = _cached(_C_KM, _conv_km, v)
            if not ok:
                (ex := ex or {})["Odómetro Total"] = v
            odo.append(r)
            v = g("GNSS / GPS")
            r = GNSS.get(v)
            if r is None and v is not None:
                (ex := ex or {})["GNSS / GPS"] = v
            gnss.append(r)
            v = g("GPS / CPU")
            r = GPSCPU.get(v)
            if r is None and v is not None:
                (ex := ex or {})["GPS / CPU"] = v
            gcpu.append(r)
            v = g("Bloqueo")
            r = ONOFF.get(v)
            if r is None and v is not None:
                (ex := ex or {})["Bloqueo"] = v
            lock.append(r)
            # Harsh-driving flags only appear (as "ON") on the point where they fire.
            # Absent means "no flag", so they are False rather than null.
            v = g("Aceleracion Brusca")
            ha.append(v == "ON")
            if v is not None and v != "ON":
                (ex := ex or {})["Aceleracion Brusca"] = v
            v = g("Frenado brusco")
            hb.append(v == "ON")
            if v is not None and v != "ON":
                (ex := ex or {})["Frenado brusco"] = v
            v = g("Giro brusco")
            ht.append(v == "ON")
            if v is not None and v != "ON":
                (ex := ex or {})["Giro brusco"] = v
            unknown = sn.keys() - KNOWN_SENSORS
            if unknown:
                ex = ex or {}
                for k in unknown:
                    ex[k] = sn[k]
            extra.append(j(ex) if ex else None)

    n = len(ids)
    if n == 0:
        return None
    ws = np.datetime64(week, "D")
    cols = {
        "unit_code": pa.array(np.full(n, unit, dtype=object), pa.string()),
        "point_id": _int_ids(ids, bad),
        "ts_local": pa.array(np.array(ts, dtype="datetime64[ms]")),
        "speed_kmh": pa.array(spd, pa.float32()),
        "course_color": pa.array(course, pa.string()),
        "lat": pa.array(lat, pa.float64()),
        "lng": pa.array(lng, pa.float64()),
        "week_start": pa.array(np.full(n, ws), pa.date32()),
        "seg_index": pa.array(seg_idx, pa.int32()),
        "seg_status": pa.array(seg_st, pa.string()),
        "ignition": pa.array(ign, pa.bool_()),
        "movement": pa.array(mov, pa.bool_()),
        "satellites": pa.array(sat, pa.int16()),
        "ext_battery_v": pa.array(bext, pa.float32()),
        "int_battery_v": pa.array(bint, pa.float32()),
        "signal_pct": pa.array(sig, pa.int16()),
        "operator": pa.array(op, pa.string()),
        "engine_hours": pa.array(eh, pa.float32()),
        "odometer_km": pa.array(odo, pa.float64()),
        "gnss_valid": pa.array(gnss, pa.bool_()),
        "gps_cpu_active": pa.array(gcpu, pa.bool_()),
        "lock": pa.array(lock, pa.bool_()),
        "harsh_accel": pa.array(ha, pa.bool_()),
        "harsh_brake": pa.array(hb, pa.bool_()),
        "harsh_turn": pa.array(ht, pa.bool_()),
        "sensors_extra_json": pa.array(extra, pa.string()),
    }
    return pa.table(cols, schema=POS_SCHEMA)


def extract_segments(unit: str, week: str, items: list, bad: Counter, chunked: bool) -> pa.Table | None:
    rows = {name: [] for name in SEG_SCHEMA.names}
    for si, it in enumerate(items):
        st, en = it.get("start") or {}, it.get("end") or {}
        stc, enc = st.get("coordinates") or {}, en.get("coordinates") or {}
        parsed, extra = parse_stats(it.get("stats"), SEG_STAT_MAP)
        if extra:
            bad["segment_stats_unparsed"] += 1
        rows["unit_code"].append(unit)
        rows["week_start"].append(np.datetime64(week, "D"))
        rows["seg_index"].append(si)
        rows["status"].append(it.get("status"))
        rows["title"].append(it.get("title"))
        rows["start_ts"].append(formatted_to_local(st.get("time")))
        rows["end_ts"].append(formatted_to_local(en.get("time")))
        rows["start_lat"].append(stc.get("lat"))
        rows["start_lng"].append(stc.get("lng"))
        rows["end_lat"].append(enc.get("lat"))
        rows["end_lng"].append(enc.get("lng"))
        for col in ("distance_km", "duration_s", "max_speed_kmh", "speed_kmh", "altitude_m"):
            rows[col].append(parsed.get(col))
        rows["n_positions"].append(len(it.get("positions") or []))
        rows["stats_extra_json"].append(j(extra) if extra else None)
    if not rows["seg_index"]:
        return None
    arrays = []
    for field in SEG_SCHEMA:
        vals = rows[field.name]
        if field.type == pa.date32():
            arr = pa.array(np.array(vals, dtype="datetime64[D]"), pa.date32())
        elif field.type == pa.timestamp("ms"):
            nat = np.datetime64("NaT", "ms")
            npv = np.array([v if v is not None else nat for v in vals], dtype="datetime64[ms]")
            arr = pa.array(npv, pa.timestamp("ms"), mask=np.isnat(npv))
        else:
            arr = pa.array(vals, field.type)
        arrays.append(arr)
    table = pa.Table.from_arrays(arrays, schema=SEG_SCHEMA)
    # Exact duplicate segments (same status/title/times/coords/n_positions) appear at the
    # overlap between per-day chunks, so they are dropped (first kept) in chunked files only.
    # In plain weekly files identical rows may be genuine repeated device events: kept, counted.
    key = [c for c in SEG_SCHEMA.names if c not in ("seg_index", "stats_extra_json")]
    kdf = table.select(key).to_pandas()
    keep = ~kdf.duplicated(keep="first").to_numpy()
    if not keep.all():
        if chunked:
            bad["segments_dupes_dropped_chunked"] += int((~keep).sum())
            table = table.filter(pa.array(keep))
        else:
            bad["segments_exact_dupes_kept_plain"] += int((~keep).sum())
    return table


def extract_events(unit: str, week: str, ev_block: dict, bad: Counter) -> pa.Table | None:
    items = ev_block.get("items") or []
    if not items:
        return None
    file_trunc = bool(ev_block.get("truncated"))
    known_days = KNOWN_TRUNCATED_EVENT_DAYS.get((unit, week), set())
    ids, typ, ttl, msg, tutc, alert, lat, lng, spd, addr, dur, add = ([] for _ in range(12))
    for e in items:
        ids.append(e["id"])
        typ.append(e.get("type"))
        ttl.append(e.get("type_title"))
        msg.append(e.get("message"))
        tutc.append(e.get("time"))
        alert.append(e.get("alert_id"))
        lat.append(e.get("latitude"))
        lng.append(e.get("longitude"))
        spd.append(e.get("speed"))
        addr.append(e.get("address"))
        dur.append(e.get("duration_seconds"))
        a = e.get("additional")
        add.append(j(a) if a else None)
    n = len(ids)
    time_utc = np.array(tutc, dtype="datetime64[ms]")
    time_local = time_utc - LIMA_OFFSET
    trunc = np.full(n, file_trunc)
    if known_days:
        local_day = time_local.astype("datetime64[D]")
        for d in known_days:
            trunc |= local_day == np.datetime64(d, "D")
    return pa.table(
        {
            "unit_code": pa.array(np.full(n, unit, dtype=object), pa.string()),
            "event_id": pa.array(np.array(ids, dtype="int64")),
            "week_start": pa.array(np.full(n, np.datetime64(week, "D")), pa.date32()),
            "type": pa.array(typ, pa.string()),
            "type_title": pa.array(ttl, pa.string()),
            "message": pa.array(msg, pa.string()),
            "time_utc": pa.array(time_utc),
            "time_local": pa.array(time_local),
            "alert_id": pa.array(alert, pa.int32()),
            "latitude": pa.array(lat, pa.float64()),
            "longitude": pa.array(lng, pa.float64()),
            "speed": pa.array(spd, pa.float32()),
            "address": pa.array(addr, pa.string()),
            "duration_seconds": pa.array(dur, pa.int64()),
            "additional": pa.array(add, pa.string()),
            "events_truncated": pa.array(trunc, pa.bool_()),
        },
        schema=EVT_SCHEMA,
    )


def extract_range_stats(unit: str, week: str, d: dict, bad: Counter) -> pa.Table | None:
    hist = d.get("historial") or {}
    chunked = bool(d.get("chunked_by_day"))
    week_d = dt.date.fromisoformat(week)
    entries: list[tuple[dt.date | None, list | None]] = []
    if chunked:
        # historial.stats of a chunked file is only day 0 (see download_gps.merge_days),
        # so only the per-day list is exported.
        for i, st in enumerate(hist.get("stats_by_day") or []):
            entries.append((week_d + dt.timedelta(days=i), st))
    else:
        entries.append((None, hist.get("stats")))
    rows = []
    for day, st in entries:
        if st is None:
            bad["range_stats_missing"] += 1
            continue
        parsed, extra = parse_stats(st, RANGE_STAT_MAP)
        if extra:
            bad["range_stats_unparsed"] += 1
        rows.append(
            {
                "unit_code": unit,
                "week_start": week_d,
                "day": day,
                "chunked_by_day": chunked,
                "distance_km": parsed.get("distance_km"),
                "drive_duration_s": parsed.get("drive_duration_s"),
                "stop_duration_s": parsed.get("stop_duration_s"),
                "max_speed_kmh": parsed.get("max_speed_kmh"),
                "stats_raw_json": j(st),
            }
        )
    if not rows:
        return None
    return pa.Table.from_pylist(rows, schema=RANGE_SCHEMA)


# ----------------------------------------------------------------------------------------
# Per-unit worker
# ----------------------------------------------------------------------------------------


def _concat(tables: list[pa.Table], schema: pa.Schema) -> pa.Table:
    tables = [t for t in tables if t is not None and t.num_rows]
    if not tables:
        return schema.empty_table()
    return pa.concat_tables(tables)


def _write_tmp(table: pa.Table, kind: str, unit: str) -> None:
    d = WORK / kind
    d.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, d / f"{unit}.parquet", compression="zstd", compression_level=ZSTD_TMP)


def build_coverage(unit: str, pos: pa.Table, trunc_days: set[dt.date]) -> pa.Table:
    if pos.num_rows:
        df = pd.DataFrame(
            {
                "ts": pos["ts_local"].to_numpy(),
                "fix": pos["gnss_valid"].fill_null(False).to_numpy(zero_copy_only=False),
            }
        )
        df["date"] = df["ts"].dt.normalize()
        g = df.groupby("date").agg(
            n_points=("ts", "size"),
            n_points_gnss_valid=("fix", "sum"),
            first_ts=("ts", "min"),
            last_ts=("ts", "max"),
        )
    else:
        g = pd.DataFrame(columns=["n_points", "n_points_gnss_valid", "first_ts", "last_ts"])
    g = g.reindex(ALL_DAYS)
    g["n_points"] = g["n_points"].fillna(0).astype("int32")
    g["n_points_gnss_valid"] = g["n_points_gnss_valid"].fillna(0).astype("int32")
    out = pd.DataFrame(
        {
            "unit_code": unit,
            "date": g.index,
            "n_points": g["n_points"].to_numpy(),
            "n_points_gnss_valid": g["n_points_gnss_valid"].to_numpy(),
            "has_signal": (g["n_points"] > 0).to_numpy(),
            "first_ts": g["first_ts"].to_numpy(),
            "last_ts": g["last_ts"].to_numpy(),
            "events_truncated": [d.date() in trunc_days for d in g.index],
        }
    )
    out["first_ts"] = out["first_ts"].astype("datetime64[ms]")
    out["last_ts"] = out["last_ts"].astype("datetime64[ms]")
    return pa.Table.from_pandas(out, schema=COV_SCHEMA, preserve_index=False)


def process_unit(unit: str) -> dict:
    t0 = time.time()
    stats: dict = {"unit": unit, "errors": [], "bad": Counter(), "sensor_extra": 0}
    pos_t, seg_t, evt_t, rng_t = [], [], [], []
    files = sorted((RAW / unit).glob("*.json.gz"))
    stats["files"] = len(files)
    stats["chunked_files"] = 0
    stats["event_files_truncated_flag"] = []
    stats["events_pages_fetched_keys"] = 0
    bad = stats["bad"]
    for f in files:
        week = f.name[: -len(".json.gz")]
        try:
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                d = json.load(fh)
            if not d.get("ok", True) or d.get("code") not in (None, unit):
                stats["errors"].append(f"{f.name}: ok={d.get('ok')} code={d.get('code')}")
            hist = d.get("historial") or {}
            items = hist.get("items") or []
            ev_block = d.get("eventos") or {}
            if d.get("chunked_by_day"):
                stats["chunked_files"] += 1
            if ev_block.get("truncated"):
                stats["event_files_truncated_flag"].append(week)
            if "pages_fetched" in ev_block:
                stats["events_pages_fetched_keys"] += 1
            for k in d.keys():
                bad[f"top_key:{k}"] += 1
            pos_t.append(extract_positions(unit, week, items, bad))
            seg_t.append(extract_segments(unit, week, items, bad, bool(d.get("chunked_by_day"))))
            evt_t.append(extract_events(unit, week, ev_block, bad))
            rng_t.append(extract_range_stats(unit, week, d, bad))
            del d, hist, items, ev_block
        except Exception as exc:  # corrupt/truncated file: record and continue
            stats["errors"].append(f"{f.name}: {type(exc).__name__}: {exc}")
            stats["traceback"] = traceback.format_exc()[-600:]
        gc.collect()

    # --- positions: dedupe on point_id, sort by time -------------------------------------
    pos = _concat(pos_t, POS_SCHEMA)
    del pos_t
    stats["positions_raw"] = pos.num_rows
    if pos.num_rows:
        # Rows with a null point_id (empty id in the source) cannot be deduped and are kept.
        null_mask = pc.is_null(pos["point_id"]).to_numpy(zero_copy_only=False)
        valid_idx = np.flatnonzero(~null_mask)
        ids = pos["point_id"].take(pa.array(valid_idx)).to_numpy()
        _, first = np.unique(ids, return_index=True)
        keep_idx = np.sort(np.concatenate([valid_idx[first], np.flatnonzero(null_mask)]))
        n_dupes = pos.num_rows - len(keep_idx)
        stats["positions_dupes_dropped"] = n_dupes
        stats["positions_conflicting_dupes"] = 0
        if n_dupes:
            # Duplicate ids whose content differs (not exact duplicates) -> reported.
            uniq, counts = np.unique(ids, return_counts=True)
            dup_mask = np.zeros(pos.num_rows, dtype=bool)
            dup_mask[valid_idx[np.isin(ids, uniq[counts > 1])]] = True
            sub = pos.select(["point_id", "ts_local", "lat", "lng", "speed_kmh"]).filter(
                pa.array(dup_mask)
            )
            sdf = sub.to_pandas()
            n_full = len(sdf.drop_duplicates())
            n_ids = sdf["point_id"].nunique()
            stats["positions_conflicting_dupes"] = int(n_full - n_ids)
        pos = pos.take(pa.array(keep_idx))
        order = pc.sort_indices(pos, sort_keys=[("ts_local", "ascending"), ("point_id", "ascending")])
        pos = pos.take(order)
    else:
        stats["positions_dupes_dropped"] = 0
        stats["positions_conflicting_dupes"] = 0
    stats["positions"] = pos.num_rows
    stats["sensor_extra"] = pos.num_rows - pos["sensors_extra_json"].null_count
    if pos.num_rows:
        day = pos["ts_local"].to_numpy().astype("datetime64[D]")
        out_of_range = (day < np.datetime64(DATE_MIN)) | (day > np.datetime64(DATE_MAX))
        stats["positions_out_of_range"] = int(out_of_range.sum())
    else:
        stats["positions_out_of_range"] = 0

    # --- segments ---------------------------------------------------------------------
    seg = _concat(seg_t, SEG_SCHEMA)
    stats["segments"] = seg.num_rows
    if seg.num_rows:
        seg = seg.take(
            pc.sort_indices(seg, sort_keys=[("week_start", "ascending"), ("seg_index", "ascending")])
        )

    # --- events: dedupe on event_id ------------------------------------------------------
    evt = _concat(evt_t, EVT_SCHEMA)
    stats["events_raw"] = evt.num_rows
    if evt.num_rows:
        _, first_idx = np.unique(evt["event_id"].to_numpy(), return_index=True)
        stats["events_dupes_dropped"] = evt.num_rows - len(first_idx)
        evt = evt.take(pa.array(np.sort(first_idx)))
        evt = evt.take(
            pc.sort_indices(evt, sort_keys=[("time_utc", "ascending"), ("event_id", "ascending")])
        )
    else:
        stats["events_dupes_dropped"] = 0
    stats["events"] = evt.num_rows

    rng = _concat(rng_t, RANGE_SCHEMA)
    stats["range_stats"] = rng.num_rows

    trunc_days: set[dt.date] = set()
    for (u, _wk), days in KNOWN_TRUNCATED_EVENT_DAYS.items():
        if u == unit:
            trunc_days |= days
    cov = build_coverage(unit, pos, trunc_days)

    for kind, tbl in (
        ("positions", pos),
        ("segments", seg),
        ("events", evt),
        ("range_stats", rng),
        ("coverage", cov),
    ):
        _write_tmp(tbl, kind, unit)
    stats["bad"] = dict(bad)
    stats["seconds"] = round(time.time() - t0, 1)
    done = WORK / "done"
    done.mkdir(parents=True, exist_ok=True)
    (done / f"{unit}.json").write_text(json.dumps(stats, ensure_ascii=False))
    return stats


def _worker(unit: str) -> dict:
    try:
        return process_unit(unit)
    except Exception as exc:
        return {"unit": unit, "fatal": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-800:]}


def phase_units(workers: int, units: list[str] | None, force: bool) -> None:
    all_units = sorted(p.name for p in RAW.iterdir() if p.is_dir())
    todo = [u for u in all_units if units is None or u in units]
    if units:
        missing = set(units) - set(all_units)
        if missing:
            sys.exit(f"unknown units: {sorted(missing)}")
    done_dir = WORK / "done"
    done_dir.mkdir(parents=True, exist_ok=True)
    if not force:
        todo = [u for u in todo if not (done_dir / f"{u}.json").exists()]
    # Biggest units first so the long tail does not dominate the wall clock.
    size = {u: sum(f.stat().st_size for f in (RAW / u).glob("*.json.gz")) for u in todo}
    todo.sort(key=lambda u: -size[u])
    print(f"[units] {len(todo)} units to process with {workers} workers", flush=True)
    t0 = time.time()
    failed = []
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, maxtasksperchild=8) as pool:
        for i, res in enumerate(pool.imap_unordered(_worker, todo, chunksize=1), 1):
            if "fatal" in res:
                failed.append(res)
                print(f"[units] FATAL {res['unit']}: {res['fatal']}", flush=True)
            elif res["errors"]:
                print(f"[units] {res['unit']} errors: {res['errors'][:3]}", flush=True)
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"[units] {i}/{len(todo)} done, {el:.0f}s elapsed, eta {el / i * (len(todo) - i):.0f}s", flush=True)
    if failed:
        print(f"[units] {len(failed)} units failed fatally", flush=True)


# ----------------------------------------------------------------------------------------
# Combine
# ----------------------------------------------------------------------------------------


def _load_done() -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text()) for p in sorted((WORK / "done").glob("*.json"))}


def _write_shard(args: tuple) -> tuple[str, int, int]:
    shard_path, unit_files, drop_cols = args
    schema = pa.schema([f for f in POS_SCHEMA if f.name not in drop_cols])
    dict_cols = [c for c in POS_DICT_COLS if c in schema.names]
    # Columns not listed in dict_cols/BSS/delta (bool flags) keep the default encoding.
    other = [c for c in schema.names if c not in dict_cols + POS_DELTA_COLS + POS_BSS_COLS]
    use_dict = dict_cols + [c for c in other if c not in ("sensors_extra_json",)]
    enc = {c: "DELTA_BINARY_PACKED" for c in POS_DELTA_COLS if c in schema.names}
    enc.update({c: "BYTE_STREAM_SPLIT" for c in POS_BSS_COLS if c in schema.names})
    rows = 0
    with pq.ParquetWriter(
        shard_path,
        schema,
        compression="zstd",
        compression_level=ZSTD_FINAL,
        use_dictionary=use_dict,
        column_encoding=enc,
        write_statistics=True,
    ) as w:
        for f in unit_files:
            t = pq.read_table(f)
            t = t.select(schema.names).cast(schema)
            w.write_table(t, row_group_size=1_000_000)
            rows += t.num_rows
    return shard_path, rows, Path(shard_path).stat().st_size


def _drop_empty_optional(table: pa.Table, name: str) -> pa.Table:
    for col in OPTIONAL_COLS.get(name, []):
        if col in table.column_names and table[col].null_count == table.num_rows:
            table = table.drop_columns([col])
    return table


def phase_combine(workers: int, target_shard_mb: int, keep_work: bool) -> None:
    done = _load_done()
    if not done:
        sys.exit("no per-unit parts found; run --phase units first")
    units = sorted(done)
    if len(units) != 498:
        print(f"[combine] WARNING: combining {len(units)} units (expected 498)", flush=True)

    # Positions -> shards -------------------------------------------------------------
    extra_positions = sum(d.get("sensor_extra", 0) for d in done.values())
    drop_cols = [] if extra_positions else ["sensors_extra_json"]
    pos_dir = OUT / "positions"
    if pos_dir.exists():
        shutil.rmtree(pos_dir)
    pos_dir.mkdir(parents=True)
    files = {u: WORK / "positions" / f"{u}.parquet" for u in units}
    sizes = {u: files[u].stat().st_size for u in units}
    total_tmp = sum(sizes.values())
    # measured: ~11.5 bytes/row in the final shards (zstd-9, delta / byte-stream-split encodings)
    est_final = sum(d.get("positions", 0) for d in done.values()) * 11.5
    n_shards = max(1, round(est_final / (target_shard_mb * 1024 * 1024)))
    n_shards = min(n_shards, len(units))
    print(f"[combine] positions temp {total_tmp / 1e9:.2f} GB -> {n_shards} shards", flush=True)
    buckets: list[list[Path]] = [[] for _ in range(n_shards)]
    acc, per = 0, total_tmp / n_shards
    b = 0
    for u in units:
        buckets[b].append(files[u])
        acc += sizes[u]
        if acc >= per * (b + 1) and b < n_shards - 1:
            b += 1
    jobs = [
        (str(pos_dir / f"positions-{i:02d}.parquet"), bk, drop_cols)
        for i, bk in enumerate(buckets)
        if bk
    ]
    t0 = time.time()
    with mp.get_context("fork").Pool(min(workers, len(jobs))) as pool:
        for path, rows, size in pool.imap_unordered(_write_shard, jobs):
            print(f"[combine] {Path(path).name}: {rows:,} rows, {size / 1e6:.0f} MB ({time.time() - t0:.0f}s)", flush=True)

    # Small tables -----------------------------------------------------------------
    sort_keys = {
        "segments": [("unit_code", "ascending"), ("week_start", "ascending"), ("seg_index", "ascending")],
        "events": [("unit_code", "ascending"), ("time_utc", "ascending"), ("event_id", "ascending")],
        "range_stats": [("unit_code", "ascending"), ("week_start", "ascending"), ("day", "ascending")],
        "coverage": [("unit_code", "ascending"), ("date", "ascending")],
    }
    schemas = {"segments": SEG_SCHEMA, "events": EVT_SCHEMA, "range_stats": RANGE_SCHEMA, "coverage": COV_SCHEMA}
    for name, schema in schemas.items():
        parts = [pq.read_table(WORK / name / f"{u}.parquet") for u in units]
        t = pa.concat_tables([p.cast(schema) for p in parts])
        if name == "events":
            # event_id uniqueness across units (a repeated id in two units is kept, reported)
            ids = t["event_id"].to_numpy()
            uniq, cnt = np.unique(ids, return_counts=True)
            print(f"[combine] events: {int((cnt > 1).sum())} event_ids appear in more than one unit", flush=True)
        t = t.take(pc.sort_indices(t, sort_keys=sort_keys[name]))
        t = _drop_empty_optional(t, name)
        out = OUT / f"{name}.parquet"
        pq.write_table(
            t, out, compression="zstd", compression_level=ZSTD_FINAL,
            use_dictionary=True, row_group_size=1_000_000,
        )
        print(f"[combine] {name}: {t.num_rows:,} rows, {out.stat().st_size / 1e6:.1f} MB, cols={t.num_columns}", flush=True)

    write_report(done)
    if not keep_work:
        shutil.rmtree(WORK)
        print("[combine] removed _work/", flush=True)


def write_report(done: dict[str, dict]) -> None:
    agg: Counter = Counter()
    for d in done.values():
        for k in (
            "positions_raw", "positions", "positions_dupes_dropped", "positions_conflicting_dupes",
            "positions_out_of_range", "segments", "events_raw", "events", "events_dupes_dropped",
            "range_stats", "files", "chunked_files", "sensor_extra", "events_pages_fetched_keys",
        ):
            agg[k] += d.get(k, 0)
        for k, v in d.get("bad", {}).items():
            agg[f"bad:{k}"] += v
    report = {
        "built_at": dt.datetime.now().isoformat(timespec="seconds"),
        "units": len(done),
        "totals": dict(agg),
        "files_with_errors": {u: d["errors"] for u, d in done.items() if d.get("errors")},
        "event_files_truncated_flag": {u: d["event_files_truncated_flag"] for u, d in done.items() if d.get("event_files_truncated_flag")},
        "known_truncated_event_days": {f"{u}|{w}": sorted(map(str, ds)) for (u, w), ds in KNOWN_TRUNCATED_EVENT_DAYS.items()},
        "per_unit_dedupe": {
            u: {"positions_raw": d["positions_raw"], "dupes_dropped": d["positions_dupes_dropped"], "events_dupes_dropped": d["events_dupes_dropped"]}
            for u, d in done.items()
            if d.get("positions_dupes_dropped") or d.get("events_dupes_dropped")
        },
    }
    (OUT / "build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("[report] wrote build_report.json", flush=True)


# ----------------------------------------------------------------------------------------
# Excel -> cuotas.parquet + CSVs
# ----------------------------------------------------------------------------------------

CUOTAS_MAP = {
    "Código de cliente": "client_code",
    "Código de unidad (API)": "unit_code",
    "N° de cuota": "installment_no",
    "Fecha esperada de pago": "due_date",
    "N° de pagos": "n_payments",
    "Fecha del primer pago": "first_payment_date",
    "Fecha en que se completó": "completed_date",
    "Días hasta el primer pago": "days_to_first_payment",
    "Días de atraso (hasta completar)": "days_late",
    "Comentario": "comment_es",
}
SENT_NO_PAYMENT = "Sin pagos al 1 nov"
SENT_NOT_COMPLETED = "No completada al 1 nov"
SENT_NA = "No aplica"
CUTOFF = dt.date(2026, 11, 1)


def phase_cuotas() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_excel(EXCEL, sheet_name="Cuotas y pagos")
    missing = set(CUOTAS_MAP) - set(raw.columns)
    if missing:
        sys.exit(f"Excel columns missing: {missing}")
    df = raw.rename(columns=CUOTAS_MAP)[list(CUOTAS_MAP.values())].copy()

    df["no_payments_at_cutoff"] = df["first_payment_date"].eq(SENT_NO_PAYMENT)
    df["not_completed_at_cutoff"] = df["completed_date"].eq(SENT_NOT_COMPLETED)
    df["days_to_first_payment_na"] = df["days_to_first_payment"].eq(SENT_NA)
    df["days_late_na"] = df["days_late"].eq(SENT_NA)
    for col, sentinel in (
        ("first_payment_date", SENT_NO_PAYMENT),
        ("completed_date", SENT_NOT_COMPLETED),
    ):
        df[col] = pd.to_datetime(df[col].where(df[col].ne(sentinel)), errors="raise")
    for col in ("days_to_first_payment", "days_late"):
        df[col] = pd.to_numeric(df[col].where(df[col].ne(SENT_NA)), errors="raise").astype("Int32")
    df["due_date"] = pd.to_datetime(df["due_date"])
    df["installment_no"] = df["installment_no"].astype("int32")
    df["n_payments"] = df["n_payments"].astype("int32")

    c = df["comment_es"]
    df["is_installment_plan"] = c.fillna("").str.startswith("Fraccionada")
    df["installment_plan_ongoing"] = c.fillna("").eq("Fraccionada (acuerdo de pago), en curso al 1 nov")
    df["is_refinanced"] = c.fillna("").eq("Refinanciada")
    df["is_target_installment"] = df["due_date"].dt.date > CUTOFF  # due 2026-11-02..15 (to predict)

    # consistency checks (the sentinels must agree with the numeric columns)
    assert (df["no_payments_at_cutoff"] == (df["n_payments"] == 0)).all(), "n_payments vs sentinel"
    assert (df["days_to_first_payment_na"] == df["no_payments_at_cutoff"]).all()
    assert (df["days_late_na"] == df["not_completed_at_cutoff"]).all()

    schema = pa.schema(
        [
            ("client_code", pa.string()),
            ("unit_code", pa.string()),
            ("installment_no", pa.int32()),
            ("due_date", pa.date32()),
            ("n_payments", pa.int32()),
            ("first_payment_date", pa.date32()),
            ("completed_date", pa.date32()),
            ("days_to_first_payment", pa.int32()),
            ("days_late", pa.int32()),
            ("comment_es", pa.string()),
            ("no_payments_at_cutoff", pa.bool_()),
            ("not_completed_at_cutoff", pa.bool_()),
            ("days_to_first_payment_na", pa.bool_()),
            ("days_late_na", pa.bool_()),
            ("is_installment_plan", pa.bool_()),
            ("installment_plan_ongoing", pa.bool_()),
            ("is_refinanced", pa.bool_()),
            ("is_target_installment", pa.bool_()),
        ]
    )
    df["due_date"] = df["due_date"].dt.date
    for col in ("first_payment_date", "completed_date"):
        df[col] = df[col].dt.date.where(df[col].notna(), None)
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    pq.write_table(table, OUT / "cuotas.parquet", compression="zstd", compression_level=ZSTD_FINAL)
    print(f"[cuotas] cuotas.parquet: {table.num_rows} rows, {table.num_columns} cols", flush=True)

    pd.read_excel(EXCEL, sheet_name="Diccionario").to_csv(OUT / "diccionario.csv", index=False, encoding="utf-8")
    pd.read_excel(EXCEL, sheet_name="Definiciones", header=None).to_csv(
        OUT / "definiciones.csv", index=False, header=False, encoding="utf-8"
    )
    pd.DataFrame(
        [(en, es) for es, en in CUOTAS_MAP.items()], columns=["column_en", "column_es_original"]
    ).to_csv(OUT / "cuotas_column_mapping.csv", index=False, encoding="utf-8")
    print("[cuotas] wrote diccionario.csv, definiciones.csv, cuotas_column_mapping.csv", flush=True)


# ----------------------------------------------------------------------------------------
# Verify
# ----------------------------------------------------------------------------------------


def _verify_positions() -> None:
    """Row counts / null rates / ranges for the shards, from Parquet metadata (no full load)."""
    shards = sorted((OUT / "positions").glob("*.parquet"))
    rows, nulls, mins, maxs = 0, Counter(), {}, {}
    units: set[str] = set()
    names: list[str] = []
    for f in shards:
        md = pq.ParquetFile(f).metadata
        rows += md.num_rows
        names = [md.schema.column(i).name for i in range(md.num_columns)]
        for rg in range(md.num_row_groups):
            for ci, name in enumerate(names):
                st = md.row_group(rg).column(ci).statistics
                if st is None:
                    continue
                nulls[name] += st.null_count
                if st.has_min_max and name in ("ts_local", "lat", "lng", "speed_kmh", "odometer_km"):
                    mins[name] = min(mins.get(name, st.min), st.min)
                    maxs[name] = max(maxs.get(name, st.max), st.max)
        units |= set(pq.read_table(f, columns=["unit_code"])["unit_code"].unique().to_pylist())
    print(f"-- positions: {rows:,} rows in {len(shards)} shards, {len(units)} units")
    print("   null rates:", {c: round(n / rows, 4) for c, n in nulls.items() if n})
    for c in mins:
        print(f"   {c}: {mins[c]} .. {maxs[c]}")


def phase_verify() -> None:
    def size(p: Path) -> float:
        files = [p] if p.is_file() else list(p.rglob("*.parquet"))
        return sum(f.stat().st_size for f in files) / 1e6

    print("== sizes (MB) ==")
    for name in ("positions", "segments.parquet", "events.parquet", "range_stats.parquet", "coverage.parquet", "cuotas.parquet"):
        p = OUT / name
        if p.exists():
            print(f"{name:22s} {size(p):10.1f}")
    print("== row counts / units / null rates ==")
    if (OUT / "positions").exists():
        _verify_positions()
    for name in ("segments", "events", "range_stats", "coverage", "cuotas"):
        p = OUT / f"{name}.parquet"
        if not p.exists():
            continue
        t = pq.read_table(p)
        units = pc.count_distinct(t["unit_code"]).as_py()
        print(f"-- {name}: {t.num_rows:,} rows, {units} units")
        nulls = {c: round(t[c].null_count / max(t.num_rows, 1), 4) for c in t.column_names if t[c].null_count}
        print("   null rates:", nulls or "none")
        for tc in ("start_ts", "time_utc", "date", "day", "due_date"):
            if tc in t.column_names:
                mm = pc.min_max(t[tc]).as_py()
                print(f"   {tc}: {mm['min']} .. {mm['max']}")
        del t


# ----------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["all", "gps", "units", "combine", "cuotas", "verify"], default="all")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--units", help="comma-separated unit codes (smoke test)")
    ap.add_argument("--force", action="store_true", help="re-process units that already have parts")
    ap.add_argument("--shard-mb", type=int, default=256, help="target size of each positions shard")
    ap.add_argument("--keep-work", action="store_true", help="keep parquet/_work after combining")
    ap.add_argument("--raw", type=Path, help="raw JSON folder (default data_real/gps_raw)")
    ap.add_argument("--out", type=Path, help="output folder (default data_real/parquet)")
    ap.add_argument("--date-min", help="first day of the coverage grid (default 2026-09-01)")
    ap.add_argument("--date-max", help="last day of the coverage grid (default 2026-10-31)")
    args = ap.parse_args()
    custom = args.raw is not None or args.out is not None
    configure(args.raw, args.out, args.date_min, args.date_max)
    OUT.mkdir(parents=True, exist_ok=True)
    units = args.units.split(",") if args.units else None
    if args.phase == "all" and custom:
        args.phase = "gps"        # the cuotas tables are built once, from the Excel, in data_real/parquet
    if args.phase in ("all", "gps", "units"):
        phase_units(args.workers, units, args.force)
    if args.phase in ("all", "gps", "combine"):
        phase_combine(args.workers, args.shard_mb, args.keep_work)
    if args.phase in ("all", "cuotas"):
        phase_cuotas()
    if args.phase in ("all", "gps", "verify"):
        phase_verify()


if __name__ == "__main__":
    main()
