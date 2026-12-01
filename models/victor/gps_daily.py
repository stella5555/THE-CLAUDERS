"""Daily GPS aggregation per unit, computed with DuckDB straight over the parquet shards.

One row per unit per Lima calendar day over the full 498 x 61 grid (``coverage.parquet``), so a
day without reports is an explicit row with ``has_signal = False`` and NULL usage metrics
(never 0 km). Downstream code averages usage over days WITH signal only.

Design choices (documented because the raw columns are noisy):

* Distance: ``km_odo`` = sum of positive odometer deltas between consecutive points, ignoring
  deltas that are physically impossible (> 130 km/h * elapsed time + 3 km), which removes the
  odometer resets/glitches seen in the data. ``km_seg`` = sum of ``distance_km`` of drive
  segments starting that day. ``km`` (the one used by the models) = ``km_odo`` when the unit
  reports the odometer that day and the value is plausible (<= 1000 km), else ``km_seg``. The odometer is integer-km resolution but
  summing over a day is accurate; segments can be cut at midnight in chunked weeks.
* "Moving" = ``speed_kmh > 3``. ``ignition`` is unreliable (per the data card) and ``movement``
  stays ON while idling, so neither is used to define activity. ``idle`` = movement ON with
  speed <= 3 (engine on, not moving).
* Time per point = gap to the next point capped at 120 s, so signal gaps do not inflate hours.
* Night = 22:00-05:00 Lima local time.
"""
from __future__ import annotations

import argparse
import time

import duckdb
import pandas as pd

from . import paths

MOVING_KMH = 3.0
DT_CAP_S = 120
MAX_PLAUSIBLE_KMH = 130.0
SPEED_SPIKE_CAP = 160.0
MAX_KM_PER_DAY = 1000.0   # odometer jumps above this fall back to the segment distance
NIGHT_START_H, NIGHT_END_H = 22, 5

OUT_NAME = "gps_daily.parquet"
NOV_NAME = "gps_daily_nov.parquet"
COMBINED_NAME = "gps_daily_combined.parquet"

POSITION_SQL = """
WITH p AS (
  SELECT unit_code,
         ts_local,
         CAST(ts_local AS DATE) AS d,
         speed_kmh, movement, gnss_valid, harsh_accel, harsh_brake, harsh_turn,
         signal_pct, ext_battery_v,
         odometer_km - lag(odometer_km) OVER w AS dodo,
         epoch(ts_local - lag(ts_local) OVER w) AS dt_prev,
         least(epoch(lead(ts_local) OVER w - ts_local), {dt_cap}) AS dt_next
  FROM read_parquet('{shard}')
  WINDOW w AS (PARTITION BY unit_code ORDER BY ts_local)
)
SELECT unit_code, d AS date,
  count(*) AS n_points,
  avg(CASE WHEN gnss_valid THEN 1.0 ELSE 0.0 END) AS gnss_valid_share,
  sum(CASE WHEN dodo >= 0 AND dt_prev IS NOT NULL
            AND dodo <= {max_kmh} * dt_prev / 3600.0 + 3 THEN dodo ELSE 0 END) AS km_odo,
  count(dodo) AS n_odo,
  sum(CASE WHEN speed_kmh > {mv} THEN coalesce(dt_next, 0) ELSE 0 END) / 3600.0 AS drive_hours,
  sum(CASE WHEN movement AND speed_kmh <= {mv} THEN coalesce(dt_next, 0) ELSE 0 END) / 3600.0
      AS idle_hours,
  count(DISTINCT CASE WHEN speed_kmh > {mv} THEN hour(ts_local) END) AS active_hours,
  sum(CASE WHEN speed_kmh > {mv} AND (hour(ts_local) >= {n0} OR hour(ts_local) < {n1})
           THEN coalesce(dt_next, 0) ELSE 0 END) / 3600.0 AS night_hours,
  avg(CASE WHEN speed_kmh > {mv} THEN least(speed_kmh, {cap}) END) AS mean_speed_moving,
  max(least(speed_kmh, {cap})) AS max_speed,
  min(CASE WHEN speed_kmh > {mv} THEN hour(ts_local) + minute(ts_local) / 60.0 END)
      AS first_move_hour,
  max(CASE WHEN speed_kmh > {mv} THEN hour(ts_local) + minute(ts_local) / 60.0 END)
      AS last_move_hour,
  sum(CASE WHEN harsh_accel THEN 1 ELSE 0 END) AS harsh_accel,
  sum(CASE WHEN harsh_brake THEN 1 ELSE 0 END) AS harsh_brake,
  sum(CASE WHEN harsh_turn THEN 1 ELSE 0 END) AS harsh_turn,
  max(coalesce(dt_prev, 0)) / 3600.0 AS max_gap_hours,
  sum(CASE WHEN dt_prev > 1800 THEN 1 ELSE 0 END) AS n_gaps_30m,
  avg(signal_pct) AS signal_pct_mean,
  avg(ext_battery_v) AS ext_battery_mean,
  min(ext_battery_v) AS ext_battery_min
FROM p GROUP BY unit_code, d
"""

SEGMENT_SQL = """
SELECT unit_code, CAST(start_ts AS DATE) AS date,
  sum(CASE WHEN status = 'drive' THEN distance_km END) AS km_seg,
  count(CASE WHEN status = 'drive' AND distance_km >= 0.5 THEN 1 END) AS n_trips,
  sum(CASE WHEN status = 'stop' THEN duration_s END) / 3600.0 AS stop_hours,
  max(CASE WHEN status = 'drive' THEN duration_s END) / 3600.0 AS longest_drive_hours
FROM read_parquet('{path}')
WHERE status IN ('drive', 'stop')
GROUP BY unit_code, CAST(start_ts AS DATE)
"""

EVENT_SQL = """
SELECT unit_code, CAST(time_local AS DATE) AS date,
  count(CASE WHEN message ILIKE '%Manipulacion%' THEN 1 END) AS ev_tamper,
  count(CASE WHEN message ILIKE 'Bateria Baja%' THEN 1 END) AS ev_low_battery,
  count(CASE WHEN message ILIKE 'Energ%Externa Desconectada%' THEN 1 END) AS ev_ext_power_off,
  count(CASE WHEN message ILIKE 'Error Cobertura%' THEN 1 END) AS ev_coverage_error,
  count(CASE WHEN type = 'overspeed' THEN 1 END) AS ev_overspeed,
  count(CASE WHEN type = 'night_driving' THEN 1 END) AS ev_night_driving
FROM read_parquet('{path}')
GROUP BY unit_code, CAST(time_local AS DATE)
"""


def _connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET memory_limit='10GB'")
    con.execute("SET threads=8")
    con.execute(f"SET temp_directory='{paths.duckdb_temp_dir()}'")
    return con


def build_gps_daily(force: bool = False) -> pd.DataFrame:
    """Build (or load the cached) daily GPS table (Sep-Oct, used by Entregable 1)."""
    out_path = paths.output_dir() / OUT_NAME
    if out_path.exists() and not force:
        return pd.read_parquet(out_path)
    daily = _aggregate(paths.parquet_dir())
    daily.to_parquet(out_path, index=False)
    print(f"[gps_daily] wrote {len(daily)} rows -> {out_path}")
    return daily


def build_gps_daily_nov(force: bool = False) -> pd.DataFrame:
    """Daily table for the extra GPS week (``parquet_nov/``: 2026-11-01 .. 2026-11-08)."""
    out_path = paths.output_dir() / NOV_NAME
    if out_path.exists() and not force:
        return pd.read_parquet(out_path)
    daily = _aggregate(paths.parquet_nov_dir())
    daily.to_parquet(out_path, index=False)
    print(f"[gps_daily] wrote {len(daily)} rows -> {out_path}")
    return daily


def build_gps_daily_combined(force: bool = False) -> pd.DataFrame:
    """Sep-Oct plus the extra week in one table (Entregable 2). Entregable 1 never reads it.

    The two halves are aggregated separately, so the first point of 2026-11-01 has no previous
    point and its odometer delta is skipped (a few km at most on that day).
    """
    out_path = paths.output_dir() / COMBINED_NAME
    if out_path.exists() and not force:
        return pd.read_parquet(out_path)
    both = pd.concat([build_gps_daily(force=False), build_gps_daily_nov(force=force)], ignore_index=True)
    both = both.sort_values(["unit_code", "date"]).reset_index(drop=True)
    both.to_parquet(out_path, index=False)
    print(f"[gps_daily] wrote {len(both)} rows -> {out_path}")
    return both


def _aggregate(pq) -> pd.DataFrame:
    con = _connect()
    shards = sorted((pq / "positions").glob("positions-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no position shards under {pq / 'positions'}")

    frames = []
    for shard in shards:
        t0 = time.time()
        sql = POSITION_SQL.format(
            shard=shard.as_posix(), dt_cap=DT_CAP_S, max_kmh=MAX_PLAUSIBLE_KMH, mv=MOVING_KMH,
            cap=SPEED_SPIKE_CAP, n0=NIGHT_START_H, n1=NIGHT_END_H,
        )
        frames.append(con.execute(sql).df())
        print(f"[gps_daily] {shard.name}: {len(frames[-1])} unit-days in {time.time() - t0:.0f}s",
              flush=True)
    pos = pd.concat(frames, ignore_index=True)
    pos["date"] = pd.to_datetime(pos["date"])

    seg = con.execute(SEGMENT_SQL.format(path=(pq / "segments.parquet").as_posix())).df()
    seg["date"] = pd.to_datetime(seg["date"])
    ev = con.execute(EVENT_SQL.format(path=(pq / "events.parquet").as_posix())).df()
    ev["date"] = pd.to_datetime(ev["date"])
    cov = pd.read_parquet(pq / "coverage.parquet", columns=["unit_code", "date", "n_points"])
    cov["date"] = pd.to_datetime(cov["date"])

    grid = cov[["unit_code", "date"]]
    daily = (grid.merge(pos, on=["unit_code", "date"], how="left")
                 .merge(seg, on=["unit_code", "date"], how="left")
                 .merge(ev, on=["unit_code", "date"], how="left"))
    daily["has_signal"] = daily["n_points"].fillna(0) > 0
    # coverage.parquet is the source of truth for signal; positions must agree with it.
    cov_pts = cov.set_index(["unit_code", "date"])["n_points"]
    check = daily.set_index(["unit_code", "date"])["n_points"].fillna(0)
    mismatch = int((cov_pts.reindex(check.index).values != check.values).sum())
    print(f"[gps_daily] unit-days where positions and coverage disagree on n_points: {mismatch}")

    # Usage metrics stay NULL on no-signal days. Events are counted only where we have signal
    # (a missing day is unknown, not "zero events").
    odo_ok = (daily["n_odo"].fillna(0) > 0) & (daily["km_odo"] <= MAX_KM_PER_DAY)
    daily["km"] = daily["km_odo"].where(odo_ok, daily["km_seg"])
    event_cols = [c for c in daily.columns if c.startswith("ev_")]
    daily[event_cols] = daily[event_cols].astype("float64")
    daily.loc[~daily["has_signal"], event_cols] = float("nan")
    daily.loc[daily["has_signal"], event_cols] = daily.loc[daily["has_signal"], event_cols].fillna(0)
    for col in ("n_trips",):
        daily.loc[daily["has_signal"], col] = daily.loc[daily["has_signal"], col].fillna(0)
    daily["night_share"] = daily["night_hours"] / daily["drive_hours"].where(daily["drive_hours"] > 0)
    daily["harsh_total"] = daily[["harsh_accel", "harsh_brake", "harsh_turn"]].sum(axis=1, min_count=1)
    return daily.sort_values(["unit_code", "date"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--force", action="store_true", help="rebuild even if cached")
    ap.add_argument("--nov", action="store_true", help="also build the extra-week and combined caches")
    ap.add_argument("--data-dir", help="overrides DATA_DIR")
    args = ap.parse_args()
    if args.data_dir:
        import os
        os.environ["DATA_DIR"] = args.data_dir
    build_gps_daily(force=args.force)
    if args.nov:
        build_gps_daily_combined(force=args.force)


if __name__ == "__main__":
    main()
