"""Single entry point: ``uv run python -m models.victor.run_all``.

Order: GPS daily cache -> backtest (+ model choice) -> final fit, submission and alerts ->
findings -> Entregable 2 (per-installment backtest + final, needs ``parquet_nov/``) -> RESULTS.md.
``--deliverable e1`` runs only the contract-level Entregable 1 (data up to 2026-11-01, GPS through
2026-10-31), ``e2`` only the per-installment one (needs the E1 backtest summary), default both. Business rules are read from ``eval/config.py``; after editing one,
simply rerun this command (add ``--rebuild-gps`` only if the GPS aggregation itself changed).
"""
from __future__ import annotations

import argparse
import os
import time
import warnings

warnings.filterwarnings("ignore")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", help="overrides DATA_DIR (folder with parquet/ and the template)")
    ap.add_argument("--output-dir", help="overrides OUTPUT_DIR (default: <data-dir>/outputs)")
    ap.add_argument("--rebuild-gps", action="store_true", help="recompute the daily GPS cache")
    ap.add_argument("--deliverable", choices=["e1", "e2", "both"], default="both",
                    help="e1 = predicciones_contrato.csv, e2 = predicciones_cuota.csv (default both)")
    ap.add_argument("--n-boot", type=int, default=None, help="bootstrap draws (default from settings)")
    args = ap.parse_args()
    if args.data_dir:
        os.environ["DATA_DIR"] = args.data_dir
    if args.output_dir:
        os.environ["OUTPUT_DIR"] = args.output_dir

    from . import backtest, final, findings, installment, report, settings
    from .gps_daily import build_gps_daily, build_gps_daily_combined

    t0 = time.time()
    n_boot = args.n_boot or settings.N_BOOT
    build_gps_daily(force=args.rebuild_gps)
    if args.deliverable in ("e1", "both"):
        backtest.run_all(n_boot=n_boot)
        final.run_final()
        findings.run_findings()
    if args.deliverable in ("e2", "both"):
        build_gps_daily_combined(force=args.rebuild_gps)
        installment.run_backtest(n_boot=n_boot)
        installment.run_final()
    report.write_results_md()
    print(f"[run_all] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
