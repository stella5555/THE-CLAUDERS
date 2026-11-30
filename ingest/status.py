"""Show GPS download progress from the files on disk. Safe to run any time.

Usage: python ingest/status.py          (one snapshot)
       python ingest/status.py --watch  (refresh every 10 s, Ctrl+C to exit)
"""
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data_real" / "gps_raw"
TOTAL = 498 * 9  # units x weekly chunks (1 Sep - 1 Nov)


def snapshot() -> str:
    files = list(RAW.rglob("*.json.gz")) if RAW.exists() else []
    done = len(files)
    size_gb = sum(f.stat().st_size for f in files) / 1e9
    pct = 100 * done / TOTAL
    filled = int(pct / 2.5)
    running = subprocess.run(["pgrep", "-f", "^[^ ]*python[^ ]* .*ingest/download_gps.py"],
                             capture_output=True, text=True).stdout.split()
    filled = int(pct / 5)
    state = "running" if running else "NOT RUNNING"
    return f"[{'#' * filled}{'.' * (20 - filled)}] {pct:5.1f}% {done}/{TOTAL} {size_gb:.2f}GB {state}"


if __name__ == "__main__":
    if "--watch" in sys.argv:
        try:
            while True:
                print("\r\033[K" + snapshot(), end="", flush=True)
                time.sleep(10)
        except KeyboardInterrupt:
            print()
    else:
        print(snapshot())
