"""Filesystem locations, read from the environment (never hardcoded).

``DATA_DIR`` points at the confidential data folder (the one that contains ``parquet/`` and
``plantilla_predicciones.csv``). It is read from the process environment or from a git-ignored
``.env`` file at the repository root. ``OUTPUT_DIR`` defaults to ``$DATA_DIR/outputs``.
Nothing under these folders is ever committed.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def data_dir() -> Path:
    value = os.environ.get("DATA_DIR")
    if not value:
        raise RuntimeError(
            "DATA_DIR is not set. Export it or put DATA_DIR=<path> in the git-ignored .env "
            "file at the repository root (see .env.example)."
        )
    return Path(value).expanduser()


def parquet_dir() -> Path:
    return data_dir() / "parquet"


def output_dir() -> Path:
    out = Path(os.environ.get("OUTPUT_DIR") or data_dir() / "outputs").expanduser()
    out.mkdir(parents=True, exist_ok=True)
    return out


def template_path() -> Path:
    return data_dir() / "plantilla_predicciones.csv"


def duckdb_temp_dir() -> Path:
    """Spill directory for DuckDB (the system /tmp is a small tmpfs)."""
    path = Path(os.environ.get("DUCKDB_TMP") or Path.home() / ".cache" / "duckdb-tmp")
    path.mkdir(parents=True, exist_ok=True)
    return path
