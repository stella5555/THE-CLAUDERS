#!/usr/bin/env python3
"""Release a pinned version of the victor pipeline to its Kaggle runner notebook.

Usage (from the repository root, after the version branch is pushed to origin):

    uv run python scripts/kaggle_release.py victor-v002 [--wait 40]

What it does:
  1. resolves the exact commit SHA of ``origin/<branch>`` (the branch must be pushed);
  2. rewrites ``REPO_REF`` / ``REPO_SHA`` in the config cell of ``notebooks/victor/runner.ipynb``;
  3. ships that exact commit (``git archive``) as the private dataset ``CODE_DATASET`` with a manifest,
     because the GitHub repo is private and Kaggle cannot clone it anonymously (the notebook falls back to
     ``git clone`` when the dataset is not attached, which works for public repos);
  4. pushes the kernel with ``kaggle kernels push`` (unless ``--no-push``);
  5. optionally polls ``kaggle kernels status`` until the run finishes (``--wait MINUTES``).

The notebook is only a thin runner: it runs the code of that exact SHA, so what executes on Kaggle is
exactly the code of the version branch. Commit the rewritten notebook afterwards
("chore(victor): pin runner to <branch> @ <sha>"). Credentials come from ~/.kaggle (never printed).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NOTEBOOK_DIR = REPO_ROOT / "notebooks" / "victor"
CONFIG_TAG = "release-config"
BRANCH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
FINAL_STATES = ("complete", "error", "cancel")
CODE_DATASET = "victor123456789/the-clauders-code"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, text=True,
                          capture_output=True).stdout.strip()


def resolve_sha(branch: str) -> str:
    """SHA of origin/<branch>; refuses when the local branch has unpushed or diverging commits."""
    out = git("ls-remote", "origin", f"refs/heads/{branch}")
    if not out:
        sys.exit(f"error: branch '{branch}' is not on origin. Push it first: git push -u origin {branch}")
    remote = out.split()[0]
    local = subprocess.run(["git", "rev-parse", "--verify", "-q", f"refs/heads/{branch}"],
                           cwd=REPO_ROOT, text=True, capture_output=True).stdout.strip()
    if local and local != remote:
        sys.exit(f"error: local {branch} ({local[:7]}) differs from origin ({remote[:7]}). "
                 "Push (or pull) so the release matches what Kaggle will clone.")
    return remote


def pin_notebook(nb_path: Path, branch: str, sha: str) -> None:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if CONFIG_TAG in cell.get("metadata", {}).get("tags", []):
            src = "".join(cell["source"])
            src, n_ref = re.subn(r'^(REPO_REF = )"[^"]*"', rf'\1"{branch}"', src, flags=re.M)
            src, n_sha = re.subn(r'^(REPO_SHA = )"[^"]*"', rf'\1"{sha}"', src, flags=re.M)
            if (n_ref, n_sha) != (1, 1):
                sys.exit("error: config cell does not contain exactly one REPO_REF and one REPO_SHA line")
            cell["source"] = src.splitlines(keepends=True)
            break
    else:
        sys.exit(f"error: no cell tagged '{CONFIG_TAG}' in {nb_path}")
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def kaggle_cmd() -> str:
    exe = os.environ.get("KAGGLE_BIN") or shutil.which("kaggle")
    if not exe:
        sys.exit("error: kaggle CLI not found (set KAGGLE_BIN or add it to PATH)")
    return exe


def kernel_id(nb_dir: Path) -> str:
    return json.loads((nb_dir / "kernel-metadata.json").read_text(encoding="utf-8"))["id"]


def ship_code_dataset(kaggle: str, branch: str, sha: str, timeout_min: float = 10) -> None:
    """Upload ``git archive <sha>`` + manifest as a private dataset version (create it on first use)."""
    with tempfile.TemporaryDirectory(prefix="kaggle-code-") as tmp:
        d = Path(tmp)
        git("archive", "--format=tar.gz", "-o", str(d / "repo.tar.gz"), sha)
        (d / "code_manifest.json").write_text(json.dumps({"ref": branch, "sha": sha}) + "\n", encoding="utf-8")
        (d / "dataset-metadata.json").write_text(json.dumps({
            "title": "THE CLAUDERS code", "id": CODE_DATASET, "licenses": [{"name": "CC0-1.0"}],
        }, indent=1) + "\n", encoding="utf-8")
        exists = subprocess.run([kaggle, "datasets", "status", CODE_DATASET], text=True,
                                capture_output=True).stdout.strip().lower() in ("ready", "complete")
        if exists:
            cmd = [kaggle, "datasets", "version", "-p", str(d), "-m", f"{branch} @ {sha[:7]}"]
        else:  # private by default
            cmd = [kaggle, "datasets", "create", "-p", str(d)]
        subprocess.run(cmd, check=True)
    deadline = time.time() + timeout_min * 60
    while True:
        st = subprocess.run([kaggle, "datasets", "status", CODE_DATASET], text=True,
                            capture_output=True).stdout.strip().lower()
        print(f"code dataset status: {st}", flush=True)
        if st in ("ready", "complete"):
            return
        if time.time() > deadline:
            sys.exit("error: code dataset did not become ready in time")
        time.sleep(10)


def wait_for(kaggle: str, kid: str, minutes: float, poll_s: int = 60) -> str:
    deadline = time.time() + minutes * 60
    while True:
        out = subprocess.run([kaggle, "kernels", "status", kid], text=True, capture_output=True).stdout.strip()
        print(f"[{time.strftime('%H:%M:%S')}] {out}", flush=True)
        low = out.lower()
        for state in FINAL_STATES:
            if state in low:
                return state
        if time.time() > deadline:
            return "timeout"
        time.sleep(poll_s)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("branch", help="version branch to release, e.g. victor-v002")
    ap.add_argument("--sha", help="release this exact commit instead of origin/<branch>")
    ap.add_argument("--notebook-dir", type=Path, default=DEFAULT_NOTEBOOK_DIR)
    ap.add_argument("--no-push", action="store_true", help="only rewrite the notebook pin")
    ap.add_argument("--wait", type=float, default=0, metavar="MINUTES",
                    help="poll the kernel status until it finishes (or the timeout expires)")
    args = ap.parse_args()

    if not BRANCH_RE.match(args.branch):
        sys.exit(f"error: invalid branch name '{args.branch}'")
    sha = args.sha or resolve_sha(args.branch)
    if not SHA_RE.match(sha):
        sys.exit("error: --sha must be a full 40-character commit SHA")

    nb_dir = args.notebook_dir.resolve()
    pin_notebook(nb_dir / "runner.ipynb", args.branch, sha)
    print(f"pinned {nb_dir / 'runner.ipynb'} -> {args.branch} @ {sha}")
    if args.no_push:
        print("--no-push: kernel not pushed")
        return 0

    kaggle = kaggle_cmd()
    kid = kernel_id(nb_dir)
    ship_code_dataset(kaggle, args.branch, sha)
    print(f"pushing {kid} ({args.branch} @ {sha[:7]})")
    subprocess.run([kaggle, "kernels", "push", "-p", str(nb_dir)], check=True)
    print("Next: commit the pin (chore(victor): pin runner to "
          f"{args.branch} @ {sha[:7]}). The Kaggle CLI has no version-message option; "
          "the pin is visible in the notebook's config cell and in its log.")
    if args.wait:
        state = wait_for(kaggle, kid, args.wait)
        print(f"final state: {state}")
        return 0 if state == "complete" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
