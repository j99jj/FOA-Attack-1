#!/usr/bin/env python3
"""Move an experiment from active to archive/graveyard with reason tracking."""

from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
from pathlib import Path


VALID_TARGETS = {"archive", "graveyard"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Move an experiment directory into archive or graveyard."
    )
    parser.add_argument("--exp", required=True, help="Path to experiment directory")
    parser.add_argument("--to", required=True, choices=sorted(VALID_TARGETS), help="Destination status")
    parser.add_argument("--reason", required=True, help="Why this experiment is moved")
    parser.add_argument("--root", default=".", help="Repository root (default: current directory)")
    return parser.parse_args()


def append_note(exp_dir: Path, destination: str, reason: str) -> None:
    timestamp = dt.datetime.now(dt.timezone.utc).isoformat()
    note = (
        f"\n## Moved\n"
        f"- time_utc: {timestamp}\n"
        f"- destination: {destination}\n"
        f"- reason: {reason}\n"
        f"- TODO: add final decision notes if needed.\n"
    )

    readme = exp_dir / "README.md"
    if readme.exists():
        with readme.open("a", encoding="utf-8") as f:
            f.write(note)
        return

    archive_note = exp_dir / "archive_note.md"
    with archive_note.open("a", encoding="utf-8") as f:
        f.write("# Archive Note\n")
        f.write(note)


def main() -> int:
    args = parse_args()
    repo_root = Path(args.root).resolve()
    src = (repo_root / args.exp).resolve() if not Path(args.exp).is_absolute() else Path(args.exp).resolve()

    if not src.exists() or not src.is_dir():
        print(f"[ERROR] Experiment directory not found: {src}", file=sys.stderr)
        return 1

    dest_root = repo_root / "experiments" / args.to
    dest_root.mkdir(parents=True, exist_ok=True)
    dest = dest_root / src.name

    if dest.exists():
        print(f"[ERROR] Destination already exists: {dest}", file=sys.stderr)
        return 1

    append_note(src, args.to, args.reason)
    shutil.move(str(src), str(dest))

    print(f"[OK] Moved {src} -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
