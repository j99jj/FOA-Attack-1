#!/usr/bin/env python3
"""Print a concise summary for one experiment directory."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize one experiment directory.")
    parser.add_argument("--exp", required=True, help="Path to experiment directory")
    parser.add_argument("--root", default=".", help="Repository root (default: current directory)")
    return parser.parse_args()


def read_text_if_exists(path: Path) -> str:
    if not path.exists():
        return "(missing)"
    return path.read_text(encoding="utf-8", errors="replace").strip()


def last_csv_row(path: Path) -> str:
    if not path.exists():
        return "(missing)"
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
    except Exception as exc:
        return f"(unreadable: {exc})"

    if len(rows) <= 1:
        return "(no data rows)"

    header = rows[0]
    last = rows[-1]
    pairs = []
    for idx, col in enumerate(header[: min(len(header), len(last), 8)]):
        pairs.append(f"{col}={last[idx]}")
    return ", ".join(pairs)


def jsonl_line_count(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="replace") as f:
        return sum(1 for _ in f)


def main() -> int:
    args = parse_args()
    repo_root = Path(args.root).resolve()
    exp_dir = (repo_root / args.exp).resolve() if not Path(args.exp).is_absolute() else Path(args.exp).resolve()

    if not exp_dir.exists() or not exp_dir.is_dir():
        print(f"[ERROR] Experiment directory not found: {exp_dir}")
        return 1

    print(f"Experiment: {exp_dir}")
    print("=" * 80)

    readme = read_text_if_exists(exp_dir / "README.md")
    summary_raw = read_text_if_exists(exp_dir / "summary.json")
    git_commit = read_text_if_exists(exp_dir / "git_commit.txt")
    data_version = read_text_if_exists(exp_dir / "data_version.txt")
    failures = read_text_if_exists(exp_dir / "failures.md")

    print("git_commit.txt:")
    print(git_commit)
    print("\ndata_version.txt:")
    print(data_version)

    print("\nsummary.json:")
    try:
        summary_json = json.loads(summary_raw) if summary_raw != "(missing)" else {}
        print(json.dumps(summary_json, ensure_ascii=False, indent=2))
    except Exception:
        print(summary_raw)

    print("\nREADME.md (first 30 lines):")
    for line in readme.splitlines()[:30]:
        print(line)

    print("\nfailures.md (first 30 lines):")
    for line in failures.splitlines()[:30]:
        print(line)

    metrics_csv = exp_dir / "metrics.csv"
    print("\nmetrics.csv last row:")
    print(last_csv_row(metrics_csv))

    for name in ("captions.jsonl", "judge_scores.jsonl"):
        path = exp_dir / name
        if path.exists():
            try:
                n = jsonl_line_count(path)
                print(f"{name}: exists, lines={n}")
            except Exception as exc:
                print(f"{name}: exists, unreadable ({exc})")
        else:
            print(f"{name}: missing")

    # TODO: optionally add markdown report output mode.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
