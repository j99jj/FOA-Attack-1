#!/usr/bin/env python3
"""Find experiments across active/archive/graveyard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


STATUSES = ("active", "archive", "graveyard")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search experiment directories.")
    parser.add_argument("--keyword", default="", help="Substring match on experiment directory name")
    parser.add_argument("--date", default="", help="Date prefix match, e.g. 20260526")
    parser.add_argument("--status", default="", choices=["", *STATUSES], help="Filter by status")
    parser.add_argument("--metric", default="", help="Metric key to display if present in summary.json metrics")
    parser.add_argument("--root", default=".", help="Repository root (default: current directory)")
    return parser.parse_args()


def iter_exp_dirs(repo_root: Path, status_filter: str) -> Iterable[tuple[str, Path]]:
    statuses = [status_filter] if status_filter else list(STATUSES)
    for status in statuses:
        base = repo_root / "experiments" / status
        if not base.exists():
            continue
        for child in sorted(base.iterdir()):
            if child.is_dir() and child.name != "_template":
                yield status, child


def parse_summary_metric(exp_dir: Path, metric_key: str) -> str:
    summary_path = exp_dir / "summary.json"
    if not summary_path.exists():
        return "-"
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return "invalid_summary"

    metrics = data.get("metrics", {})
    if not metric_key:
        if isinstance(metrics, dict) and metrics:
            pairs = [f"{k}={metrics[k]}" for k in sorted(metrics.keys())[:3]]
            return ", ".join(pairs)
        return "-"

    if isinstance(metrics, dict) and metric_key in metrics:
        return str(metrics[metric_key])
    return "-"


def main() -> int:
    args = parse_args()
    repo_root = Path(args.root).resolve()

    rows = []
    for status, exp_dir in iter_exp_dirs(repo_root, args.status):
        name = exp_dir.name
        if args.keyword and args.keyword.lower() not in name.lower():
            continue
        if args.date and not name.startswith(args.date):
            continue
        metric_val = parse_summary_metric(exp_dir, args.metric)
        rows.append((status, name, metric_val, str(exp_dir.relative_to(repo_root))))

    if not rows:
        print("No experiments matched.")
        return 0

    print("status\tname\tmetric\tpath")
    for status, name, metric_val, rel_path in rows:
        print(f"{status}\t{name}\t{metric_val}\t{rel_path}")

    # TODO: optionally support richer query filters if needed.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
