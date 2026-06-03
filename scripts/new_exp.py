#!/usr/bin/env python3
"""Create a reproducible experiment scaffold under experiments/active/."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a new experiment directory with reproducibility metadata."
    )
    parser.add_argument("--name", required=True, help="Short experiment name, e.g. fas2h_clip3_topk32_seed42")
    parser.add_argument("--config", required=True, help="Path to config file that will be copied into the experiment")
    parser.add_argument("--data-version", default="unknown", help="Data version identifier")
    parser.add_argument("--seed", type=int, required=True, help="Random seed used for this experiment")
    parser.add_argument(
        "--command",
        default="",
        help="Optional exact command string to store in command.sh",
    )
    parser.add_argument(
        "--root",
        default=".",
        help="Repository root (default: current directory)",
    )
    return parser.parse_args()


def get_git_commit(repo_root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main() -> int:
    args = parse_args()
    repo_root = Path(args.root).resolve()
    config_src = (repo_root / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)

    if not config_src.exists():
        print(f"[ERROR] Config not found: {config_src}", file=sys.stderr)
        return 1
    if not config_src.is_file():
        print(f"[ERROR] Config path is not a file: {config_src}", file=sys.stderr)
        return 1

    date_prefix = dt.datetime.now().strftime("%Y%m%d")
    exp_name = f"{date_prefix}_{args.name}"
    exp_dir = repo_root / "experiments" / "active" / exp_name

    if exp_dir.exists():
        print(f"[ERROR] Experiment directory already exists: {exp_dir}", file=sys.stderr)
        return 1

    exp_dir.mkdir(parents=True, exist_ok=False)
    (exp_dir / "logs").mkdir(parents=True, exist_ok=True)

    git_commit = get_git_commit(repo_root)
    created_at = dt.datetime.now(dt.timezone.utc).isoformat()

    shutil.copy2(config_src, exp_dir / "config.yaml")

    command_str = args.command.strip() or (
        f"python FOAttack.py attack_mode=foa seed={args.seed} "
        f"data.output=./foa_attack_output/{exp_name}"
    )

    command_sh = "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "",
            "# Exact command for this experiment.",
            command_str,
            "",
            "# TODO: update command options if rerunning with changed settings.",
        ]
    )
    write_text(exp_dir / "command.sh", command_sh)

    write_text(exp_dir / "git_commit.txt", git_commit + "\n")

    data_version_txt = "\n".join(
        [
            f"data_version: {args.data_version}",
            f"created_at_utc: {created_at}",
            f"git_commit: {git_commit}",
            f"seed: {args.seed}",
            "",
            "# TODO: replace data_version with immutable dataset tag/hash when available.",
        ]
    )
    write_text(exp_dir / "data_version.txt", data_version_txt + "\n")

    readme_md = "\n".join(
        [
            f"# Experiment {exp_name}",
            "",
            "## Purpose",
            "",
            "- TODO: describe experiment goal.",
            "",
            "## Key Changes",
            "",
            "- TODO: list key differences from baseline.",
            "",
            "## Current Conclusion",
            "",
            "- TBD: fill after first run.",
            "",
            "## Reproducibility",
            "",
            "- Config: `config.yaml`",
            "- Command: `command.sh`",
            "- Commit: `git_commit.txt`",
            "- Data version: `data_version.txt`",
            "",
        ]
    )
    write_text(exp_dir / "README.md", readme_md)

    failures_md = "\n".join(
        [
            "# Failures",
            "",
            "Use one section per failure event.",
            "",
            "## Entry Template",
            "",
            "- Time:",
            "- Stage:",
            "- Command:",
            "- Error:",
            "- Suspected cause:",
            "- Action taken:",
            "- Status: open / fixed / wontfix",
            "",
            "## TODO / TBD",
            "",
            "- TODO: add entries when failures happen.",
        ]
    )
    write_text(exp_dir / "failures.md", failures_md + "\n")

    summary = {
        "name": exp_name,
        "status": "active",
        "seed": args.seed,
        "data_version": args.data_version,
        "git_commit": git_commit,
        "created_at_utc": created_at,
        "metrics": {},
        "notes": "",
        "tags": [],
    }
    write_text(exp_dir / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    # Keep command file executable for direct reruns.
    (exp_dir / "command.sh").chmod(0o755)

    print(f"[OK] Created experiment scaffold: {exp_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
