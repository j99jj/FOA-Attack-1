#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Case:
    name: str
    overrides: tuple[str, ...]


CASES = [
    Case("FOA", ("attack_mode=foa",)),
    Case("FOA-SH-Hybrid", ("attack_mode=foa_sh", "foash.carrier_type=hybrid")),
    Case("FOA-SH-Random", ("attack_mode=foa_sh", "foash.carrier_type=random")),
    Case("FA-S2H-Inj", ("attack_mode=fa_s2h", "fas2h.lambda_route=0")),
    Case("FA-S2H-Full", ("attack_mode=fa_s2h",)),
    Case("FOA+FA-S2H", ("attack_mode=hybrid",)),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase B MVP runner.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--output-root", default="./outputs/runs")
    parser.add_argument("--run-name", default="phaseB_mvp")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def build_command(repo_root: Path, args: argparse.Namespace, case: Case) -> list[str]:
    run_name = f"{args.run_name}_{case.name.replace(' ', '_')}" if args.run_name else case.name.replace(" ", "_")
    return [
        args.python,
        str(repo_root / "FOAttack.py"),
        "optim.epsilon=16",
        "optim.steps=" + str(args.steps),
        "data.num_samples=" + str(args.num_samples),
        "data.batch_size=1",
        "model.device=cuda:0",
        "model.backbone=[B16,B32,Laion]",
        "foash.topk_ratio=0.2",
        "fas2h.topk_ratio=0.2",
        "wandb.entity=offline",
        "output.run_root=" + str(args.output_root),
        "output.phase=attack",
        "output.run_name=" + run_name,
        *case.overrides,
    ]


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    failures: list[tuple[str, int]] = []
    for case in CASES:
        cmd = build_command(repo_root, args, case)
        print("[RUN]", " ".join(cmd))
        if args.dry_run:
            continue
        result = subprocess.run(cmd, cwd=repo_root)
        if result.returncode != 0:
            failures.append((case.name, result.returncode))

    if failures:
        print("\nFailures:")
        for name, code in failures:
            print(f"- {name}: returncode={code}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
