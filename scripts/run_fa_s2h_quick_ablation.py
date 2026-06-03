#!/usr/bin/env python3
"""Quick FA-S2H ablation matrix with Hydra overrides."""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Case:
    mode: str
    route_terms: str
    run_tag: str


CASES = [
    Case(mode="foa", route_terms="[attn,cls_coupling,rollout]", run_tag="quick_foa"),
    Case(mode="fa_s2h", route_terms="[attn,cls_coupling,rollout]", run_tag="quick_fas2h_all"),
    Case(mode="hybrid", route_terms="[attn,cls_coupling,rollout]", run_tag="quick_hybrid_all"),
    Case(mode="replace_local", route_terms="[attn,cls_coupling,rollout]", run_tag="quick_replace_local_all"),
    Case(mode="fa_s2h", route_terms="[attn]", run_tag="quick_fas2h_attn_only"),
    Case(mode="fa_s2h", route_terms="[cls_coupling]", run_tag="quick_fas2h_cls_only"),
    Case(mode="fa_s2h", route_terms="[rollout]", run_tag="quick_fas2h_rollout_only"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run quick ablation for FOA + FA-S2H modes.")
    parser.add_argument("--output-root", default="foa_attack_output/ablation_quick")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--attack", default="fgsm", choices=["fgsm", "mifgsm", "pgd"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    return parser.parse_args()


def build_command(repo_root: Path, args: argparse.Namespace, case: Case) -> list[str]:
    return [
        args.python,
        str(repo_root / "FOAttack.py"),
        "attack_mode=" + case.mode,
        "blackbox.enable_eval=false",
        "wandb.entity=offline",
        "data.batch_size=" + str(args.batch_size),
        "data.num_samples=" + str(args.num_samples),
        "optim.steps=" + str(args.steps),
        "attack=" + str(args.attack),
        "fas2h.route_terms=" + case.route_terms,
        "data.output=" + str(Path(args.output_root) / case.run_tag),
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
            failures.append((case.run_tag, result.returncode))

    if failures:
        print("\\nFailures:")
        for tag, code in failures:
            print(f"- {tag}: returncode={code}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
