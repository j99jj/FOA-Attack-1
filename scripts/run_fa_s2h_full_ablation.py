#!/usr/bin/env python3
"""Full FA-S2H ablation matrix with Hydra overrides."""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Case:
    mode: str
    lambda_route: float
    topk_ratio: float
    rho: float
    eta_attn: float
    eta_cls: float
    eta_rollout: float

    @property
    def tag(self) -> str:
        return (
            f"full_{self.mode}_lr{self.lambda_route}_k{self.topk_ratio}_r{self.rho}"
            f"_eta{self.eta_attn}-{self.eta_cls}-{self.eta_rollout}"
        ).replace(".", "p")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full ablation for FA-S2H integration.")
    parser.add_argument("--output-root", default="foa_attack_output/ablation_full")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--attack", default="pgd", choices=["fgsm", "mifgsm", "pgd"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    return parser.parse_args()


def build_cases() -> list[Case]:
    modes = ["foa", "fa_s2h", "hybrid", "replace_local"]
    lambdas = [0.1, 0.3]
    topks = [0.2, 0.5]
    rhos = [1.0 / 3.0, 0.5]
    etas = [(1 / 3, 1 / 3, 1 / 3), (0.6, 0.2, 0.2), (0.2, 0.2, 0.6)]
    cases = []
    for mode, lr, topk, rho, eta in itertools.product(modes, lambdas, topks, rhos, etas):
        cases.append(Case(mode, lr, topk, rho, eta[0], eta[1], eta[2]))
    return cases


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
        "fas2h.lambda_route=" + str(case.lambda_route),
        "fas2h.topk_ratio=" + str(case.topk_ratio),
        "fas2h.rho=" + str(case.rho),
        "fas2h.eta_attn=" + str(case.eta_attn),
        "fas2h.eta_cls=" + str(case.eta_cls),
        "fas2h.eta_rollout=" + str(case.eta_rollout),
        "data.output=" + str(Path(args.output_root) / case.tag),
    ]


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    cases = build_cases()
    failures: list[tuple[str, int]] = []
    for case in cases:
        cmd = build_command(repo_root, args, case)
        print("[RUN]", " ".join(cmd))
        if args.dry_run:
            continue
        result = subprocess.run(cmd, cwd=repo_root)
        if result.returncode != 0:
            failures.append((case.tag, result.returncode))

    if failures:
        print("\\nFailures:")
        for tag, code in failures:
            print(f"- {tag}: returncode={code}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
