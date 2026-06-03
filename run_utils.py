from __future__ import annotations

import csv
import json
import os
import socket
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List

import torch
from omegaconf import OmegaConf

from utils import ensure_dir


@dataclass
class RunContext:
    run_dir: Path
    logs_dir: Path
    results_dir: Path
    diagnostics_dir: Path
    adv_dir: Path
    heatmaps_dir: Path
    combined_log_path: Path
    legacy_adv_dir: Path
    legacy_result_dir: Path


def _safe_slug(value: str) -> str:
    clean = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value.strip())
    return clean or "run"


def _git_commit(cwd: str) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", cwd, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return ""


def create_run_context(cfg: Any, phase: str, method_or_group: str, run_name: str) -> RunContext:
    timestamp = datetime.utcnow().strftime("%Y-%m-%d_%H%M%S")
    slug = _safe_slug(run_name or "default")
    method = _safe_slug(method_or_group)
    run_dir = Path(cfg.output.run_root) / f"{timestamp}_{_safe_slug(phase)}_{method}_{slug}"
    logs_dir = run_dir / "logs"
    results_dir = run_dir / "results"
    diagnostics_dir = run_dir / "diagnostics"
    artifacts_dir = run_dir / "artifacts"
    adv_dir = artifacts_dir / "adv_images"
    heatmaps_dir = artifacts_dir / "heatmaps"

    for path in (logs_dir, results_dir, diagnostics_dir, adv_dir, heatmaps_dir):
        ensure_dir(str(path))

    meta = {
        "timestamp": timestamp,
        "command": " ".join(sys.argv),
        "cwd": os.getcwd(),
        "hostname": socket.gethostname(),
        "cuda_device": str(getattr(cfg.model, "device", "")),
        "phase": phase,
        "attack_mode": str(getattr(cfg, "attack_mode", "")),
        "carrier_type": str(getattr(getattr(cfg, "foash", None), "carrier_type", "")),
        "surrogate_backbones": list(getattr(cfg.model, "backbone", [])),
        "evaluator": str(getattr(cfg.blackbox, "model_name", "")),
        "seed": int(getattr(cfg, "seed", 0)),
        "git_commit": _git_commit(os.getcwd()),
    }

    with open(run_dir / "run_config.yaml", "w", encoding="utf-8") as f:
        f.write(OmegaConf.to_yaml(cfg))
    with open(run_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    legacy_adv_dir = Path(cfg.data.output) / "adv_images" / str(getattr(cfg, "attack_mode", ""))
    legacy_result_dir = Path(cfg.data.output) / "results" / str(getattr(cfg, "attack_mode", ""))
    ensure_dir(str(legacy_adv_dir))
    ensure_dir(str(legacy_result_dir))

    return RunContext(
        run_dir=run_dir,
        logs_dir=logs_dir,
        results_dir=results_dir,
        diagnostics_dir=diagnostics_dir,
        adv_dir=adv_dir,
        heatmaps_dir=heatmaps_dir,
        combined_log_path=logs_dir / "combined.log",
        legacy_adv_dir=legacy_adv_dir,
        legacy_result_dir=legacy_result_dir,
    )


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_summary_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows_list = list(rows)
    if not rows_list:
        return
    fieldnames: List[str] = []
    for row in rows_list:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows_list:
            writer.writerow(row)


def write_text_log(path: Path, lines: Iterable[str]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for line in lines:
            f.write(line.rstrip("\n") + "\n")


def detect_runtime_device() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(torch.cuda.current_device())
    return "cpu"
