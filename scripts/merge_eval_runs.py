#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def save_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge split evaluation runs into one evalmerge run directory.")
    parser.add_argument("--out", required=True, help="Output merged run directory")
    parser.add_argument("run_dirs", nargs="+", help="Input run directories to merge")
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    input_dirs = [Path(run_dir).resolve() for run_dir in args.run_dirs]

    if len(input_dirs) < 2:
        raise SystemExit("Need at least two input run directories to merge.")

    out_results = out_dir / "results"
    out_adv_dir = out_dir / "artifacts" / "adv_images" / "nips17"
    out_logs = out_dir / "logs"
    out_results.mkdir(parents=True, exist_ok=True)
    out_adv_dir.mkdir(parents=True, exist_ok=True)
    out_logs.mkdir(parents=True, exist_ok=True)

    merged_records: list[dict[str, Any]] = []
    step_logs_path = out_results / "step_logs.jsonl"
    if step_logs_path.exists():
        step_logs_path.unlink()

    for run_dir in input_dirs:
        records_path = run_dir / "results" / "per_image_results.jsonl"
        if not records_path.exists():
            raise FileNotFoundError(f"Missing {records_path}")

        records = load_jsonl(records_path)
        for record in records:
            adv_path = Path(str(record.get("adv_path", "")))
            if not adv_path.exists():
                raise FileNotFoundError(f"Missing adversarial image: {adv_path}")
            dst_adv = out_adv_dir / adv_path.name
            if not dst_adv.exists():
                shutil.copy2(adv_path, dst_adv)
            try:
                record["adv_path"] = str(dst_adv.relative_to(Path.cwd()))
            except ValueError:
                record["adv_path"] = str(dst_adv)
            merged_records.append(record)

        src_step_logs = run_dir / "results" / "step_logs.jsonl"
        if src_step_logs.exists():
            with src_step_logs.open("r", encoding="utf-8") as src, step_logs_path.open("a", encoding="utf-8") as dst:
                shutil.copyfileobj(src, dst)

    merged_records.sort(key=lambda item: int(item.get("index", 10**9)))
    seen_indices: set[int] = set()
    for record in merged_records:
        idx = int(record.get("index", -1))
        if idx in seen_indices:
            raise ValueError(f"Duplicate index detected while merging: {idx}")
        seen_indices.add(idx)

    if len(merged_records) != 50:
        print(f"Warning: merged record count is {len(merged_records)}, not 50.")

    save_jsonl(out_results / "per_image_results.jsonl", merged_records)

    attack_results = {
        "merged_from": [str(path) for path in input_dirs],
        "num_records": len(merged_records),
        "indices": [int(record.get("index", -1)) for record in merged_records],
    }
    with (out_results / "attack_results.json").open("w", encoding="utf-8") as handle:
        json.dump(attack_results, handle, ensure_ascii=False, indent=2)

    summary = {
        "merged_from": [str(path) for path in input_dirs],
        "merged_record_count": len(merged_records),
        "index_min": min((int(record.get("index", -1)) for record in merged_records), default=-1),
        "index_max": max((int(record.get("index", -1)) for record in merged_records), default=-1),
        "carrier_type": merged_records[0].get("carrier_type", "") if merged_records else "",
        "attack_mode": merged_records[0].get("attack_mode", "") if merged_records else "",
    }
    with (out_results / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    with (out_results / "summary.csv").open("w", encoding="utf-8") as handle:
        handle.write("index,source_path,target_path,adv_path,carrier_type,attack_mode\n")
        for record in merged_records:
            handle.write(
                f"{record.get('index','')},{record.get('source_path','')},{record.get('target_path','')},"
                f"{record.get('adv_path','')},{record.get('carrier_type','')},{record.get('attack_mode','')}\n"
            )

    first_run_config = input_dirs[0] / "run_config.yaml"
    if first_run_config.exists():
        shutil.copy2(first_run_config, out_dir / "run_config.yaml")

    run_meta = {
        "merged": True,
        "input_run_dirs": [str(path) for path in input_dirs],
    }
    with (out_dir / "run_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(run_meta, handle, ensure_ascii=False, indent=2)

    combined_log = out_logs / "combined.log"
    with combined_log.open("w", encoding="utf-8") as handle:
        handle.write("Merged run directories:\n")
        for path in input_dirs:
            handle.write(f"{path}\n")

    print(f"Merged {len(input_dirs)} runs into {out_dir}")
    print(f"Records: {len(merged_records)}")


if __name__ == "__main__":
    main()
