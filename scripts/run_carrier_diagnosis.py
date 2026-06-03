#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from FOAttack import BACKBONE_MAP, iter_paired_samples
from attacks import FAS2HObjective, FOASHObjective
from config_schema import MainConfig
from run_utils import append_jsonl, create_run_context


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Carrier diagnosis without adversarial optimization.")
    parser.add_argument("--config", default="config/ensemble_3models_100.yaml")
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--topk-ratio", type=float, default=0.2)
    parser.add_argument("--output-root", default="")
    parser.add_argument("--run-name", default="carrier_diagnosis")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_cfg(repo_root: Path, args: argparse.Namespace) -> MainConfig:
    cfg = OmegaConf.structured(MainConfig())
    file_cfg = OmegaConf.load(repo_root / args.config)
    if "defaults" in file_cfg:
        del file_cfg["defaults"]
    cfg = OmegaConf.merge(cfg, file_cfg)
    cfg.data.num_samples = args.num_samples
    cfg.foash.topk_ratio = args.topk_ratio
    cfg.fas2h.topk_ratio = args.topk_ratio
    if args.output_root:
        cfg.output.run_root = args.output_root
    cfg.output.phase = "diagnosis"
    cfg.output.run_name = args.run_name
    return cfg


def load_models(cfg: MainConfig):
    models = []
    for backbone_name in cfg.model.backbone:
        model_class = BACKBONE_MAP[backbone_name]
        models.append(model_class().eval().to(cfg.model.device).requires_grad_(False))
    return models


def _mean_heads(attn: torch.Tensor) -> torch.Tensor:
    return attn.mean(dim=1) if attn.dim() == 4 else attn


def _cls_to_patch_attention(attn: torch.Tensor) -> torch.Tensor:
    return _mean_heads(attn)[:, 0, 1:]


def _normalize(scores: torch.Tensor) -> torch.Tensor:
    min_vals = scores.amin(dim=1, keepdim=True)
    max_vals = scores.amax(dim=1, keepdim=True)
    return (scores - min_vals) / (max_vals - min_vals).clamp_min(1e-12)


def _patch_score(tokens: torch.Tensor, final_cls: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(
        F.normalize(tokens, dim=-1),
        F.normalize(final_cls, dim=-1).unsqueeze(1).expand_as(tokens),
        dim=-1,
    )


def _topk_indices(scores: torch.Tensor, ratio: float) -> torch.Tensor:
    k = max(1, int(math.floor(float(ratio) * scores.shape[1])))
    return torch.topk(scores, k=k, dim=1).indices


def _encode_indices(layer: int, idx: torch.Tensor) -> List[str]:
    return [f"{layer}:{int(i)}" for i in idx.detach().cpu().tolist()]


def _jaccard(set_a: List[str], set_b: List[str]) -> Dict[str, float | int]:
    a = set(set_a)
    b = set(set_b)
    inter = len(a & b)
    union = len(a | b)
    return {
        "intersection_count": inter,
        "union_count": union,
        "jaccard": float(inter / union) if union else 0.0,
        "overlap_ratio_a": float(inter / len(a)) if a else 0.0,
        "overlap_ratio_b": float(inter / len(b)) if b else 0.0,
    }


def _fa_s2h_single_penult(src_feat, ratio: float) -> torch.Tensor:
    penult_layer = max(1, src_feat.num_layers - 1)
    tokens = src_feat.patch_tokens_by_layer[penult_layer]
    cls_tokens = src_feat.cls_tokens_by_layer[penult_layer]
    final_cls = src_feat.final_cls.detach()
    attn = _cls_to_patch_attention(src_feat.attentions_by_layer[penult_layer])
    score = (attn + _patch_score(tokens, cls_tokens) + _patch_score(tokens, final_cls)) / 3.0
    return _topk_indices(score, ratio)


def main() -> int:
    args = parse_args()
    os.chdir(REPO_ROOT)
    cfg = load_cfg(REPO_ROOT, args)
    if args.dry_run:
        print("[DRY-RUN] config:", args.config)
        print("[DRY-RUN] num_samples:", args.num_samples)
        print("[DRY-RUN] topk_ratio:", args.topk_ratio)
        print("[DRY-RUN] pairing: reuse FOAttack zip(source_loader, target_loader)")
        print("[DRY-RUN] methods: random, attention_only, patchscore_only, hybrid, fa_s2h, fa_s2h_single_penult")
        print("[DRY-RUN] output_root:", cfg.output.run_root)
        return 0

    models = load_models(cfg)
    run_context = create_run_context(cfg, "diagnosis", "carrier_diagnosis", args.run_name)
    carrier_jsonl = run_context.diagnostics_dir / "carrier_scores.jsonl"
    overlap_csv = run_context.diagnostics_dir / "carrier_overlap.csv"
    summary_json = run_context.results_dir / "summary.json"

    overlap_rows: List[Dict[str, object]] = []
    per_image_count = 0
    for image_idx, (x_src, src_path, x_tgt, tgt_path) in enumerate(iter_paired_samples(cfg)):
        x_src = x_src.to(cfg.model.device)
        x_tgt = x_tgt.to(cfg.model.device)
        fa_obj = FAS2HObjective(models=models, cfg=cfg.fas2h, device=cfg.model.device)
        fa_obj.precompute_banks(x_src, x_tgt)

        foash_by_type: Dict[str, FOASHObjective] = {}
        for carrier_type in ("random", "attention_only", "patchscore_only", "hybrid"):
            cfg.foash.carrier_type = carrier_type
            obj = FOASHObjective(models=models, cfg=cfg.foash, device=cfg.model.device)
            obj.precompute_banks(x_src, x_tgt)
            foash_by_type[carrier_type] = obj

        for model_idx, model in enumerate(models):
            src_feat = model.multilevel_features(x_src)
            penult_layer = max(1, src_feat.num_layers - 1)
            penult_tokens = src_feat.patch_tokens_by_layer[penult_layer]
            final_cls = src_feat.final_cls.detach()
            penult_attn = _cls_to_patch_attention(src_feat.attentions_by_layer[src_feat.num_layers])
            penult_ps = _patch_score(penult_tokens, final_cls)
            methods: Dict[str, List[str]] = {}

            for carrier_type, obj in foash_by_type.items():
                bank = obj.model_banks[model_idx]
                assert bank.source_indices is not None
                methods[carrier_type] = _encode_indices(penult_layer, bank.source_indices[0])
                append_jsonl(
                    carrier_jsonl,
                    {
                        "image_index": image_idx,
                        "model_name": cfg.model.backbone[model_idx],
                        "image_path": src_path,
                        "target_path": tgt_path,
                        "method": carrier_type,
                        "topk_ratio": args.topk_ratio,
                        "layer_setting": f"penult:{penult_layer}",
                        "mean_attn": float(penult_attn.mean().item()),
                        "mean_patchscore": float(penult_ps.mean().item()),
                        "carrier_indices": methods[carrier_type],
                        "carrier_count": len(methods[carrier_type]),
                    },
                )

            fa_multi: List[str] = []
            fa_diag = fa_obj.collect_source_diagnostics()[model_idx]
            for ell, idx_list in fa_diag.items():
                if idx_list:
                    fa_multi.extend([f"{ell}:{int(i)}" for i in idx_list[0]])
            methods["fa_s2h"] = fa_multi
            append_jsonl(
                carrier_jsonl,
                {
                    "image_index": image_idx,
                    "model_name": cfg.model.backbone[model_idx],
                    "image_path": src_path,
                    "target_path": tgt_path,
                    "method": "fa_s2h",
                    "topk_ratio": args.topk_ratio,
                    "layer_setting": "multi_shallow",
                    "mean_attn": float(penult_attn.mean().item()),
                    "mean_patchscore": float(penult_ps.mean().item()),
                    "carrier_indices": fa_multi,
                    "carrier_count": len(fa_multi),
                },
            )

            single_penult = _fa_s2h_single_penult(src_feat, args.topk_ratio)
            methods["fa_s2h_single_penult"] = _encode_indices(penult_layer, single_penult[0])
            append_jsonl(
                carrier_jsonl,
                {
                    "image_index": image_idx,
                    "model_name": cfg.model.backbone[model_idx],
                    "image_path": src_path,
                    "target_path": tgt_path,
                    "method": "fa_s2h_single_penult",
                    "topk_ratio": args.topk_ratio,
                    "layer_setting": f"penult:{penult_layer}",
                    "mean_attn": float(penult_attn.mean().item()),
                    "mean_patchscore": float(penult_ps.mean().item()),
                    "carrier_indices": methods["fa_s2h_single_penult"],
                    "carrier_count": len(methods["fa_s2h_single_penult"]),
                },
            )

            method_names = list(methods.keys())
            for idx_a, name_a in enumerate(method_names):
                for name_b in method_names[idx_a + 1 :]:
                    row = {
                        "image_index": image_idx,
                        "model_name": cfg.model.backbone[model_idx],
                        "image_path": src_path,
                        "target_path": tgt_path,
                        "method_a": name_a,
                        "method_b": name_b,
                    }
                    row.update(_jaccard(methods[name_a], methods[name_b]))
                    overlap_rows.append(row)

            per_image_count += 1

    if overlap_rows:
        with open(overlap_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(overlap_rows[0].keys()))
            writer.writeheader()
            writer.writerows(overlap_rows)

    summary = {
        "num_pairs_processed": per_image_count,
        "num_overlap_rows": len(overlap_rows),
        "topk_ratio": args.topk_ratio,
        "methods": ["random", "attention_only", "patchscore_only", "hybrid", "fa_s2h", "fa_s2h_single_penult"],
        "run_dir": str(run_context.run_dir),
    }
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved diagnosis run: {run_context.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
