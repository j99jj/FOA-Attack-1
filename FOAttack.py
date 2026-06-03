import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import hydra
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
import wandb
from omegaconf import OmegaConf
from torch import nn
from tqdm import tqdm

from attacks import FAS2HObjective, FOASHObjective
from config_schema import MainConfig
from run_utils import append_jsonl, create_run_context, detect_runtime_device, write_summary_csv, write_text_log
from surrogates import (
    ClipB16FeatureExtractor,
    ClipB32FeatureExtractor,
    ClipL336FeatureExtractor,
    ClipLaionFeatureExtractor,
    EnsembleFeatureExtractor_ot,
    EnsembleFeatureLoss_OT_foa_attack,
)
from utils import ensure_dir, setup_wandb


BACKBONE_MAP = {
    "L336": ClipL336FeatureExtractor,
    "B16": ClipB16FeatureExtractor,
    "B32": ClipB32FeatureExtractor,
    "Laion": ClipLaionFeatureExtractor,
}


class ImageFolderWithPaths(torchvision.datasets.ImageFolder):
    def __getitem__(self, index):
        original_tuple = super().__getitem__(index)
        path, _ = self.samples[index]
        return original_tuple + (path,)


def to_tensor(pic):
    mode_to_nptype = {"I": np.int32, "I;16": np.int16, "F": np.float32}
    img = torch.from_numpy(np.array(pic, mode_to_nptype.get(pic.mode, np.uint8), copy=True))
    img = img.view(pic.size[1], pic.size[0], len(pic.getbands()))
    img = img.permute((2, 0, 1)).contiguous()
    return img.to(dtype=torch.get_default_dtype())


def build_transform(cfg: MainConfig):
    return transforms.Compose(
        [
            transforms.Resize(cfg.model.input_res, interpolation=torchvision.transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(cfg.model.input_res),
            transforms.Lambda(lambda img: img.convert("RGB")),
            transforms.Lambda(lambda img: to_tensor(img)),
        ]
    )


def build_paired_dataloaders(cfg: MainConfig):
    transform_fn = build_transform(cfg)
    clean_data = ImageFolderWithPaths(cfg.data.cle_data_path, transform=transform_fn)
    target_data = ImageFolderWithPaths(cfg.data.tgt_data_path, transform=transform_fn)
    data_loader_imagenet = torch.utils.data.DataLoader(clean_data, batch_size=cfg.data.batch_size, shuffle=False)
    data_loader_target = torch.utils.data.DataLoader(target_data, batch_size=cfg.data.batch_size, shuffle=False)
    return data_loader_imagenet, data_loader_target


def iter_paired_samples(cfg: MainConfig) -> Iterable[Tuple[torch.Tensor, str, torch.Tensor, str]]:
    data_loader_imagenet, data_loader_target = build_paired_dataloaders(cfg)
    skip_samples = max(0, int(getattr(cfg.data, "skip_samples", 0)))
    emitted = 0
    seen = 0
    for (image_org, _, path_org), (image_tgt, _, path_tgt) in zip(data_loader_imagenet, data_loader_target):
        batch_size = image_org.shape[0]
        for b in range(batch_size):
            if seen < skip_samples:
                seen += 1
                continue
            if emitted >= int(cfg.data.num_samples):
                return
            yield image_org[b : b + 1], path_org[b], image_tgt[b : b + 1], path_tgt[b]
            emitted += 1
            seen += 1


def tensor_scalar(x: Any, device: torch.device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x
    return torch.tensor(float(x), device=device)


def tensor_float(x: Any) -> float:
    if isinstance(x, torch.Tensor):
        return float(x.detach().cpu().item())
    return float(x)


def summarize_curve(values: List[float]) -> Dict[str, float | int]:
    if not values:
        return {"start": 0.0, "end": 0.0, "min": 0.0, "max": 0.0, "steps": 0}
    return {
        "start": float(values[0]),
        "end": float(values[-1]),
        "min": float(min(values)),
        "max": float(max(values)),
        "steps": int(len(values)),
    }


def get_models_ot_with_cluster(cfg: MainConfig, cluster_number: int):
    if not cfg.model.ensemble and len(cfg.model.backbone) > 1:
        raise ValueError("When ensemble=False, only one backbone can be specified")

    models = []
    for backbone_name in cfg.model.backbone:
        if backbone_name not in BACKBONE_MAP:
            raise ValueError(f"Unknown backbone: {backbone_name}")
        model_class = BACKBONE_MAP[backbone_name]
        model = model_class().eval().to(cfg.model.device).requires_grad_(False)
        models.append(model)

    if cfg.model.ensemble:
        ensemble_extractor = EnsembleFeatureExtractor_ot(models, cluster_number=cluster_number)
    else:
        raise ValueError("FOA path currently expects ensemble=True")

    ensemble_loss = EnsembleFeatureLoss_OT_foa_attack(models, cluster_number=cluster_number)
    return ensemble_extractor, models, ensemble_loss


def save_adv_image(adv_image_tensor: torch.Tensor, path_org: str, out_dir: str) -> str:
    folder = os.path.basename(os.path.dirname(path_org))
    name = os.path.basename(path_org)
    name_noext = os.path.splitext(name)[0]
    target_dir = os.path.join(out_dir, folder)
    ensure_dir(target_dir)
    save_path = os.path.join(target_dir, name_noext + ".png")
    torchvision.utils.save_image(adv_image_tensor, save_path)
    return save_path


def compute_foa_components(
    cfg: MainConfig,
    ensemble_extractor: nn.Module,
    ensemble_loss: nn.Module,
    source_crop: nn.Module,
    target_crop: nn.Module,
    image_tgt: torch.Tensor,
    adv_image: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    with torch.no_grad():
        ensemble_loss.set_ground_truth(target_crop(image_tgt))

    full_features, full_local = ensemble_extractor(adv_image)
    if hasattr(ensemble_loss, "compute_global_only"):
        global_score = ensemble_loss.compute_global_only(full_features)
    else:
        global_score = ensemble_loss(full_features, full_local)

    foa_input = source_crop(adv_image) if cfg.model.use_source_crop else adv_image
    adv_features, adv_features_local = ensemble_extractor(foa_input)

    if hasattr(ensemble_loss, "compute_components"):
        components = ensemble_loss.compute_components(adv_features, adv_features_local)
        local_score = tensor_scalar(components.get("foa_local_score", 0.0), adv_image.device)
        foa_score = tensor_scalar(components.get("foa_score", components.get("total_score", 0.0)), adv_image.device)
    else:
        foa_score = ensemble_loss(adv_features, adv_features_local)
        local_score = torch.zeros_like(foa_score)

    return {
        "foa_global_score": tensor_scalar(global_score, adv_image.device),
        "foa_local_score": local_score,
        "foa_score": foa_score,
    }


def _zero_method_scores(device: torch.device) -> Dict[str, Any]:
    zero = torch.zeros((), device=device)
    return {
        "sh_score": zero,
        "route_score": zero,
        "foa_sh_aux_score": zero,
        "inj_score": zero,
        "anchor_score": zero,
        "fa_s2h_score": zero,
        "source_carrier_count": 0,
        "target_evidence_count": 0,
        "carrier_type": "",
        "surrogate_weighting_mode": "",
        "shallow_layers_used": [],
        "route_terms_used": [],
        "target_evidence_mode": "",
        "topk": 0,
        "mean_attn_all_patches": zero,
        "mean_patchscore_all_patches": zero,
        "mean_attn_selected_carriers": zero,
        "mean_patchscore_selected_carriers": zero,
        "penult_layer": [],
        "final_attn_index": [],
    }


def dispatch_total_score(cfg: MainConfig, mode: str, foa: Dict[str, torch.Tensor], method_scores: Dict[str, Any]) -> torch.Tensor:
    foa_score = foa["foa_score"]
    foa_global = foa["foa_global_score"]
    sh_score = tensor_scalar(method_scores.get("sh_score", 0.0), foa_score.device)
    route_score = tensor_scalar(method_scores.get("route_score", 0.0), foa_score.device)
    fas2h_score = tensor_scalar(method_scores.get("fa_s2h_score", 0.0), foa_score.device)

    if mode == "foa":
        return foa_score
    if mode == "foa_sh":
        return foa_score + float(cfg.foash.lambda_sh) * sh_score + float(cfg.foash.lambda_route) * route_score
    if mode == "fa_s2h":
        return fas2h_score
    if mode == "hybrid":
        return float(cfg.fas2h.lambda_foa) * foa_score + float(cfg.fas2h.lambda_fa_s2h) * fas2h_score
    if mode == "replace_local":
        return foa_global + float(cfg.fas2h.lambda_fa_s2h) * fas2h_score
    raise ValueError(f"Unknown attack_mode: {mode}")


def optimize_single_image(
    cfg: MainConfig,
    models: List[nn.Module],
    ensemble_extractor: nn.Module,
    ensemble_loss: nn.Module,
    source_crop: nn.Module,
    target_crop: nn.Module,
    image_org: torch.Tensor,
    image_tgt: torch.Tensor,
) -> Tuple[torch.Tensor, List[Dict[str, Any]], Dict[str, Dict[str, float | int]], Dict[str, Any]]:
    mode = str(cfg.attack_mode)
    delta = torch.zeros_like(image_org, requires_grad=True)
    momentum = torch.zeros_like(image_org)
    optimizer = torch.optim.Adam([delta], lr=float(cfg.optim.alpha)) if cfg.attack == "pgd" else None

    foash_obj: Optional[FOASHObjective] = None
    fas2h_obj: Optional[FAS2HObjective] = None

    mode_needs_foash = mode in {"foa_sh"}
    mode_needs_fas2h = mode in {"fa_s2h", "hybrid", "replace_local"}

    if mode_needs_foash:
        foash_obj = FOASHObjective(models=models, cfg=cfg.foash, device=cfg.model.device)
        foash_obj.precompute_banks(image_org, image_tgt)
    if mode_needs_fas2h:
        fas2h_obj = FAS2HObjective(models=models, cfg=cfg.fas2h, device=cfg.model.device)
        fas2h_obj.precompute_banks(image_org, image_tgt)

    step_logs: List[Dict[str, Any]] = []
    pbar = tqdm(
        range(int(cfg.optim.steps)),
        desc=f"Attack[{mode}]",
        disable=not bool(getattr(cfg.logging, "log_step_metrics", True)),
    )

    for step_idx in pbar:
        adv_image = image_org + delta
        mode_needs_foa = mode in {"foa", "foa_sh", "hybrid", "replace_local"}

        if mode_needs_foa:
            foa = compute_foa_components(
                cfg=cfg,
                ensemble_extractor=ensemble_extractor,
                ensemble_loss=ensemble_loss,
                source_crop=source_crop,
                target_crop=target_crop,
                image_tgt=image_tgt,
                adv_image=adv_image,
            )
        else:
            zero = torch.zeros((), device=adv_image.device)
            foa = {"foa_global_score": zero, "foa_local_score": zero, "foa_score": zero}

        method_scores = _zero_method_scores(adv_image.device)
        if mode_needs_foash:
            assert foash_obj is not None
            method_scores.update(foash_obj.compute_scores(adv_image))
        if mode_needs_fas2h:
            assert fas2h_obj is not None
            method_scores.update(fas2h_obj.compute_scores(adv_image))

        total_score = dispatch_total_score(cfg, mode=mode, foa=foa, method_scores=method_scores)

        grad_norm_value = 0.0
        if cfg.attack in {"fgsm", "mifgsm"}:
            grad = torch.autograd.grad(total_score, delta, create_graph=False)[0]
            grad_norm = grad.abs().mean().clamp_min(1e-12)
            grad_norm_value = float(grad_norm.item())
            if cfg.attack == "mifgsm":
                momentum = 0.9 * momentum + grad / grad_norm
                direction = momentum
            else:
                direction = grad
            delta.data = torch.clamp(
                delta + float(cfg.optim.alpha) * torch.sign(direction),
                min=-float(cfg.optim.epsilon),
                max=float(cfg.optim.epsilon),
            )
        elif cfg.attack == "pgd":
            assert optimizer is not None
            loss = -total_score
            optimizer.zero_grad()
            loss.backward()
            grad_norm_value = float(delta.grad.abs().mean().item()) if delta.grad is not None else 0.0
            optimizer.step()
            delta.data = torch.clamp(delta, min=-float(cfg.optim.epsilon), max=float(cfg.optim.epsilon))
        else:
            raise ValueError(f"Unsupported attack type: {cfg.attack}")

        log_entry = {
            "step": step_idx,
            "total_score": tensor_float(total_score),
            "foa_score": tensor_float(foa["foa_score"]),
            "foa_global_score": tensor_float(foa["foa_global_score"]),
            "foa_local_score": tensor_float(foa["foa_local_score"]),
            "sh_score": tensor_float(method_scores["sh_score"]),
            "route_score": tensor_float(method_scores["route_score"]),
            "foa_sh_aux_score": tensor_float(method_scores["foa_sh_aux_score"]),
            "inj_score": tensor_float(method_scores["inj_score"]),
            "fa_s2h_score": tensor_float(method_scores["fa_s2h_score"]),
            "source_carrier_count": int(method_scores["source_carrier_count"]),
            "target_evidence_count": int(method_scores["target_evidence_count"]),
            "carrier_type": str(method_scores["carrier_type"]),
            "shallow_layers_used": list(method_scores["shallow_layers_used"]),
            "route_terms_used": list(method_scores["route_terms_used"]),
            "target_evidence_mode": str(method_scores["target_evidence_mode"]),
            "surrogate_weighting_mode": str(method_scores["surrogate_weighting_mode"]),
            "topk": int(method_scores.get("topk", 0)),
            "mean_attn_all_patches": tensor_float(method_scores.get("mean_attn_all_patches", 0.0)),
            "mean_patchscore_all_patches": tensor_float(method_scores.get("mean_patchscore_all_patches", 0.0)),
            "mean_attn_selected_carriers": tensor_float(method_scores.get("mean_attn_selected_carriers", 0.0)),
            "mean_patchscore_selected_carriers": tensor_float(method_scores.get("mean_patchscore_selected_carriers", 0.0)),
            "penult_layer": list(method_scores.get("penult_layer", [])),
            "final_attn_index": list(method_scores.get("final_attn_index", [])),
            "grad_norm": grad_norm_value,
            "max_delta": float(torch.max(torch.abs(delta)).item()),
            "mean_delta": float(torch.mean(torch.abs(delta)).item()),
        }
        step_logs.append(log_entry)

    adv_image = image_org + delta
    adv_image = torch.clamp(adv_image / 255.0, 0.0, 1.0)

    curve_summary = {
        "foa_score": summarize_curve([x["foa_score"] for x in step_logs]),
        "foa_global_score": summarize_curve([x["foa_global_score"] for x in step_logs]),
        "foa_local_score": summarize_curve([x["foa_local_score"] for x in step_logs]),
        "sh_score": summarize_curve([x["sh_score"] for x in step_logs]),
        "route_score": summarize_curve([x["route_score"] for x in step_logs]),
        "foa_sh_aux_score": summarize_curve([x["foa_sh_aux_score"] for x in step_logs]),
        "inj_score": summarize_curve([x["inj_score"] for x in step_logs]),
        "fa_s2h_score": summarize_curve([x["fa_s2h_score"] for x in step_logs]),
        "total_score": summarize_curve([x["total_score"] for x in step_logs]),
    }
    method_meta = {
        "carrier_type": str(method_scores["carrier_type"]),
        "surrogate_weighting_mode": str(method_scores["surrogate_weighting_mode"]),
        "shallow_layers_used": list(method_scores["shallow_layers_used"]),
        "route_terms_used": list(method_scores["route_terms_used"]),
        "target_evidence_mode": str(method_scores["target_evidence_mode"]),
        "topk": int(method_scores.get("topk", 0)),
        "mean_attn_all_patches": tensor_float(method_scores.get("mean_attn_all_patches", 0.0)),
        "mean_patchscore_all_patches": tensor_float(method_scores.get("mean_patchscore_all_patches", 0.0)),
        "mean_attn_selected_carriers": tensor_float(method_scores.get("mean_attn_selected_carriers", 0.0)),
        "mean_patchscore_selected_carriers": tensor_float(method_scores.get("mean_patchscore_selected_carriers", 0.0)),
        "penult_layer": list(method_scores.get("penult_layer", [])),
        "final_attn_index": list(method_scores.get("final_attn_index", [])),
    }
    return adv_image, step_logs, curve_summary, method_meta


def safe_setup_wandb(cfg: MainConfig):
    if str(getattr(cfg.wandb, "entity", "???")) in {"???", "offline"}:
        os.environ["WANDB_MODE"] = "disabled"
    try:
        setup_wandb(cfg, tags=["foattack", f"mode:{cfg.attack_mode}"])
        return True
    except Exception as exc:
        print(f"[Warn] wandb init skipped: {exc}")
        return False


def _write_legacy_payload(
    payload: Dict[str, Any],
    summary: Dict[str, Any],
    legacy_result_dir: Path,
    cfg: MainConfig,
) -> None:
    result_json_path = legacy_result_dir / str(cfg.output.result_json_name)
    summary_json_path = legacy_result_dir / str(cfg.output.summary_json_name)
    with open(result_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def main_loop(cfg: MainConfig) -> Dict[str, Any]:
    seed = int(getattr(cfg, "seed", 2023))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    mode = str(cfg.attack_mode)
    run_context = create_run_context(
        cfg=cfg,
        phase=str(getattr(cfg.output, "phase", "attack")),
        method_or_group=mode,
        run_name=str(getattr(cfg.output, "run_name", "") or mode),
    )
    write_text_log(
        run_context.combined_log_path,
        [
            f"command: {' '.join(os.sys.argv)}",
            f"cwd: {os.getcwd()}",
            f"runtime_device: {detect_runtime_device()}",
        ],
    )

    _wandb_enabled = safe_setup_wandb(cfg)

    source_crop = (
        transforms.RandomResizedCrop(cfg.model.input_res, scale=cfg.model.crop_scale)
        if cfg.model.use_source_crop
        else torch.nn.Identity()
    )
    target_crop = (
        transforms.RandomResizedCrop(cfg.model.input_res, scale=cfg.model.crop_scale)
        if cfg.model.use_target_crop
        else torch.nn.Identity()
    )

    cluster_number = int(getattr(cfg.model, "cluster_number", 5))
    ensemble_extractor, models, ensemble_loss = get_models_ot_with_cluster(cfg, cluster_number)

    results: List[Dict[str, Any]] = []
    per_image_jsonl = run_context.results_dir / "per_image_results.jsonl"
    step_jsonl = run_context.results_dir / "step_logs.jsonl"

    start_index = max(0, int(getattr(cfg.data, "skip_samples", 0)))
    for index, (image_org, src_path, image_tgt, tgt_path) in enumerate(iter_paired_samples(cfg), start=start_index):
        image_org_b = image_org.to(cfg.model.device)
        image_tgt_b = image_tgt.to(cfg.model.device)
        image_start = time.time()
        adv_img, step_logs, curve_summary, method_meta = optimize_single_image(
            cfg=cfg,
            models=models,
            ensemble_extractor=ensemble_extractor,
            ensemble_loss=ensemble_loss,
            source_crop=source_crop,
            target_crop=target_crop,
            image_org=image_org_b,
            image_tgt=image_tgt_b,
        )

        if bool(cfg.output.save_adv_images):
            adv_path = save_adv_image(adv_img[0].cpu(), src_path, str(run_context.adv_dir))
            save_adv_image(adv_img[0].cpu(), src_path, str(run_context.legacy_adv_dir))
        else:
            adv_path = ""

        final_step = step_logs[-1] if step_logs else {}
        runtime_seconds = time.time() - image_start
        img_result: Dict[str, Any] = {
            "index": index,
            "source_path": src_path,
            "target_path": tgt_path,
            "adv_path": adv_path,
            "attack_mode": mode,
            "carrier_type": method_meta.get("carrier_type", ""),
            "evaluator": str(cfg.blackbox.model_name),
            "success": None,
            "asr_flag": None,
            "semantic_similarity": None,
            "avg_sim": None,
            "optimizer": str(cfg.attack),
            "steps": int(cfg.optim.steps),
            "total_score": float(final_step.get("total_score", 0.0)),
            "foa_score": float(final_step.get("foa_score", 0.0)),
            "sh_score": float(final_step.get("sh_score", 0.0)),
            "route_score": float(final_step.get("route_score", 0.0)),
            "foa_sh_aux_score": float(final_step.get("foa_sh_aux_score", 0.0)),
            "fa_s2h_score": float(final_step.get("fa_s2h_score", 0.0)),
            "max_delta": float(final_step.get("max_delta", 0.0)),
            "mean_delta": float(final_step.get("mean_delta", 0.0)),
            "runtime_seconds": runtime_seconds,
            "source_carrier_count": int(final_step.get("source_carrier_count", 0)),
            "target_evidence_count": int(final_step.get("target_evidence_count", 0)),
            "shallow_layers_used": list(final_step.get("shallow_layers_used", [])),
            "route_terms_used": list(final_step.get("route_terms_used", [])),
            "target_evidence_mode": str(final_step.get("target_evidence_mode", "")),
            "surrogate_weighting_mode": str(final_step.get("surrogate_weighting_mode", "")),
            "topk": int(final_step.get("topk", method_meta.get("topk", 0))),
            "mean_attn_all_patches": float(final_step.get("mean_attn_all_patches", method_meta.get("mean_attn_all_patches", 0.0))),
            "mean_patchscore_all_patches": float(
                final_step.get("mean_patchscore_all_patches", method_meta.get("mean_patchscore_all_patches", 0.0))
            ),
            "mean_attn_selected_carriers": float(
                final_step.get("mean_attn_selected_carriers", method_meta.get("mean_attn_selected_carriers", 0.0))
            ),
            "mean_patchscore_selected_carriers": float(
                final_step.get(
                    "mean_patchscore_selected_carriers", method_meta.get("mean_patchscore_selected_carriers", 0.0)
                )
            ),
            "penult_layer": list(final_step.get("penult_layer", method_meta.get("penult_layer", []))),
            "final_attn_index": list(final_step.get("final_attn_index", method_meta.get("final_attn_index", []))),
            "curve_summary": curve_summary,
        }

        if bool(cfg.logging.log_full_loss_curve) and ((mode == "foa_sh") or bool(cfg.fas2h.log_full_curve)):
            img_result["step_logs"] = step_logs

        results.append(img_result)
        append_jsonl(per_image_jsonl, img_result)
        if bool(getattr(cfg.output, "save_step_jsonl", True)):
            for step_record in step_logs:
                record = dict(step_record)
                record["image_index"] = index
                record["source_path"] = src_path
                record["target_path"] = tgt_path
                record["attack_mode"] = mode
                append_jsonl(step_jsonl, record)

        if _wandb_enabled:
            try:
                wandb.log({"img_index": index, "total_score": img_result["total_score"], "mode": mode})
            except Exception:
                pass

    scores = [float(item["total_score"]) for item in results]
    sh_scores = [float(item["sh_score"]) for item in results]
    route_scores = [float(item["route_score"]) for item in results]
    attn_all = [float(item.get("mean_attn_all_patches", 0.0)) for item in results]
    patchscore_all = [float(item.get("mean_patchscore_all_patches", 0.0)) for item in results]
    attn_selected = [float(item.get("mean_attn_selected_carriers", 0.0)) for item in results]
    patchscore_selected = [float(item.get("mean_patchscore_selected_carriers", 0.0)) for item in results]
    summary = {
        "mode": mode,
        "phase": str(cfg.output.phase),
        "num_images": len(results),
        "avg_final_total_score": float(np.mean(scores)) if scores else 0.0,
        "avg_sh_score": float(np.mean(sh_scores)) if sh_scores else 0.0,
        "avg_route_score": float(np.mean(route_scores)) if route_scores else 0.0,
        "max_final_total_score": float(np.max(scores)) if scores else 0.0,
        "min_final_total_score": float(np.min(scores)) if scores else 0.0,
        "carrier_type": str(getattr(cfg.foash, "carrier_type", "")) if mode == "foa_sh" else "",
        "topk": int(results[0].get("topk", 0)) if results else 0,
        "mean_attn_all_patches": float(np.mean(attn_all)) if attn_all else 0.0,
        "mean_patchscore_all_patches": float(np.mean(patchscore_all)) if patchscore_all else 0.0,
        "mean_attn_selected_carriers": float(np.mean(attn_selected)) if attn_selected else 0.0,
        "mean_patchscore_selected_carriers": float(np.mean(patchscore_selected)) if patchscore_selected else 0.0,
        "penult_layer": list(results[0].get("penult_layer", [])) if results else [],
        "final_attn_index": list(results[0].get("final_attn_index", [])) if results else [],
        "attack": str(cfg.attack),
        "runtime_device": detect_runtime_device(),
        "legacy_blackbox_retry_in_main_path": False,
        "note": "Current FOAttack main path focuses on adversarial image generation and structured logging.",
    }
    payload = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "mode": mode,
        "run_dir": str(run_context.run_dir),
        "results": results,
        "summary": summary,
    }

    summary_json_path = run_context.results_dir / "summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(run_context.results_dir / "attack_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    write_summary_csv(
        run_context.results_dir / "summary.csv",
        [
            {
                "attack_mode": mode,
                "num_images": summary["num_images"],
                "avg_final_total_score": summary["avg_final_total_score"],
                "max_final_total_score": summary["max_final_total_score"],
                "min_final_total_score": summary["min_final_total_score"],
            }
        ],
    )
    _write_legacy_payload(payload, summary, run_context.legacy_result_dir, cfg)

    print(f"Saved run directory: {run_context.run_dir}")
    print(f"Saved summary JSON: {summary_json_path}")

    if _wandb_enabled:
        try:
            wandb.log({"run/num_images": summary["num_images"], "run/avg_final_total_score": summary["avg_final_total_score"]})
            wandb.finish()
        except Exception:
            pass

    return payload


@hydra.main(version_base=None, config_path="config", config_name="ensemble_3models_100")
def main(cfg: MainConfig):
    main_loop(cfg)


if __name__ == "__main__":
    main()
