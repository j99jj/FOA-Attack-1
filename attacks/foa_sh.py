from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List

import torch
import torch.nn.functional as F


@dataclass
class FOASHModelBank:
    source_indices: torch.Tensor | None = None  # [B, K]
    target_indices: torch.Tensor | None = None  # [B, K]
    target_penult_bank: torch.Tensor | None = None  # [B, K, D]
    source_attention: torch.Tensor | None = None  # [B, N]
    source_patchscore: torch.Tensor | None = None  # [B, N]
    target_attention: torch.Tensor | None = None  # [B, N]
    target_patchscore: torch.Tensor | None = None  # [B, N]
    num_patches: int = 0
    num_layers: int = 0
    penult_layer: int = 0
    final_attn_index: int = 0
    topk: int = 0
    carrier_type: str = "hybrid"


def _mean_heads(attn: torch.Tensor) -> torch.Tensor:
    if attn.dim() == 4:
        return attn.mean(dim=1)
    if attn.dim() == 3:
        return attn
    raise ValueError(f"Unexpected attention rank: {attn.dim()}")


def _cls_to_patch_attention(attn: torch.Tensor) -> torch.Tensor:
    mean = _mean_heads(attn)
    return mean[:, 0, 1:]


def _normalize_score_map(scores: torch.Tensor) -> torch.Tensor:
    min_vals = scores.amin(dim=1, keepdim=True)
    max_vals = scores.amax(dim=1, keepdim=True)
    denom = (max_vals - min_vals).clamp_min(1e-12)
    return (scores - min_vals) / denom


def _gather_tokens(tokens: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    gather_index = idx.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]).long()
    return torch.gather(tokens, dim=1, index=gather_index)


def _patch_score(patch_tokens: torch.Tensor, final_cls: torch.Tensor) -> torch.Tensor:
    patch_norm = F.normalize(patch_tokens, dim=-1)
    cls_norm = F.normalize(final_cls, dim=-1).unsqueeze(1).expand_as(patch_norm)
    return F.cosine_similarity(patch_norm, cls_norm, dim=-1)


class FOASHObjective:
    """FOA-SH objective with raw shortcut and route scores.

    Important indexing semantics for HuggingFace CLIP vision models:
    - hidden_states[0] is the embedding output.
    - hidden_states[-1] is the final transformer block output.
    - We must resolve the actual penultimate patch-token layer and final attention layer
      from the feature dictionaries rather than guessing from num_layers.
    - `sh_score`, `route_score`, and `foa_sh_aux_score` returned by `compute_scores()`
      are all larger-is-better scores. If an outer attack objective is written as a
      minimization loss, it should use `total_loss = foa_loss - lambda_sh * foa_sh_aux_score`
      rather than `total_loss = foa_loss + lambda_sh * foa_sh_aux_score`.
    """

    def __init__(self, models: List[torch.nn.Module], cfg: Any, device: str):
        self.models = models
        self.cfg = cfg
        self.device = torch.device(device)
        self.model_banks: Dict[int, FOASHModelBank] = {}

    def _resolve_topk(self, num_patches: int) -> int:
        return max(1, int(math.floor(float(self.cfg.topk_ratio) * num_patches)))

    def _select_source_indices(
        self,
        carrier_type: str,
        attention_scores: torch.Tensor,
        patch_scores: torch.Tensor,
        topk: int,
    ) -> torch.Tensor:
        if carrier_type == "random":
            scores = torch.rand_like(attention_scores)
        elif carrier_type == "attention_only":
            scores = attention_scores
        elif carrier_type == "patchscore_only":
            scores = patch_scores
        elif carrier_type == "hybrid":
            scores = _normalize_score_map(attention_scores) * _normalize_score_map(patch_scores)
        elif carrier_type == "attn_lowps":
            scores = _normalize_score_map(attention_scores) * (1.0 - _normalize_score_map(patch_scores))
        elif carrier_type == "ps_lowattn":
            scores = _normalize_score_map(patch_scores) * (1.0 - _normalize_score_map(attention_scores))
        else:
            raise ValueError(f"Unsupported FOA-SH carrier_type: {carrier_type}")
        return torch.topk(scores, k=topk, dim=1).indices

    @torch.no_grad()
    def precompute_banks(self, x_src: torch.Tensor, x_tgt: torch.Tensor) -> None:
        self.model_banks = {}
        carrier_type = str(self.cfg.carrier_type)

        for m_idx, model in enumerate(self.models):
            src_feat = model.multilevel_features(x_src)
            tgt_feat = model.multilevel_features(x_tgt)
            num_layers = src_feat.num_layers

            patch_keys = sorted(src_feat.patch_tokens_by_layer.keys())
            attn_keys = sorted(src_feat.attentions_by_layer.keys())
            if len(patch_keys) < 2:
                raise ValueError("FOA-SH requires at least two patch-token layers to resolve the penultimate layer.")
            if not attn_keys:
                raise ValueError("FOA-SH requires at least one attention layer.")
            penult_layer = patch_keys[-2]
            final_attn_index = attn_keys[-1]

            src_penult = src_feat.patch_tokens_by_layer[penult_layer]
            tgt_penult = tgt_feat.patch_tokens_by_layer[penult_layer]
            src_final_cls = src_feat.final_cls.detach()
            tgt_final_cls = tgt_feat.final_cls.detach()
            src_attn = _cls_to_patch_attention(src_feat.attentions_by_layer[final_attn_index])
            tgt_attn = _cls_to_patch_attention(tgt_feat.attentions_by_layer[final_attn_index])
            assert src_penult.shape[1] == src_attn.shape[1]
            assert tgt_penult.shape[1] == tgt_attn.shape[1]
            src_patchscore = _patch_score(src_penult, src_final_cls)
            tgt_patchscore = _patch_score(tgt_penult, tgt_final_cls)

            topk = self._resolve_topk(src_penult.shape[1])
            src_idx = self._select_source_indices(carrier_type, src_attn, src_patchscore, topk)
            tgt_evidence = _normalize_score_map(tgt_patchscore) + float(self.cfg.mu) * _normalize_score_map(tgt_attn)
            tgt_idx = torch.topk(tgt_evidence, k=topk, dim=1).indices

            bank = FOASHModelBank(
                source_indices=src_idx.detach(),
                target_indices=tgt_idx.detach(),
                target_penult_bank=_gather_tokens(tgt_penult, tgt_idx).detach(),
                source_attention=src_attn.detach(),
                source_patchscore=src_patchscore.detach(),
                target_attention=tgt_attn.detach(),
                target_patchscore=tgt_patchscore.detach(),
                num_patches=src_penult.shape[1],
                num_layers=num_layers,
                penult_layer=penult_layer,
                final_attn_index=final_attn_index,
                topk=topk,
                carrier_type=carrier_type,
            )
            self.model_banks[m_idx] = bank

    def collect_source_diagnostics(self) -> Dict[int, Dict[str, Any]]:
        diagnostics: Dict[int, Dict[str, Any]] = {}
        for m_idx, bank in self.model_banks.items():
            diagnostics[m_idx] = {
                "carrier_type": bank.carrier_type,
                "topk": bank.topk,
                "num_layers": bank.num_layers,
                "num_patches": bank.num_patches,
                "penult_layer": bank.penult_layer,
                "final_attn_index": bank.final_attn_index,
                "source_indices": bank.source_indices.detach().cpu().tolist() if bank.source_indices is not None else [],
                "target_indices": bank.target_indices.detach().cpu().tolist() if bank.target_indices is not None else [],
                "mean_attn": float(bank.source_attention.mean().item()) if bank.source_attention is not None else 0.0,
                "mean_patchscore": float(bank.source_patchscore.mean().item()) if bank.source_patchscore is not None else 0.0,
            }
        return diagnostics

    def compute_scores(self, x_adv: torch.Tensor) -> Dict[str, torch.Tensor | int | str]:
        if not self.model_banks:
            raise RuntimeError("FOA-SH banks not initialized. Call precompute_banks(...) first.")

        sh_terms: List[torch.Tensor] = []
        route_terms: List[torch.Tensor] = []
        source_count = 0
        target_count = 0
        mean_attn_all_patches_terms: List[torch.Tensor] = []
        mean_patchscore_all_patches_terms: List[torch.Tensor] = []
        mean_attn_selected_carriers_terms: List[torch.Tensor] = []
        mean_patchscore_selected_carriers_terms: List[torch.Tensor] = []
        penult_layers: List[int] = []
        final_attn_indices: List[int] = []

        for m_idx, model in enumerate(self.models):
            bank = self.model_banks[m_idx]
            assert bank.source_indices is not None
            assert bank.target_penult_bank is not None
            assert bank.source_attention is not None
            assert bank.source_patchscore is not None

            adv_feat = model.multilevel_features(x_adv, layers=[bank.penult_layer, bank.final_attn_index])
            penult_layer = bank.penult_layer
            penult_tokens = adv_feat.patch_tokens_by_layer[penult_layer]
            adv_source_tokens = _gather_tokens(penult_tokens, bank.source_indices)
            tgt_bank = bank.target_penult_bank.detach()
            src_norm = F.normalize(adv_source_tokens, dim=-1)
            tgt_norm = F.normalize(tgt_bank, dim=-1)
            logits = src_norm @ tgt_norm.transpose(-1, -2)
            sh_terms.append(torch.logsumexp(logits / float(self.cfg.tau), dim=-1).mean())

            adv_attn = _cls_to_patch_attention(adv_feat.attentions_by_layer[bank.final_attn_index])
            assert penult_tokens.shape[1] == adv_attn.shape[1]
            route_terms.append(torch.gather(adv_attn, 1, bank.source_indices.long()).mean())

            mean_attn_all_patches_terms.append(bank.source_attention.mean())
            mean_patchscore_all_patches_terms.append(bank.source_patchscore.mean())
            mean_attn_selected_carriers_terms.append(torch.gather(bank.source_attention, 1, bank.source_indices.long()).mean())
            mean_patchscore_selected_carriers_terms.append(torch.gather(bank.source_patchscore, 1, bank.source_indices.long()).mean())
            penult_layers.append(int(bank.penult_layer))
            final_attn_indices.append(int(bank.final_attn_index))
            source_count += int(bank.source_indices.numel())
            target_count += int(tgt_bank.shape[0] * tgt_bank.shape[1])

        zero = torch.zeros((), device=x_adv.device)
        sh_score = torch.stack(sh_terms).mean() if sh_terms else zero
        route_score = torch.stack(route_terms).mean() if route_terms else zero
        foa_sh_aux_score = sh_score + float(self.cfg.lambda_route) * route_score
        return {
            "sh_score": sh_score,
            "route_score": route_score,
            "foa_sh_aux_score": foa_sh_aux_score,
            "source_carrier_count": source_count,
            "target_evidence_count": target_count,
            "carrier_type": str(self.cfg.carrier_type),
            "surrogate_weighting_mode": "equal_mean",
            "topk": int(self.model_banks[0].topk) if self.model_banks else 0,
            "mean_attn_all_patches": torch.stack(mean_attn_all_patches_terms).mean() if mean_attn_all_patches_terms else zero,
            "mean_patchscore_all_patches": torch.stack(mean_patchscore_all_patches_terms).mean() if mean_patchscore_all_patches_terms else zero,
            "mean_attn_selected_carriers": torch.stack(mean_attn_selected_carriers_terms).mean() if mean_attn_selected_carriers_terms else zero,
            "mean_patchscore_selected_carriers": torch.stack(mean_patchscore_selected_carriers_terms).mean() if mean_patchscore_selected_carriers_terms else zero,
            "penult_layer": penult_layers,
            "final_attn_index": final_attn_indices,
        }