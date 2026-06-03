from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List

import torch
import torch.nn.functional as F


@dataclass
class ModelBank:
    shallow_layers: List[int] = field(default_factory=list)
    source_indices_by_layer: Dict[int, torch.Tensor] = field(default_factory=dict)  # [B, K]
    target_indices_by_layer: Dict[int, torch.Tensor] = field(default_factory=dict)  # [B, K]
    target_bank_by_layer: Dict[int, torch.Tensor] = field(default_factory=dict)  # [B, K, D], detached
    target_cls_mid: torch.Tensor | None = None  # [B, D], detached
    num_layers: int = 0
    num_patches: int = 0


def _row_normalize(x: torch.Tensor) -> torch.Tensor:
    denom = x.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return x / denom


def _cosine(a: torch.Tensor, b: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return F.cosine_similarity(a, b, dim=dim)


class FAS2HObjective:
    """FA-S2H objective implementation with fixed source/target banks."""

    def __init__(self, models: List[torch.nn.Module], cfg: Any, device: str):
        self.models = models
        self.cfg = cfg
        self.device = torch.device(device)
        self.model_banks: Dict[int, ModelBank] = {}

    def _resolve_shallow_layers(self, num_layers: int) -> List[int]:
        if self.cfg.shallow_layers:
            layers = [int(l) for l in self.cfg.shallow_layers]
            return [l for l in layers if 1 <= l <= num_layers]
        max_shallow = max(1, int(math.floor(float(self.cfg.rho) * num_layers)))
        return list(range(1, max_shallow + 1))

    def _mean_heads(self, attn: torch.Tensor) -> torch.Tensor:
        if attn.dim() == 4:
            return attn.mean(dim=1)
        if attn.dim() == 3:
            return attn
        raise ValueError(f"Unexpected attention rank: {attn.dim()}")

    def _build_rollout_matrix(
        self,
        attentions_by_layer: Dict[int, torch.Tensor],
        ell: int,
        num_layers: int,
    ) -> torch.Tensor:
        sample = attentions_by_layer[ell]
        t = sample.shape[-1]
        identity = torch.eye(t, device=sample.device, dtype=sample.dtype).unsqueeze(0).expand(sample.shape[0], -1, -1)
        matrices: List[torch.Tensor] = []

        for layer in range(ell + 1, num_layers + 1):
            attn = self._mean_heads(attentions_by_layer[layer])  # [B, T, T]
            if self.cfg.rollout_add_residual:
                attn = attn + torch.eye(attn.shape[-1], device=attn.device, dtype=attn.dtype).unsqueeze(0)
            if self.cfg.rollout_row_normalize:
                attn = _row_normalize(attn)
            matrices.append(attn)

        if not matrices:
            return identity

        # Attention semantics from HF: A_t[q, k] is how token q at layer t+1
        # aggregates token k from layer t (rows sum to 1 after normalization).
        # Therefore x^{t+1} = A_t x^t, and contribution from layer-ell token j to
        # final CLS is [A_L ... A_{ell+1}]_{CLS, j}. Product order must be reversed.
        rollout = matrices[-1]
        for mat in reversed(matrices[:-1]):
            rollout = rollout @ mat
        return rollout

    def _cls_to_patch_attention(self, attn: torch.Tensor) -> torch.Tensor:
        # attn: [B, H, N+1, N+1] or [B, N+1, N+1]
        mean = self._mean_heads(attn)
        return mean[:, 0, 1:]

    def _target_evidence(
        self,
        tgt_feat,
        ell: int,
    ) -> torch.Tensor:
        mode = str(getattr(self.cfg, "target_evidence_mode", "strict_rollout_semantic_mix"))
        tgt_tokens = tgt_feat.patch_tokens_by_layer[ell]
        tgt_final = tgt_feat.final_cls.detach()
        e_sem = _cosine(
            tgt_tokens,
            tgt_final.unsqueeze(1).expand_as(tgt_tokens),
            dim=-1,
        )

        if mode == "final_attention_proxy":
            final_attn = self._cls_to_patch_attention(tgt_feat.attentions_by_layer[tgt_feat.num_layers])
            return float(self.cfg.lambda_path) * final_attn + (1.0 - float(self.cfg.lambda_path)) * e_sem
        if mode != "strict_rollout_semantic_mix":
            raise ValueError(f"Unsupported target_evidence_mode: {mode}")

        rollout = self._build_rollout_matrix(
            tgt_feat.attentions_by_layer,
            ell=ell,
            num_layers=tgt_feat.num_layers,
        )
        e_path = rollout[:, 0, 1:]
        return float(self.cfg.lambda_path) * e_path + (1.0 - float(self.cfg.lambda_path)) * e_sem

    def _gather_patch_tokens(self, tokens: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        # tokens: [B, N, D], idx: [B, K]
        gather_index = idx.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]).long()
        return torch.gather(tokens, dim=1, index=gather_index)

    def _route_eta(self, route_terms: List[str]) -> Dict[str, float]:
        weights = {
            "attn": float(self.cfg.eta_attn),
            "cls_coupling": float(self.cfg.eta_cls),
            "rollout": float(self.cfg.eta_rollout),
        }
        enabled = {k: v for k, v in weights.items() if k in route_terms}
        if not enabled:
            return {"attn": 0.0, "cls_coupling": 0.0, "rollout": 0.0}
        denom = sum(enabled.values())
        if denom <= 0:
            uniform = 1.0 / float(len(enabled))
            return {k: (uniform if k in enabled else 0.0) for k in weights}
        return {k: (enabled.get(k, 0.0) / denom) for k in weights}

    @torch.no_grad()
    def precompute_banks(self, x_src: torch.Tensor, x_tgt: torch.Tensor) -> None:
        self.model_banks = {}
        for m_idx, model in enumerate(self.models):
            src_feat = model.multilevel_features(x_src)
            tgt_feat = model.multilevel_features(x_tgt)
            shallow_layers = self._resolve_shallow_layers(src_feat.num_layers)
            bank = ModelBank(
                shallow_layers=shallow_layers,
                num_layers=src_feat.num_layers,
                num_patches=src_feat.num_patches,
            )
            mid_layer = max(1, int(math.floor(src_feat.num_layers / 2)))
            bank.target_cls_mid = tgt_feat.cls_tokens_by_layer[mid_layer].detach()

            for ell in shallow_layers:
                # For HuggingFace CLIP, hidden_states[ell] is the output of transformer
                # block ell, while attentions[ell - 1] is the attention map of layer ell.
                src_tokens = src_feat.patch_tokens_by_layer[ell]  # [B, N, D]
                src_cls = src_feat.cls_tokens_by_layer[ell]  # [B, D]
                src_final = src_feat.final_cls.detach()  # [B, D]
                src_attn = src_feat.attentions_by_layer[ell]
                n = src_tokens.shape[1]
                k = max(1, int(math.floor(float(self.cfg.topk_ratio) * n)))

                s_route = self._cls_to_patch_attention(src_attn)  # [B, N]
                s_shallow = _cosine(
                    src_tokens,
                    src_cls.unsqueeze(1).expand_as(src_tokens),
                    dim=-1,
                )
                s_final = _cosine(
                    src_tokens,
                    src_final.unsqueeze(1).expand_as(src_tokens),
                    dim=-1,
                )
                s = (
                    float(self.cfg.alpha) * s_route
                    + float(self.cfg.beta) * s_shallow
                    + float(self.cfg.gamma) * s_final
                )
                _, src_idx = torch.topk(s, k=k, dim=1)
                bank.source_indices_by_layer[ell] = src_idx.detach()

                tgt_tokens = tgt_feat.patch_tokens_by_layer[ell]  # [B, N, D]
                e = self._target_evidence(tgt_feat, ell)
                _, tgt_idx = torch.topk(e, k=k, dim=1)
                tgt_bank = self._gather_patch_tokens(tgt_tokens, tgt_idx).detach()

                bank.target_indices_by_layer[ell] = tgt_idx.detach()
                bank.target_bank_by_layer[ell] = tgt_bank

            self.model_banks[m_idx] = bank

    def compute_scores(self, x_adv: torch.Tensor) -> Dict[str, torch.Tensor | int | List[int] | List[str]]:
        if not self.model_banks:
            raise RuntimeError("FA-S2H banks not initialized. Call precompute_banks(...) first.")

        route_terms = [str(t) for t in self.cfg.route_terms]
        eta = self._route_eta(route_terms)
        inj_terms: List[torch.Tensor] = []
        route_terms_values: List[torch.Tensor] = []
        anchor_terms: List[torch.Tensor] = []
        source_count = 0
        target_count = 0
        shallow_layers_used: List[int] = []

        for m_idx, model in enumerate(self.models):
            bank = self.model_banks[m_idx]
            # Rollout for shallow layer ell needs attentions from ell+1..final, so we
            # capture all transformer block outputs/attentions on x_adv.
            request_layers = list(range(1, bank.num_layers + 1))
            adv_feat = model.multilevel_features(x_adv, layers=request_layers)
            if self.cfg.use_anchor:
                mid_layer = max(1, int(math.floor(bank.num_layers / 2)))
                adv_mid = adv_feat.cls_tokens_by_layer[mid_layer]
                anchor_terms.append(_cosine(adv_mid, bank.target_cls_mid, dim=-1).mean())

            for ell in bank.shallow_layers:
                shallow_layers_used.append(ell)
                src_idx = bank.source_indices_by_layer[ell]  # [B, K]
                tgt_bank = bank.target_bank_by_layer[ell]  # [B, K, D]
                patch_tokens = adv_feat.patch_tokens_by_layer[ell]  # [B, N, D]
                cls_tokens = adv_feat.cls_tokens_by_layer[ell]  # [B, D]
                source_tokens = self._gather_patch_tokens(patch_tokens, src_idx)  # [B, K, D]
                source_count += int(src_idx.numel())
                target_count += int(tgt_bank.shape[0] * tgt_bank.shape[1])

                # inj_score = mean_i logsumexp_j cos/tau
                src_norm = F.normalize(source_tokens, dim=-1)
                tgt_norm = F.normalize(tgt_bank.detach(), dim=-1)
                logits = src_norm @ tgt_norm.transpose(-1, -2)
                inj = torch.logsumexp(logits / float(self.cfg.tau), dim=-1).mean()
                inj_terms.append(inj)

                sub_scores: List[torch.Tensor] = []
                if "attn" in route_terms:
                    cls_patch_attn = self._cls_to_patch_attention(adv_feat.attentions_by_layer[ell])  # [B, N]
                    attn_score = torch.gather(cls_patch_attn, 1, src_idx.long()).mean()
                    sub_scores.append(eta["attn"] * attn_score)

                if "cls_coupling" in route_terms:
                    src_for_cls = self._gather_patch_tokens(patch_tokens, src_idx)
                    cls_expand = cls_tokens.unsqueeze(1).expand_as(src_for_cls)
                    cls_score = _cosine(src_for_cls, cls_expand, dim=-1).mean()
                    sub_scores.append(eta["cls_coupling"] * cls_score)

                if "rollout" in route_terms:
                    rollout = self._build_rollout_matrix(adv_feat.attentions_by_layer, ell=ell, num_layers=adv_feat.num_layers)
                    rollout_scores = rollout[:, 0, 1:]
                    roll_score = torch.gather(rollout_scores, 1, src_idx.long()).mean()
                    sub_scores.append(eta["rollout"] * roll_score)

                if sub_scores:
                    route_terms_values.append(torch.stack(sub_scores).sum())

        device = x_adv.device
        zero = torch.zeros((), device=device)
        inj_score = torch.stack(inj_terms).mean() if inj_terms else zero
        route_score = torch.stack(route_terms_values).mean() if route_terms_values else zero
        anchor_score = torch.stack(anchor_terms).mean() if anchor_terms else zero
        if not self.cfg.use_anchor:
            anchor_score = zero
        fa_s2h_score = inj_score + float(self.cfg.lambda_route) * route_score + float(self.cfg.lambda_anchor) * anchor_score

        return {
            "inj_score": inj_score,
            "route_score": route_score,
            "anchor_score": anchor_score,
            "fa_s2h_score": fa_s2h_score,
            "source_carrier_count": source_count,
            "target_evidence_count": target_count,
            "shallow_layers_used": sorted(set(shallow_layers_used)),
            "route_terms_used": route_terms,
            "target_evidence_mode": str(getattr(self.cfg, "target_evidence_mode", "strict_rollout_semantic_mix")),
        }

    def collect_source_diagnostics(self) -> Dict[int, Dict[int, List[List[int]]]]:
        result: Dict[int, Dict[int, List[List[int]]]] = {}
        for m_idx, bank in self.model_banks.items():
            result[m_idx] = {
                ell: idx.detach().cpu().tolist()
                for ell, idx in bank.source_indices_by_layer.items()
            }
        return result
