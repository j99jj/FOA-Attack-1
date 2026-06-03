import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from FOAttack import dispatch_total_score, iter_paired_samples
from attacks.foa_sh import FOASHObjective
from config_schema import MainConfig
from surrogates.FeatureExtractors.Base import MultiLevelFeatures


class FOASHScoringTest(unittest.TestCase):
    def test_dispatcher_applies_lambda_once(self) -> None:
        cfg = OmegaConf.structured(MainConfig())
        cfg.attack_mode = "foa_sh"
        cfg.foash.lambda_sh = 0.05
        cfg.foash.lambda_route = 0.01
        foa = {
            "foa_score": torch.tensor(2.0),
            "foa_global_score": torch.tensor(1.0),
        }
        method_scores = {
            "sh_score": torch.tensor(3.0),
            "route_score": torch.tensor(5.0),
            "foa_sh_aux_score": torch.tensor(3.05),
        }
        total = dispatch_total_score(cfg, "foa_sh", foa, method_scores)
        self.assertAlmostEqual(float(total.item()), 2.0 + 0.05 * 3.0 + 0.01 * 5.0, places=6)
        self.assertAlmostEqual(float(method_scores["foa_sh_aux_score"].item()), 3.0 + 0.01 * 5.0, places=6)

    def test_ps_lowattn_uses_real_penult_and_final_indices(self) -> None:
        class DummyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self._src = self._build_src()
                self._tgt = self._build_tgt()
                self._adv = self._build_adv()

            def multilevel_features(self, x, layers=None):
                tag = int(x[0, 0, 0, 0].item())
                feat = {1: self._src, 2: self._tgt, 3: self._adv}[tag]
                if layers is None:
                    return feat
                return MultiLevelFeatures(
                    patch_tokens_by_layer={ell: feat.patch_tokens_by_layer[ell] for ell in layers},
                    cls_tokens_by_layer={ell: feat.cls_tokens_by_layer[ell] for ell in layers},
                    attentions_by_layer={ell: feat.attentions_by_layer[ell] for ell in layers if ell in feat.attentions_by_layer},
                    final_cls=feat.final_cls,
                    num_layers=feat.num_layers,
                    num_patches=feat.num_patches,
                    meta=feat.meta,
                )

            def _build_src(self) -> MultiLevelFeatures:
                patch_tokens = {
                    2: torch.tensor([[[0.1, 1.0], [0.2, 0.9], [0.4, 0.6]]], dtype=torch.float32),
                    5: torch.tensor([[[0.3, 0.7], [0.5, 0.5], [0.7, 0.3]]], dtype=torch.float32),
                    7: torch.tensor([[[0.6, 0.4], [0.8, 0.2], [0.9, 0.1]]], dtype=torch.float32),
                }
                attn = torch.tensor(
                    [[[[1.0, 0.8, 0.2, 0.6], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]],
                    dtype=torch.float32,
                )
                return MultiLevelFeatures(
                    patch_tokens_by_layer=patch_tokens,
                    cls_tokens_by_layer={ell: val[:, 0, :] for ell, val in patch_tokens.items()},
                    attentions_by_layer={3: attn, 8: attn},
                    final_cls=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
                    num_layers=8,
                    num_patches=3,
                    meta={},
                )

            def _build_tgt(self) -> MultiLevelFeatures:
                patch_tokens = {
                    2: torch.tensor([[[0.9, 0.1], [1.0, 0.0], [0.7, 0.3]]], dtype=torch.float32),
                    5: torch.tensor([[[0.8, 0.2], [1.0, 0.0], [0.5, 0.5]]], dtype=torch.float32),
                    7: torch.tensor([[[0.2, 0.8], [0.1, 0.9], [0.0, 1.0]]], dtype=torch.float32),
                }
                attn = torch.tensor(
                    [[[[1.0, 0.1, 0.9, 0.3], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]],
                    dtype=torch.float32,
                )
                return MultiLevelFeatures(
                    patch_tokens_by_layer=patch_tokens,
                    cls_tokens_by_layer={ell: val[:, 0, :] for ell, val in patch_tokens.items()},
                    attentions_by_layer={3: attn, 8: attn},
                    final_cls=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
                    num_layers=8,
                    num_patches=3,
                    meta={},
                )

            def _build_adv(self) -> MultiLevelFeatures:
                patch_tokens = {
                    5: torch.tensor([[[0.6, 0.4], [1.0, 0.0], [0.4, 0.6]]], dtype=torch.float32),
                    8: torch.tensor([[[0.2, 0.8], [0.9, 0.1], [0.7, 0.3]]], dtype=torch.float32),
                }
                attn = torch.tensor(
                    [[[[1.0, 0.4, 0.5, 0.6], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]],
                    dtype=torch.float32,
                )
                return MultiLevelFeatures(
                    patch_tokens_by_layer=patch_tokens,
                    cls_tokens_by_layer={ell: val[:, 0, :] for ell, val in patch_tokens.items()},
                    attentions_by_layer={8: attn},
                    final_cls=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
                    num_layers=8,
                    num_patches=3,
                    meta={},
                )

        cfg = OmegaConf.structured(MainConfig()).foash
        cfg.carrier_type = "ps_lowattn"
        cfg.topk_ratio = 1.0 / 3.0
        cfg.lambda_route = 0.0
        obj = FOASHObjective(models=[DummyModel()], cfg=cfg, device="cpu")
        x_src = torch.full((1, 1, 1, 1), 1.0)
        x_tgt = torch.full((1, 1, 1, 1), 2.0)
        x_adv = torch.full((1, 1, 1, 1), 3.0)

        obj.precompute_banks(x_src, x_tgt)
        bank = obj.model_banks[0]
        self.assertEqual(bank.penult_layer, 5)
        self.assertEqual(bank.final_attn_index, 8)
        self.assertEqual(bank.source_indices.tolist(), [[1]])

        scores = obj.compute_scores(x_adv)
        self.assertGreater(float(scores["sh_score"].item()), 0.0)
        self.assertGreater(float(scores["foa_sh_aux_score"].item()), 0.0)
        self.assertEqual(scores["penult_layer"], [5])
        self.assertEqual(scores["final_attn_index"], [8])
        self.assertAlmostEqual(float(scores["mean_attn_selected_carriers"].item()), 0.2, places=6)

    def test_attn_lowps_and_ps_lowattn_select_different_controls(self) -> None:
        cfg = OmegaConf.structured(MainConfig()).foash
        obj = FOASHObjective(models=[], cfg=cfg, device="cpu")
        attn = torch.tensor([[0.9, 0.1, 0.5]], dtype=torch.float32)
        patch = torch.tensor([[0.2, 0.8, 0.4]], dtype=torch.float32)

        cfg.carrier_type = "ps_lowattn"
        ps_lowattn_idx = obj._select_source_indices(cfg.carrier_type, attn, patch, topk=1)
        cfg.carrier_type = "attn_lowps"
        attn_lowps_idx = obj._select_source_indices(cfg.carrier_type, attn, patch, topk=1)

        self.assertEqual(ps_lowattn_idx.tolist(), [[1]])
        self.assertEqual(attn_lowps_idx.tolist(), [[0]])


class RunnerDryRunTest(unittest.TestCase):
    def setUp(self) -> None:
        self.repo_root = Path(__file__).resolve().parents[1]
        self.tmpdir_obj = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir_obj.name)

    def tearDown(self) -> None:
        self.tmpdir_obj.cleanup()

    def run_script(self, script_rel: str, *args: str) -> subprocess.CompletedProcess:
        cmd = [sys.executable, str(self.repo_root / script_rel), *args]
        return subprocess.run(cmd, capture_output=True, text=True, cwd=self.repo_root)

    def test_phaseb_dry_run(self) -> None:
        result = self.run_script("scripts/run_phaseB_mvp.py", "--dry-run", "--output-root", str(self.tmp))
        self.assertEqual(result.returncode, 0, msg=result.stderr + "\n" + result.stdout)
        self.assertIn("FOA-SH-Hybrid", result.stdout)

    def test_carrier_diagnosis_dry_run(self) -> None:
        result = self.run_script("scripts/run_carrier_diagnosis.py", "--dry-run", "--output-root", str(self.tmp))
        self.assertEqual(result.returncode, 0, msg=result.stderr + "\n" + result.stdout)
        self.assertIn("reuse FOAttack zip", result.stdout)


class SkipSamplesTest(unittest.TestCase):
    def test_iter_paired_samples_skips_prefix_and_limits_output(self) -> None:
        cfg = OmegaConf.structured(MainConfig())
        cfg.data.batch_size = 2
        cfg.data.skip_samples = 3
        cfg.data.num_samples = 2

        image_org = torch.zeros(2, 3, 4, 4)
        image_tgt = torch.ones(2, 3, 4, 4)
        clean_batches = [
            (image_org, torch.tensor([0, 0]), ["src0.png", "src1.png"]),
            (image_org, torch.tensor([0, 0]), ["src2.png", "src3.png"]),
            (image_org, torch.tensor([0, 0]), ["src4.png", "src5.png"]),
        ]
        target_batches = [
            (image_tgt, torch.tensor([0, 0]), ["tgt0.jpg", "tgt1.jpg"]),
            (image_tgt, torch.tensor([0, 0]), ["tgt2.jpg", "tgt3.jpg"]),
            (image_tgt, torch.tensor([0, 0]), ["tgt4.jpg", "tgt5.jpg"]),
        ]

        with patch("FOAttack.build_paired_dataloaders", return_value=(clean_batches, target_batches)):
            items = list(iter_paired_samples(cfg))

        self.assertEqual(len(items), 2)
        self.assertEqual(items[0][1], "src3.png")
        self.assertEqual(items[0][3], "tgt3.jpg")
        self.assertEqual(items[1][1], "src4.png")
        self.assertEqual(items[1][3], "tgt4.jpg")


if __name__ == "__main__":
    unittest.main()
