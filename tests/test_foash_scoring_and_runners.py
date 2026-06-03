import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from omegaconf import OmegaConf

from FOAttack import dispatch_total_score
from config_schema import MainConfig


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


if __name__ == "__main__":
    unittest.main()
