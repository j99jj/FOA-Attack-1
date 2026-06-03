import json
import os
import tempfile
import unittest
from pathlib import Path

from config_schema import MainConfig
from utils import (
    get_description_slug,
    get_text_eval_slug,
    resolve_run_dir,
    save_per_image_results,
    save_summary_json,
    load_per_image_results,
    load_summary_json,
    update_per_image_results,
)


class OpenRouterEvalUtilsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir_obj = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir_obj.name)
        self.run_dir = self.tmp / "2026-06-03_attack_foa_demo"
        (self.run_dir / "results").mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self.tmpdir_obj.cleanup()

    def test_resolve_run_dir_prefers_blackbox_explicit_path(self) -> None:
        cfg = MainConfig()
        cfg.output.run_root = str(self.tmp)
        cfg.output.run_name = "demo"
        cfg.blackbox.run_dir = str(self.run_dir)
        resolved = resolve_run_dir(cfg)
        self.assertEqual(Path(resolved), self.run_dir.resolve())

    def test_resolve_run_dir_handles_relative_path_from_original_cwd(self) -> None:
        cfg = MainConfig()
        cfg.blackbox.run_dir = os.path.relpath(self.run_dir, Path.cwd())
        original_cwd = Path.cwd()
        os.chdir(self.tmp)
        try:
            resolved = resolve_run_dir(cfg)
        finally:
            os.chdir(original_cwd)
        self.assertEqual(Path(resolved), self.run_dir.resolve())

    def test_slug_resolution_uses_split_roles(self) -> None:
        cfg = MainConfig()
        cfg.blackbox.provider = "openrouter"
        cfg.blackbox.vision_model = "openai/gpt-4.1-mini"
        cfg.blackbox.text_model = "anthropic/claude-3.5-sonnet"
        self.assertEqual(get_description_slug(cfg), "openai_gpt-4_1-mini")
        self.assertEqual(get_text_eval_slug(cfg), "anthropic_claude-3_5-sonnet")

    def test_update_per_image_results_backfills_fields(self) -> None:
        records = [
            {"adv_path": "/tmp/a.png", "semantic_similarity": None},
            {"adv_path": "/tmp/b.png", "semantic_similarity": None},
        ]
        save_per_image_results(str(self.run_dir), records)
        updated = update_per_image_results(
            str(self.run_dir),
            {
                "a.png": {"semantic_similarity": 0.7, "asr_flag": True},
                "b.png": {"target_description": "dog"},
            },
        )
        self.assertEqual(updated, 2)
        payload = load_per_image_results(str(self.run_dir))
        self.assertEqual(payload[0]["semantic_similarity"], 0.7)
        self.assertTrue(payload[0]["asr_flag"])
        self.assertEqual(payload[1]["target_description"], "dog")

    def test_summary_json_round_trip(self) -> None:
        summary = {"average_similarity_score": 0.81, "total_evaluated": 3}
        save_summary_json(str(self.run_dir), summary)
        loaded = load_summary_json(str(self.run_dir))
        self.assertEqual(loaded, summary)


if __name__ == "__main__":
    unittest.main()
