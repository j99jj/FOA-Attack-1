import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class ExperimentScriptsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.repo_root = Path(__file__).resolve().parents[1]
        self.tmpdir_obj = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir_obj.name)

        (self.tmp / "experiments" / "active").mkdir(parents=True, exist_ok=True)
        (self.tmp / "experiments" / "archive").mkdir(parents=True, exist_ok=True)
        (self.tmp / "experiments" / "graveyard").mkdir(parents=True, exist_ok=True)
        (self.tmp / "config").mkdir(parents=True, exist_ok=True)
        (self.tmp / "config" / "test.yaml").write_text("attack_mode: foa\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmpdir_obj.cleanup()

    def run_script(self, script_rel: str, *args: str) -> subprocess.CompletedProcess:
        cmd = [sys.executable, str(self.repo_root / script_rel), *args]
        return subprocess.run(cmd, capture_output=True, text=True)

    def test_new_exp_creates_scaffold(self) -> None:
        result = self.run_script(
            "scripts/new_exp.py",
            "--name",
            "unit_case",
            "--config",
            "config/test.yaml",
            "--data-version",
            "v0",
            "--seed",
            "42",
            "--root",
            str(self.tmp),
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr + "\n" + result.stdout)

        active_dirs = [p for p in (self.tmp / "experiments" / "active").iterdir() if p.is_dir()]
        self.assertEqual(len(active_dirs), 1)
        exp_dir = active_dirs[0]

        required = [
            "config.yaml",
            "command.sh",
            "git_commit.txt",
            "data_version.txt",
            "README.md",
            "failures.md",
            "summary.json",
            "logs",
        ]
        for name in required:
            self.assertTrue((exp_dir / name).exists(), msg=f"Missing {name}")

    def test_archive_exp_moves_directory(self) -> None:
        create = self.run_script(
            "scripts/new_exp.py",
            "--name",
            "archive_case",
            "--config",
            "config/test.yaml",
            "--seed",
            "7",
            "--root",
            str(self.tmp),
        )
        self.assertEqual(create.returncode, 0, msg=create.stderr + "\n" + create.stdout)

        exp_dir = next((self.tmp / "experiments" / "active").iterdir())
        move = self.run_script(
            "scripts/archive_exp.py",
            "--exp",
            str(exp_dir),
            "--to",
            "archive",
            "--reason",
            "unit test archive",
            "--root",
            str(self.tmp),
        )
        self.assertEqual(move.returncode, 0, msg=move.stderr + "\n" + move.stdout)

        self.assertFalse(exp_dir.exists())
        moved = self.tmp / "experiments" / "archive" / exp_dir.name
        self.assertTrue(moved.exists())

    def test_find_exp_by_keyword(self) -> None:
        create = self.run_script(
            "scripts/new_exp.py",
            "--name",
            "fas2h_keyword_case",
            "--config",
            "config/test.yaml",
            "--seed",
            "1",
            "--root",
            str(self.tmp),
        )
        self.assertEqual(create.returncode, 0, msg=create.stderr + "\n" + create.stdout)

        found = self.run_script(
            "scripts/find_exp.py",
            "--keyword",
            "fas2h",
            "--root",
            str(self.tmp),
        )
        self.assertEqual(found.returncode, 0, msg=found.stderr + "\n" + found.stdout)
        self.assertIn("fas2h_keyword_case", found.stdout)


if __name__ == "__main__":
    unittest.main()
