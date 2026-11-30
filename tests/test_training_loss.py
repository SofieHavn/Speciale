import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "src/modeling/plotting/training_loss.py"


class TrainingLossCLITest(unittest.TestCase):
    def run_plotter(self, results, domain, *runs):
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--results_dir",
                str(results),
                "--domain",
                domain,
                "--runs",
                *runs,
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "MPLBACKEND": "Agg"},
        )

    def test_plots_both_domains_and_nested_ca_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            runs = ["vanilla_single/example", "consistency_aware/example/raw"]
            for run in runs:
                directory = results / run
                directory.mkdir(parents=True)
                (directory / "loss_history.csv").write_text(
                    "epoch,train_loss,val_loss\n1,2.0,2.5\n2,1.0,1.5\n"
                )
            (results / runs[0] / "val_history.csv").write_text("epoch,loss\n2,1.5\n")

            for domain in ("plants", "insects"):
                result = self.run_plotter(results, domain, *runs)
                self.assertEqual(result.returncode, 0, result.stderr)
                for run in runs:
                    parts = Path(run).parts
                    image = (
                        results / "plots" / domain / "training_loss_plots"
                        / f"{parts[0]}_{parts[1]}_loss_curve.png"
                    )
                    self.assertTrue(image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_conflicting_output_names_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            for mode in ("raw", "ensemble"):
                directory = results / "consistency_aware" / "example" / mode
                directory.mkdir(parents=True)
                (directory / "loss_history.csv").write_text(
                    "epoch,train_loss,val_loss\n1,2.0,2.5\n"
                )
            result = self.run_plotter(
                results, "insects",
                "consistency_aware/example/raw",
                "consistency_aware/example/ensemble",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Multiple runs would write the same plot", result.stderr)
            self.assertFalse((results / "plots").exists())

    def test_missing_and_empty_histories_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            run = "vanilla_single/example"
            directory = results / run
            directory.mkdir(parents=True)
            result = self.run_plotter(results, "insects", run)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Missing loss history", result.stderr)

            (directory / "loss_history.csv").write_text("epoch,train_loss,val_loss\n")
            result = self.run_plotter(results, "insects", run)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Empty loss history", result.stderr)


if __name__ == "__main__":
    unittest.main()
