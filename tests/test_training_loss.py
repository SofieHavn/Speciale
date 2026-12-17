import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modeling.plotting.plotting import ModelPlotter
from modeling.plotting.training_loss import main as training_loss_main

SCRIPT = Path(__file__).resolve().parents[1] / "src/modeling/plotting/training_loss.py"


class TrainingLossCLITest(unittest.TestCase):
    def test_loss_plot_uses_fixed_axes_and_larger_text(self):
        history = pd.DataFrame({
            "epoch": [1, 25, 60],
            "train_loss": [2.0, 0.8, 0.1],
            "val_loss": [2.1, 1.0, 0.2],
        })
        figures = []
        close = plt.close

        def capture_figure(fig):
            figures.append(fig)
            close(fig)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture_figure):
            ModelPlotter(tmp).plot_loss_history(
                history, early_stop_epoch=25, model_name="Consistency-aware"
            )

        ax = figures[0].axes[0]
        self.assertEqual(ax.get_xlim(), (0, 50))
        self.assertEqual(ax.get_ylim(), (0.2, 1.5))
        self.assertEqual(list(ax.lines[0].get_xdata()), [1, 25, 60])
        self.assertEqual(list(ax.lines[0].get_ydata()), [2.0, 0.8, 0.1])
        self.assertGreaterEqual(ax.xaxis.label.get_fontsize(), 16)
        self.assertGreaterEqual(ax.yaxis.label.get_fontsize(), 16)
        self.assertGreaterEqual(ax.title.get_fontsize(), 18)
        self.assertEqual(ax.get_title(), "Training and validation loss: Consistency-aware")
        self.assertTrue(all(label.get_fontsize() >= 14 for label in ax.get_xticklabels()))
        self.assertTrue(all(label.get_fontsize() >= 14 for label in ax.get_yticklabels()))
        self.assertTrue(all(label.get_fontsize() >= 14 for label in ax.get_legend().get_texts()))
        self.assertIn("Selected epoch (25)", [label.get_text() for label in ax.get_legend().get_texts()])

    def test_cli_passes_display_names_to_plotter(self):
        runs = [
            "vanilla_single/example",
            "simple_hierarchical/example",
            "consistency_aware/example/raw",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            for run in runs:
                directory = results / run
                directory.mkdir(parents=True)
                (directory / "loss_history.csv").write_text(
                    "epoch,train_loss,val_loss\n1,1.0,1.2\n"
                )
            arguments = [
                str(SCRIPT), "--results_dir", str(results), "--domain", "insects",
                "--runs", *runs,
            ]
            with patch.object(sys, "argv", arguments), patch.object(
                ModelPlotter, "plot_loss_history", return_value=Path("loss.png")
            ) as plot:
                training_loss_main()
        self.assertEqual(
            [call.kwargs["model_name"] for call in plot.call_args_list],
            ["Vanilla single", "Simple hierarchical", "Consistency-aware"],
        )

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
