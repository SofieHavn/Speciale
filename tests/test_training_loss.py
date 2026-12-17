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
from modeling.runners import plot_results_runner

SCRIPT = Path(__file__).resolve().parents[1] / "src/modeling/plotting/training_loss.py"


class TrainingLossCLITest(unittest.TestCase):
    def test_loss_plot_uses_visible_maximum_and_larger_text(self):
        history = pd.DataFrame({
            "epoch": [1, 25, 60, 66],
            "train_loss": [2.0, 0.8, 4.0, 99.0],
            "val_loss": [2.1, 1.0, 3.0, 100.0],
        })
        figures = []
        close = plt.close

        def capture_figure(fig):
            figures.append(fig)
            close(fig)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture_figure):
            ModelPlotter(tmp, domain="insects").plot_loss_history(
                history, early_stop_epoch=25, model_name="Consistency-aware"
            )
            ModelPlotter(tmp, domain="plants").plot_loss_history(history)

        ax = figures[0].axes[0]
        self.assertEqual(ax.get_xlim(), (0, 65))
        self.assertEqual(ax.get_ylim(), (0, 4.0))
        self.assertEqual(figures[1].axes[0].get_xlim(), (0, 50))
        self.assertEqual(figures[1].axes[0].get_ylim(), (0, 2.1))
        self.assertEqual(list(ax.lines[0].get_xdata()), [1, 25, 60, 66])
        self.assertEqual(list(ax.lines[0].get_ydata()), [2.0, 0.8, 4.0, 99.0])
        self.assertEqual(list(ax.get_xticks()), list(range(0, 61, 10)))
        self.assertGreaterEqual(ax.xaxis.label.get_fontsize(), 24)
        self.assertGreaterEqual(ax.yaxis.label.get_fontsize(), 24)
        self.assertGreaterEqual(ax.title.get_fontsize(), 28)
        self.assertEqual(ax.get_title(), "Consistency-aware\nTraining history plot")
        self.assertEqual(figures[1].axes[0].get_title(), "Training history plot")
        self.assertTrue(all(label.get_fontsize() >= 20 for label in ax.get_xticklabels()))
        self.assertTrue(all(label.get_fontsize() >= 20 for label in ax.get_yticklabels()))
        self.assertTrue(all(label.get_fontsize() >= 20 for label in ax.get_legend().get_texts()))
        self.assertIn("Selected epoch (25)", [label.get_text() for label in ax.get_legend().get_texts()])

    def test_cli_passes_display_names_to_plotter(self):
        runs = [
            "vanilla_single/example",
            "simple_hierarchical/example",
            "consistency_aware/example/raw",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            histories = [
                "epoch,train_loss,val_loss\n1,1.0,1.2\n65,8,7\n66,500,700\n",
                "epoch,train_loss,val_loss\n50,1.0,4.0\n",
                "epoch,train_loss,val_loss\n2,5.5,2.0\n",
            ]
            for run, history in zip(runs, histories):
                directory = results / run
                directory.mkdir(parents=True)
                (directory / "loss_history.csv").write_text(history)
            for domain, expected_maximum in (("insects", 8.0), ("plants", 5.5)):
                arguments = [
                    str(SCRIPT), "--results_dir", str(results), "--domain", domain,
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
                self.assertEqual(
                    [call.kwargs["max_loss"] for call in plot.call_args_list],
                    [expected_maximum] * 3,
                )

    def test_validation_results_runner_shares_maximum_across_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            for model, maximum in [("vanilla_single", 2.0), ("simple_hierarchical", 4.0)]:
                directory = results / model / "example"
                directory.mkdir(parents=True)
                (directory / "loss_history.csv").write_text(
                    f"epoch,train_loss,val_loss\n1,1.0,{maximum}\n65,1,6\n66,1,9\n"
                )
                for suffix in ("hard_classes", "performance", "misclassifications", "correct_examples"):
                    (directory / f"val_species_{suffix}.csv").write_text(
                        "class_id,class_name\n"
                    )
            arguments = [
                "plot_results_runner.py", "--results_dir", str(results),
                "--run-ids", "example", "--domain", "insects",
            ]
            with patch.object(sys, "argv", arguments), patch.object(
                plot_results_runner, "ModelPlotter"
            ) as plotter, patch.object(
                plot_results_runner, "generate_latex_tables", return_value=[]
            ), patch.object(
                plot_results_runner, "create_comparison_table", return_value=None
            ), patch.object(
                plot_results_runner, "create_gbif_model_comparison_table", return_value=None
            ):
                plot_results_runner.main()
            calls = plotter.return_value.plot_loss_history.call_args_list
            self.assertEqual(len(calls), 2)
            self.assertEqual([call.kwargs["max_loss"] for call in calls], [6.0, 6.0])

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

    def test_invalid_visible_losses_fail_before_any_plots(self):
        for history, error in [
            ("epoch,train_loss,val_loss\n66,2,3\n", "no epochs"),
            ("epoch,train_loss,val_loss\n1,2,\n", "non-finite"),
            ("epoch,train_loss,val_loss\n1,0,0\n", "exceed"),
        ]:
            with self.subTest(history=history), tempfile.TemporaryDirectory() as tmp:
                results = Path(tmp)
                run = "vanilla_single/example"
                directory = results / run
                directory.mkdir(parents=True)
                (directory / "loss_history.csv").write_text(history)
                result = self.run_plotter(results, "insects", run)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
                self.assertFalse((results / "plots").exists())

    def test_positive_losses_below_previous_minimum_are_plotted(self):
        history = pd.DataFrame({
            "epoch": [1], "train_loss": [0.1], "val_loss": [0.2],
        })
        figures = []
        close = plt.close

        def capture_figure(fig):
            figures.append(fig)
            close(fig)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture_figure):
            ModelPlotter(tmp, domain="plants").plot_loss_history(history)
        self.assertEqual(figures[0].axes[0].get_ylim(), (0, 0.2))


if __name__ == "__main__":
    unittest.main()
