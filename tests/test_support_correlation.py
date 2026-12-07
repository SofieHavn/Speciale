from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import COLOR_PALETTE
from modeling.plotting.support_correlation import (
    accuracy_interval_species,
    correlation_statistics,
    main,
    output_path_for_run,
)


class SupportCorrelationTest(unittest.TestCase):
    def test_training_support_replaces_evaluation_counts_and_keeps_zero_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "vanilla_single" / "run"
            directory.mkdir(parents=True)
            pd.DataFrame({
                "species_accuracy": [0.1, 0.5, 0.9, 0.2, 0.7],
                "support": [1, 5, 10, 0, 20],
                "class_name": ["Species A", "Species B", "Species C", "Not evaluated", "<UNK>"],
            }).to_csv(directory / "ip102_pad_test_species_performance.csv", index=False)
            train_csv = root / "train.csv"
            pd.DataFrame({
                "species": ["Species A", "Species A", "Species A", "Species B", "Not evaluated"]
            }).to_csv(train_csv, index=False)
            args = [
                "support_correlation.py", "--results_dir", str(root),
                "--output", str(root / "plot.png"), "--domain", "insects",
                "--dataset_key", "ip102_pad_test", "--train_csv", str(train_csv),
                "--runs", "vanilla_single/run",
            ]
            figures = []
            close = plt.close

            def capture_figure(fig):
                figures.append(fig)
                close(fig)

            output = StringIO()
            with patch.object(sys, "argv", args), patch.object(plt, "close", capture_figure), redirect_stdout(output):
                main()
            ax = figures[0].axes[0]
            np.testing.assert_allclose(ax.collections[0].get_offsets(), [[0.1, 3], [0.5, 1], [0.9, 0]])
            self.assertEqual(ax.get_ylabel(), "GBIF training images per species")
            self.assertEqual(
                ax.get_legend().get_texts()[0].get_text(),
                r"VS ($\rho$ = -1.00, $p$ = 0.333, $n$ = 3)",
            )
            self.assertIn("Spearman rho = -1.00, p = 0.333", output.getvalue())

    def test_pooled_unknown_without_named_species_cannot_be_plotted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "vanilla_single" / "run"
            directory.mkdir(parents=True)
            pd.DataFrame({
                "species_accuracy": [0.5], "support": [10], "class_name": ["<UNK>"],
            }).to_csv(directory / "val_species_performance.csv", index=False)
            args = [
                "support_correlation.py", "--results_dir", str(root),
                "--output", str(root / "plot.png"), "--domain", "insects",
                "--runs", "vanilla_single/run",
            ]
            with patch.object(sys, "argv", args):
                with self.assertRaisesRegex(ValueError, "No named species with positive support"):
                    main()

    def test_training_manifest_requires_species_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_csv = root / "train.csv"
            pd.DataFrame({"other": ["Species A"]}).to_csv(train_csv, index=False)
            args = [
                "support_correlation.py", "--results_dir", str(root),
                "--output", str(root / "plot.png"), "--domain", "insects",
                "--train_csv", str(train_csv), "--runs", "vanilla_single/run",
            ]
            with patch.object(sys, "argv", args):
                with self.assertRaisesRegex(ValueError, "missing the species column"):
                    main()

    def test_plots_each_supported_species_for_each_model(self):
        runs = [
            "vanilla_single/100_epochs",
            "vanilla_single_small/small_100_epochs",
            "simple_hierarchical/spicy_100_epochs",
            "consistency_aware/ca_a0.25_b0.75/raw",
            "another_model/another_run",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, run in enumerate(runs):
                directory = root / run
                directory.mkdir(parents=True)
                pd.DataFrame({
                    "species_accuracy": [0.1 * (i + 1), 0.9, 0.0],
                    "support": [5, 10, 0],
                    "class_name": ["Species A", "Species B", "No support"],
                }).to_csv(directory / "val_species_performance.csv", index=False)
            output = root / "plots" / "support.png"
            args = [
                "support_correlation.py", "--results_dir", str(root),
                "--output", str(output), "--domain", "insects", "--runs", *runs,
            ]
            figures = []
            close = plt.close

            def capture_figure(fig):
                figures.append(fig)
                close(fig)

            with patch.object(sys, "argv", args), patch.object(plt, "close", capture_figure):
                main()
            outputs = [output_path_for_run(output, Path(run)) for run in runs]
            self.assertEqual(len(list(output.parent.glob("support_*.png"))), len(runs))
            self.assertEqual(len(figures), len(runs))
            model_labels = [
                r"VS ($\rho$ = 1.00, $p$ = 1, $n$ = 2)",
                r"VS* ($\rho$ = 1.00, $p$ = 1, $n$ = 2)",
                r"SH ($\rho$ = 1.00, $p$ = 1, $n$ = 2)",
                r"CA ($\rho$ = 1.00, $p$ = 1, $n$ = 2)",
                r"another_model/another_run ($\rho$ = 1.00, $p$ = 1, $n$ = 2)",
            ]
            for i, (path, figure) in enumerate(zip(outputs, figures)):
                self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
                ax = figure.axes[0]
                self.assertEqual(len(ax.collections), 2)
                np.testing.assert_allclose(
                    ax.collections[0].get_offsets(),
                    [[0.1 * (i + 1), 5], [0.9, 10]],
                )
                highlighted_colors = ax.collections[1].get_facecolors()
                self.assertEqual(len(highlighted_colors), 2)
                self.assertNotEqual(
                    tuple(highlighted_colors[0][:3]),
                    tuple(highlighted_colors[1][:3]),
                )
                self.assertEqual(
                    [text.get_text() for text in ax.get_legend().get_texts()],
                    [model_labels[i], "Species A", "Species B"],
                )
                self.assertEqual(len(ax.texts), 0)
                self.assertEqual(
                    matplotlib.colors.to_hex(ax.collections[0].get_facecolors()[0]),
                    COLOR_PALETTE["insects"]["mid"].lower(),
                )

    def test_multiple_runs_of_one_model_have_distinct_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = ["consistency_aware/first/raw", "consistency_aware/second/raw"]
            for run in runs:
                directory = root / run
                directory.mkdir(parents=True)
                pd.DataFrame({
                    "species_accuracy": [0.5], "support": [5], "class_name": ["A"]
                }).to_csv(
                    directory / "val_species_performance.csv", index=False
                )
            output = root / "plot.png"
            args = [
                "support_correlation.py", "--results_dir", str(root),
                "--output", str(output), "--domain", "insects",
                "--runs", *runs,
            ]
            figures = []
            close = plt.close

            def capture_figure(fig):
                figures.append(fig)
                close(fig)

            with patch.object(sys, "argv", args), patch.object(plt, "close", capture_figure):
                main()
            self.assertEqual(len(figures), 2)
            for run, figure, run_name in zip(runs, figures, ("first/raw", "second/raw")):
                self.assertTrue(output_path_for_run(output, Path(run)).is_file())
                legend = figure.axes[0].get_legend()
                self.assertEqual(
                    [text.get_text() for text in legend.get_texts()],
                    [f"CA ({run_name}) ($\\rho$ = undefined, $p$ = undefined, $n$ = 1)", "A"],
                )

    def test_tied_ranks_and_selected_species(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "vanilla_single" / "run"
            directory.mkdir(parents=True)
            pd.DataFrame({
                "species_accuracy": [0.1, 0.2, 0.2],
                "support": [1, 2, 3],
                "class_name": ["Species A", "Species B", "Species C"],
            }).to_csv(directory / "val_species_performance.csv", index=False)
            args = [
                "support_correlation.py", "--results_dir", str(root),
                "--output", str(root / "plot.png"), "--domain", "insects",
                "--runs", "vanilla_single/run", "--label-species", "Species B",
            ]
            figures = []
            close = plt.close

            def capture_figure(fig):
                figures.append(fig)
                close(fig)

            with patch.object(sys, "argv", args), patch.object(plt, "close", capture_figure):
                main()
            ax = figures[0].axes[0]
            legend = ax.get_legend()
            self.assertEqual(
                [text.get_text() for text in legend.get_texts()],
                [r"VS ($\rho$ = 0.87, $p$ = 0.667, $n$ = 3)", "Species B"],
            )
            self.assertEqual(len(ax.texts), 0)
            np.testing.assert_allclose(ax.collections[1].get_offsets(), [[0.2, 2]])
            np.testing.assert_allclose(
                ax.collections[1].get_facecolors()[0][:3],
                legend.get_lines()[0].get_markerfacecolor()[:3],
            )
            np.testing.assert_allclose(
                ax.collections[1].get_edgecolors()[0],
                matplotlib.colors.to_rgba("black"),
            )
            self.assertEqual(
                legend.get_lines()[0].get_markeredgecolor(),
                "black",
            )

            args[-1] = "Unknown"
            with patch.object(sys, "argv", args):
                with self.assertRaisesRegex(ValueError, "Species not found in any run: Unknown"):
                    main()

    def test_accuracy_interval_spans_worst_to_best(self):
        performance = pd.DataFrame({
            "species_accuracy": [i / 20 for i in range(1, 21)],
            "support": range(1, 21),
            "class_name": [f"S{i:02d}" for i in range(1, 21)],
        }).sample(frac=1, random_state=0)
        selected = accuracy_interval_species(performance, 6)
        # Targets 0, .2, .4, .6, .8, 1 -> nearest accuracies .05, .2, .4, .6, .8, 1
        self.assertEqual(list(selected["class_name"]), ["S01", "S04", "S08", "S12", "S16", "S20"])

    def test_exact_p_value_and_constant_input(self):
        performance = pd.DataFrame({
            "species_accuracy": [0.1, 0.2, 0.3, 0.4, 0.5],
            "support": [1, 2, 3, 4, 5],
        })
        rho, p_value = correlation_statistics(performance)
        self.assertAlmostEqual(rho, 1.0)
        self.assertAlmostEqual(p_value, 2 / 120)
        performance["support"] = 1
        self.assertEqual(correlation_statistics(performance), (None, None))

    def test_sampled_permutation_p_value_is_reproducible(self):
        performance = pd.DataFrame({
            "species_accuracy": np.arange(8),
            "support": np.arange(8),
        })
        rho, p_value = correlation_statistics(performance)
        self.assertAlmostEqual(rho, 1.0)
        self.assertGreater(p_value, 0)
        self.assertLess(p_value, 0.002)
        self.assertEqual(correlation_statistics(performance), (rho, p_value))

    def test_labels_species_from_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "vanilla_single" / "run"
            directory.mkdir(parents=True)
            pd.DataFrame({
                "species_accuracy": [0.1, 0.2, 0.3],
                "support": [1, 2, 3],
                "class_name": ["Species A", "Species B", "Species C"],
            }).to_csv(directory / "val_species_performance.csv", index=False)
            species_file = root / "species.txt"
            species_file.write_text("Species A\n\nSpecies C\n")
            args = [
                "support_correlation.py", "--results_dir", str(root),
                "--output", str(root / "plot.png"), "--domain", "insects",
                "--runs", "vanilla_single/run", "--label-species-file", str(species_file),
                "--label-species", "Species B", "Species A",
            ]
            figures = []
            close = plt.close

            def capture_figure(fig):
                figures.append(fig)
                close(fig)

            with patch.object(sys, "argv", args), patch.object(plt, "close", capture_figure):
                main()
            legend_labels = [
                text.get_text() for text in figures[0].axes[0].get_legend().get_texts()
            ]
            self.assertEqual(
                legend_labels[-3:],
                ["Species A", "Species B", "Species C"],
            )
            self.assertEqual(len(figures[0].axes[0].texts), 0)

    def test_rejects_invalid_accuracy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "model" / "run"
            directory.mkdir(parents=True)
            pd.DataFrame({
                "species_accuracy": [1.5], "support": [5], "class_name": ["A"]
            }).to_csv(
                directory / "val_species_performance.csv", index=False
            )
            args = [
                "support_correlation.py", "--results_dir", str(root),
                "--output", str(root / "plot.png"), "--domain", "plants",
                "--runs", "model/run",
            ]
            with patch.object(sys, "argv", args):
                with self.assertRaisesRegex(ValueError, "Invalid species accuracy or support"):
                    main()
            self.assertFalse((root / "plot.png").exists())


if __name__ == "__main__":
    unittest.main()
