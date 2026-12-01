from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modeling.plotting.plotting import ModelPlotter
from modeling.plotting.performance_heatmap import main as performance_heatmap_main


def performance():
    return pd.DataFrame({
        "class_id": [0, 1, 2, 3],
        "class_name": ["A", "B", "C", "Unsupported"],
        "support": [10, 30, 20, 0],
        "order_accuracy": [1.0, 0.9, 1.0, 0.0],
        "species_accuracy": [0.5, 0.2, 0.8, 0.0],
        "tice": [0.1, 0.3, 0.0, 0.0],
    })


class PerformanceHeatmapTest(unittest.TestCase):
    def test_cli_reads_raw_species_performance_when_mode_is_omitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            raw_dir = results_dir / "consistency-aware" / "ca_a0.25_b0.75" / "raw"
            raw_dir.mkdir(parents=True)
            performance().to_csv(raw_dir / "gbif_test_species_performance.csv", index=False)
            output_dir = results_dir / "plots"

            with patch("sys.argv", [
                "performance_heatmap.py",
                "--results_dir", str(results_dir),
                "--runs", "consistency-aware/ca_a0.25_b0.75",
                "--output_dir", str(output_dir),
                "--no_overall",
            ]):
                performance_heatmap_main()

            outputs = list(output_dir.glob("*.png"))
            self.assertEqual(len(outputs), 1)
            self.assertTrue(outputs[0].read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_cli_omits_selected_species_without_positive_support_per_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            run = "vanilla_single/100_epochs"
            run_dir = results_dir / run
            run_dir.mkdir(parents=True)
            performance().to_csv(run_dir / "gbif_test_species_performance.csv", index=False)
            species_file = results_dir / "species.txt"
            species_file.write_text("B\nUnsupported\nMissing\n")
            output_dir = results_dir / "plots"
            args = [
                "performance_heatmap.py",
                "--results_dir", str(results_dir),
                "--runs", run,
                "--output_dir", str(output_dir),
                "--species_file", str(species_file),
                "--no_overall",
            ]
            stdout = StringIO()
            with patch("sys.argv", args), redirect_stdout(stdout):
                performance_heatmap_main()

            outputs = list(output_dir.glob("*.png"))
            self.assertEqual(len(outputs), 1)
            self.assertIn(
                "selected species without positive support, omitting: Unsupported, Missing",
                stdout.getvalue(),
            )
            self.assertIn("Saved", stdout.getvalue())

    def test_cli_no_support_flag_hides_training_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            run_dir = results_dir / "vanilla_single" / "100_epochs"
            run_dir.mkdir(parents=True)
            performance().to_csv(run_dir / "gbif_test_species_performance.csv", index=False)
            train_csv = results_dir / "train.csv"
            pd.DataFrame({"species": ["A", "B", "B", "C"]}).to_csv(train_csv, index=False)
            output_dir = results_dir / "plots"
            figures = []
            close = plt.close

            def capture(fig):
                figures.append(fig)
                close(fig)

            with patch("sys.argv", [
                "performance_heatmap.py",
                "--results_dir", str(results_dir),
                "--runs", "vanilla_single/100_epochs",
                "--output_dir", str(output_dir),
                "--train_csv", str(train_csv),
                "--no-support",
                "--no_overall",
            ]), patch.object(plt, "close", capture):
                performance_heatmap_main()

            labels = [label.get_text() for label in figures[0].axes[0].get_yticklabels()]
            self.assertTrue(labels)
            self.assertTrue(all("(n=" not in label for label in labels))

    def plot(self, performance_data=None, **kwargs):
        figures = []
        close = plt.close

        def capture(fig):
            figures.append(fig)
            close(fig)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture):
            path = ModelPlotter(tmp).plot_hierarchical_performance_heatmap(
                performance_data if performance_data is not None else performance(),
                **kwargs
            )
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        return figures[0].axes[0]

    def test_overall_row_is_support_weighted_and_labels_show_training_support(self):
        ax = self.plot(top_n=2, training_support={"A": 1500, "B": 7, "C": 3})
        labels = [label.get_text() for label in ax.get_yticklabels()]
        self.assertEqual(labels, ["All species (n=1,510)", "B (n=7)", "A (n=1,500)"])
        cells = [text.get_text() for text in ax.texts]
        # Overall species accuracy: (0.5*10 + 0.2*30 + 0.8*20) / 60 = 0.45
        self.assertEqual(cells[:3], ["0.95", "0.45", "0.17"])

    def test_wap_is_omitted_even_when_present_in_performance_data(self):
        ax = self.plot(
            performance().assign(wap=[0.1, 0.2, 0.3, 0.4]),
            top_n=1,
        )
        labels = [label.get_text() for label in ax.get_xticklabels()]
        self.assertNotIn("wAP", labels)

    def test_species_list_overrides_top_n_and_keeps_order(self):
        ax = self.plot(species=["C", "A"], include_overall=False)
        self.assertEqual([label.get_text() for label in ax.get_yticklabels()], ["C", "A"])
        self.assertIn("Selected", ax.get_title())

    def test_species_without_support_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Unsupported, Missing"):
                ModelPlotter(tmp).plot_hierarchical_performance_heatmap(
                    performance(), species=["A", "Unsupported", "Missing"]
                )


if __name__ == "__main__":
    unittest.main()
