from pathlib import Path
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

    def plot(self, **kwargs):
        figures = []
        close = plt.close

        def capture(fig):
            figures.append(fig)
            close(fig)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture):
            path = ModelPlotter(tmp).plot_hierarchical_performance_heatmap(
                performance(), **kwargs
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

    def test_wap_column_and_custom_title(self):
        data = performance().assign(
            family_accuracy=1.0, genus_accuracy=0.5
        )
        figures = []
        close = plt.close

        def capture(fig):
            figures.append(fig)
            close(fig)

        counts = {"order": 1, "family": 1, "genus": 2, "species": 4}
        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture):
            ModelPlotter(tmp).plot_hierarchical_performance_heatmap(
                data, species=["A"], include_overall=False,
                title="Custom", level_class_counts=counts,
            )
        ax = figures[0].axes[0]
        self.assertEqual(ax.get_title(), "Custom")
        labels = [label.get_text() for label in ax.get_xticklabels()]
        self.assertEqual(labels[4], "wAP")
        # A: (1*1.0 + 1*1.0 + 2*0.5 + 4*0.5) / 8 = 0.62
        self.assertEqual(ax.texts[4].get_text(), "0.62")

    def test_overall_wap_from_history_shows_column_without_class_counts(self):
        ax = self.plot(top_n=1, overall_wap=0.77)
        labels = [label.get_text() for label in ax.get_xticklabels()]
        self.assertIn("wAP", labels)
        self.assertEqual(ax.texts[labels.index("wAP")].get_text(), "0.77")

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
