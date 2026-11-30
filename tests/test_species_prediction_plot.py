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
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modeling.plotting.plotting import ModelPlotter
from modeling.runners.plot_results_runner import species_example_images


class SpeciesPredictionPlotTest(unittest.TestCase):
    def test_circle_diagram_cli_for_selected_species(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "example.png"
            Image.new("RGB", (10, 10), (200, 30, 20)).save(image)
            pd.DataFrame([
                {"class_id": 1, "class_name": "Bombus terrestris", "support": 2},
                {"class_id": 2, "class_name": "Bombus hortorum", "support": 1},
            ]).to_csv(root / "gbif_test_species_performance.csv", index=False)
            pd.DataFrame([
                {
                    "true_class_id": 1, "predicted_class_id": 2,
                    "predicted_species": "Bombus hortorum", "image_path": str(image),
                }
            ]).to_csv(root / "gbif_test_species_misclassifications.csv", index=False)
            pd.DataFrame([
                {"true_class_id": 1, "image_path": str(image)},
                {"true_class_id": 2, "image_path": str(image)},
            ]).to_csv(root / "gbif_test_species_correct_examples.csv", index=False)
            script = Path(__file__).resolve().parents[1] / "src/modeling/plotting/circle_diagram.py"
            command = [
                sys.executable, str(script), "--results_dir", str(root),
                "--output_dir", str(root / "plots"),
            ]
            result = subprocess.run(
                command, capture_output=True, text=True,
                env={**os.environ, "MPLBACKEND": "Agg"},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            for name in ("bombus_terrestris", "bombus_hortorum"):
                image_path = root / "plots" / f"gbif_test_species_prediction_distribution_{name}.png"
                self.assertTrue(image_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

            result = subprocess.run(
                command + ["--species", "Unknown species"],
                capture_output=True, text=True,
                env={**os.environ, "MPLBACKEND": "Agg"},
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("No samples found for Unknown species", result.stderr)

    def test_selects_true_species_and_prefers_correct_examples(self):
        correct = pd.DataFrame([
            {"true_class_id": 1, "image_path": "correct.jpg"},
            {"true_class_id": 2, "image_path": "other.jpg"},
        ])
        mistakes = pd.DataFrame([
            {"true_class_id": 1, "image_path": "mistake.jpg"},
            {"true_class_id": 2, "image_path": "predicted_as_1.jpg"},
        ])
        examples = species_example_images(correct, mistakes, 1)
        self.assertEqual(examples["image_path"].tolist(), ["correct.jpg", "mistake.jpg"])

    def test_donut_uses_available_image_in_upper_right(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "example.png"
            Image.new("RGB", (20, 10), (200, 30, 20)).save(image_path)
            examples = pd.DataFrame([
                {"image_path": str(Path(tmp) / "missing.png"), "bbox": None},
                {"image_path": str(image_path), "bbox": "Bbox(left=0, top=0, right=10, bottom=10)"},
            ])
            counts = pd.DataFrame([
                {"predicted_species": "Correct: Bombus terrestris", "count": 2},
                {"predicted_species": "Bombus lucorum", "count": 1},
            ])
            figures = []
            close = plt.close

            def capture_figure(fig):
                figures.append(fig)
                close(fig)

            with (
                patch.object(plt, "close", side_effect=capture_figure),
                patch.object(
                    ModelPlotter, "_load_plot_image", wraps=ModelPlotter._load_plot_image
                ) as load_image,
            ):
                output = ModelPlotter(tmp).plot_species_prediction_donut(
                    counts, "Bombus terrestris", example_images=examples
                )
            self.assertEqual(load_image.call_count, 2)
            self.assertEqual(load_image.call_args.args[1], examples.iloc[1]["bbox"])
            self.assertTrue(output.is_file())
            donut_axis, image_axis, legend_axis = figures[0].axes
            self.assertEqual(len(image_axis.images), 1)
            self.assertGreater(image_axis.get_position().x0, donut_axis.get_position().x0)
            self.assertGreater(image_axis.get_position().y0, legend_axis.get_position().y0)
            self.assertIsNotNone(legend_axis.get_legend())

    def test_missing_examples_are_reported_without_losing_plot(self):
        counts = pd.DataFrame([
            {"predicted_species": "Correct: Bombus terrestris", "count": 1}
        ])
        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print") as log:
            output = ModelPlotter(tmp).plot_species_prediction_donut(
                counts,
                "Bombus terrestris",
                example_images=pd.DataFrame(columns=["image_path"]),
            )
            self.assertTrue(output.is_file())
            log.assert_called_with("No usable example image found for Bombus terrestris")


if __name__ == "__main__":
    unittest.main()
