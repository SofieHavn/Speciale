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


class GBIFComparisonPlotTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        paths = []
        for name, color in [
            ("other.png", (0, 0, 0)),
            ("selected.png", (255, 0, 0)),
            ("true.png", (0, 255, 0)),
            ("predicted.png", (0, 0, 255)),
        ]:
            path = self.root / name
            Image.new("RGB", (10, 10), color).save(path)
            paths.append(str(path))
        self.other, self.selected, true_image, predicted_image = paths
        self.mistakes = pd.DataFrame([
            {
                "image_path": self.other, "true_species": "Species A",
                "predicted_species": "Species B",
            },
            {
                "image_path": self.selected, "true_species": "Species A",
                "predicted_species": "Species B",
            },
        ])
        self.references = pd.DataFrame([
            {"image_path": true_image, "species": "Species A"},
            {"image_path": predicted_image, "species": "Species B"},
        ])

    def test_selected_image_produces_one_row_with_matching_references(self):
        figures = []
        close = plt.close

        def capture_figure(fig):
            figures.append(fig)
            close(fig)

        with patch.object(plt, "close", capture_figure):
            output = ModelPlotter(self.root).plot_cross_dataset_species_examples(
                self.mistakes, self.references, image_path=self.selected,
                dataset_name="ip102_pad_test",
            )
        self.assertTrue(output.is_file())
        axes = figures[0].axes
        self.assertEqual(len(axes), 3)
        self.assertEqual(
            figures[0]._suptitle.get_text(), "IP102: Species A misclassified as Species B"
        )
        self.assertEqual(
            [axis.get_title() for axis in axes],
            ["Misclassified IP102 image", "True species (GBIF)", "Pred. species (GBIF)"],
        )
        self.assertEqual(
            [tuple(axis.images[0].get_array()[0, 0]) for axis in axes],
            [(255, 0, 0), (0, 255, 0), (0, 0, 255)],
        )
        positions = [axis.get_position() for axis in axes]
        for left, right in zip(positions, positions[1:]):
            self.assertLess(right.x0 - left.x1, 0.15 * left.width)

    def test_dataset_titles_change_dynamically(self):
        close = plt.close
        for dataset, display_name in (("cnw", "CNW"), ("bjerge_resize_test", "Bjerge")):
            with self.subTest(dataset=dataset):
                figures = []

                def capture_figure(fig):
                    figures.append(fig)
                    close(fig)

                with patch.object(plt, "close", capture_figure):
                    ModelPlotter(self.root).plot_cross_dataset_species_examples(
                        self.mistakes, self.references, image_path=self.selected,
                        dataset_name=dataset,
                    )
                self.assertEqual(
                    figures[0]._suptitle.get_text(),
                    f"{display_name}: Species A misclassified as Species B",
                )
                self.assertEqual(
                    figures[0].axes[0].get_title(), f"Misclassified {display_name} image"
                )

    def test_selected_image_requires_unique_match_and_references(self):
        plotter = ModelPlotter(self.root)
        with self.assertRaisesRegex(ValueError, "not found"):
            plotter.plot_cross_dataset_species_examples(
                self.mistakes, self.references, image_path=str(self.root / "absent.png")
            )
        with self.assertRaisesRegex(ValueError, "multiple misclassifications"):
            plotter.plot_cross_dataset_species_examples(
                pd.concat([self.mistakes, self.mistakes.iloc[[1]]]),
                self.references,
                image_path=self.selected,
            )
        with self.assertRaisesRegex(FileNotFoundError, "Species B"):
            plotter.plot_cross_dataset_species_examples(
                self.mistakes, self.references.iloc[[0]], image_path=self.selected
            )

    def test_automatic_comparison_still_works(self):
        figures = []
        close = plt.close

        def capture_figure(fig):
            figures.append(fig)
            close(fig)

        with patch.object(plt, "close", capture_figure):
            output = ModelPlotter(self.root).plot_cross_dataset_species_examples(
                self.mistakes, self.references, max_examples=2
            )
        self.assertTrue(output.is_file())
        self.assertEqual(len(figures[0].axes), 6)

    def test_cli_accepts_selected_image_path(self):
        mistakes_path = self.root / "ip102_pad_test_species_misclassifications.csv"
        references_path = self.root / "reference.csv"
        output = self.root / "output.png"
        self.mistakes.to_csv(mistakes_path, index=False)
        self.references.to_csv(references_path, index=False)
        script = Path(__file__).resolve().parents[1] / "src/modeling/plotting/plotting.py"
        result = subprocess.run(
            [
                sys.executable, str(script), "--misclassifications", str(mistakes_path),
                "--gbif_reference_csv", str(references_path), "--image_path", self.selected,
                "--output", str(output),
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "MPLBACKEND": "Agg"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Dataset could not be inferred", result.stdout)
        self.assertTrue(output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
