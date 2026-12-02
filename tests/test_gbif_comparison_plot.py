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
import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modeling.plotting.plotting import ModelPlotter
from modeling.data_processing.preparation import (
    BjergePreparationStrategy,
    CropAndWeedPreparationStrategy,
    IP102PreparationStrategy,
)
from modeling.entities.bbox import Bbox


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
            [tuple(axis.images[0].get_array()[112, 112]) for axis in axes],
            [(255, 0, 0), (0, 255, 0), (0, 0, 255)],
        )
        positions = [axis.get_position() for axis in axes]
        for left, right in zip(positions, positions[1:]):
            self.assertLess(right.x0 - left.x1, 0.15 * left.width)

    def test_comparison_uses_dataset_strategy_and_gbif_evaluation_transform(self):
        Image.new("RGB", (100, 50), (255, 0, 0)).save(self.selected)
        reference = Image.new("RGB", (448, 224), (0, 255, 0))
        for x in range(112):
            for y in range(224):
                reference.putpixel((x, y), (0, 0, 255))
        reference.save(self.references.iloc[0]["image_path"])
        hierarchy = self.root / "hierarchy.csv"
        pd.DataFrame({"scientific_label_id": [1], "label_id": [1]}).to_csv(
            hierarchy, index=False
        )
        evaluation = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224)])
        close = plt.close
        for dataset, strategy_class in (
            ("bjerge", BjergePreparationStrategy),
            ("ip102", IP102PreparationStrategy),
        ):
            for variant, strategy in (("pad", "pad"), ("resize", "resize_and_crop")):
                with self.subTest(dataset=dataset, variant=variant):
                    figures = []

                    def capture_figure(fig):
                        figures.append(fig)
                        close(fig)

                    dataset_strategy = strategy_class(
                        None, str(hierarchy), prepared_data_path=None,
                        transform_strategy=strategy,
                    )
                    with patch.object(plt, "close", capture_figure):
                        ModelPlotter(self.root).plot_cross_dataset_species_examples(
                            self.mistakes, self.references, image_path=self.selected,
                            dataset_name=dataset, preprocessing_variant=variant,
                        )
                    with Image.open(self.selected) as source:
                        expected_source = evaluation(dataset_strategy.prepare_image(source.convert("RGB")))
                    np.testing.assert_array_equal(
                        figures[0].axes[0].images[0].get_array(), np.asarray(expected_source)
                    )
                    np.testing.assert_array_equal(
                        figures[0].axes[1].images[0].get_array(), np.asarray(evaluation(reference))
                    )

    def test_comparison_crops_and_prepares_cnw_bounding_box(self):
        source = Image.new("RGB", (300, 200), (255, 0, 0))
        source.save(self.selected)
        bbox = Bbox(left=20, top=30, right=120, bottom=130)
        mistakes = self.mistakes.copy()
        mistakes.loc[1, "bbox"] = str(bbox)
        figures = []
        close = plt.close

        def capture_figure(fig):
            figures.append(fig)
            close(fig)

        with patch.object(plt, "close", capture_figure):
            ModelPlotter(self.root).plot_cross_dataset_species_examples(
                mistakes, self.references, image_path=self.selected,
                dataset_name="cnw", preprocessing_variant="pad",
            )
        evaluation = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224)])
        expected = evaluation(CropAndWeedPreparationStrategy._pad_image(source, bbox))
        np.testing.assert_array_equal(
            figures[0].axes[0].images[0].get_array(), np.asarray(expected)
        )

    def test_comparison_discard_rejects_small_image(self):
        with self.assertRaisesRegex(ValueError, "at least 224 pixels"):
            ModelPlotter(self.root).plot_cross_dataset_species_examples(
                self.mistakes, self.references, image_path=self.selected,
                dataset_name="ip102", preprocessing_variant="discard",
            )

    def test_dataset_titles_change_dynamically(self):
        close = plt.close
        for dataset, display_name in (("cnw", "CNW"), ("bjerge_resize_test", "TL")):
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

    def test_cli_selects_first_known_misclassification_for_species(self):
        mistakes_path = self.root / "bjerge_pad_test_species_misclassifications.csv"
        references_path = self.root / "reference.csv"
        output = self.root / "species.png"
        pd.concat([
            pd.DataFrame([{
                "image_path": self.selected, "true_species": "Species A",
                "predicted_species": "<UNK>",
            }]),
            self.mistakes,
        ]).to_csv(mistakes_path, index=False)
        self.references.to_csv(references_path, index=False)
        script = Path(__file__).resolve().parents[1] / "src/modeling/plotting/plotting.py"
        result = subprocess.run(
            [
                sys.executable, str(script), "--misclassifications", str(mistakes_path),
                "--gbif_reference_csv", str(references_path), "--species", "Species A",
                "--output", str(output),
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "MPLBACKEND": "Agg"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(self.other, result.stdout)
        self.assertTrue(output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

        missing = subprocess.run(
            [
                sys.executable, str(script), "--misclassifications", str(mistakes_path),
                "--gbif_reference_csv", str(references_path), "--species", "Missing",
                "--output", str(output),
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "MPLBACKEND": "Agg"},
        )
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("No known-species misclassification found for: Missing", missing.stderr)

    def test_comparison_job_passes_species_and_optional_run(self):
        project = self.root / "Speciale"
        project.mkdir()
        activate = self.root / ".venv/bin/activate"
        activate.parent.mkdir(parents=True)
        activate.write_text("")
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        for name, content in (
            ("module", "#!/bin/sh\nexit 0\n"),
            ("python", "#!/bin/sh\nprintf '%s\\n' \"$@\"\n"),
        ):
            executable = bin_dir / name
            executable.write_text(content)
            executable.chmod(0o755)
        source = Path(__file__).resolve().parents[1] / "hendrix/comparison.sh"
        script = self.root / "comparison.sh"
        script.write_text(
            source.read_text().replace(
                "home_dir=/home/wzp568", f'home_dir="{self.root}"'
            )
        )
        env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
        for extra, expected_run in (
            ([], "consistency_aware/ca_a0.25_b0.75/raw"),
            (["vanilla_single/100_epochs"], "vanilla_single/100_epochs"),
        ):
            with self.subTest(extra=extra):
                result = subprocess.run(
                    ["bash", str(script), "bjerge", "--species", "Bombus terrestris", *extra],
                    capture_output=True, text=True, env=env,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--preprocessing_variant\npad\n", result.stdout)
                self.assertIn("--species\nBombus terrestris\n", result.stdout)
                self.assertIn(
                    f"/{expected_run}/bjerge_pad_test_species_misclassifications.csv",
                    result.stdout,
                )
                self.assertIn("bjerge_species_Bombus_terrestris_gbif_comparison.png", result.stdout)

        resize = subprocess.run(
            ["bash", str(script), "bjerge", "--species", "Bombus terrestris"],
            capture_output=True, text=True, env={**env, "DATASET_VARIANT": "resize"},
        )
        self.assertEqual(resize.returncode, 0, resize.stderr)
        self.assertIn("--preprocessing_variant\nresize\n", resize.stdout)
        self.assertIn("bjerge_resize_test_species_misclassifications.csv", resize.stdout)

        missing = subprocess.run(
            ["bash", str(script), "bjerge", "--species"],
            capture_output=True, text=True, env=env,
        )
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("Species mode requires", missing.stderr)


if __name__ == "__main__":
    unittest.main()
