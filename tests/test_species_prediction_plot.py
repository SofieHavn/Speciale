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
from matplotlib.colors import to_rgba
import pandas as pd
from PIL import Image, ImageChops

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modeling.plotting.plotting import ModelPlotter
from modeling.plotting.circle_diagram import main as circle_diagram_main
from modeling.plotting.tables import (
    _dataset_history,
    create_comparison_table,
    create_evaluation_table,
)
from config import COLOR_PALETTE
from modeling.runners.plot_results_runner import (
    build_single_species_prediction_counts,
    dataset_label_for_key,
    species_example_images,
)


class SpeciesPredictionPlotTest(unittest.TestCase):
    def test_tail_errors_are_grouped_by_genus_after_top_twelve(self):
        performance = pd.DataFrame([
            {"class_id": 1, "class_name": "Bombus terrestris", "support": 61}
        ])
        predictions = [
            (2, "Bombus hortorum", 9),
            (3, "Bombus lucorum", 7),
            *[(class_id, f"Genus{class_id} species", 3) for class_id in range(4, 14)],
            (14, "Bombus rarus", 1),
            (15, "Bombus minor", 1),
            *[(class_id, f"Genus{class_id} species", 1) for class_id in range(16, 21)],
        ]
        mistakes = pd.DataFrame([
            {"true_class_id": 1, "predicted_class_id": class_id, "predicted_species": label}
            for class_id, label, count in predictions
            for _ in range(count)
        ])
        counts = build_single_species_prediction_counts(
            performance, mistakes, "Bombus terrestris"
        )
        by_label = counts.set_index("predicted_species")["count"].to_dict()
        self.assertEqual(len(by_label), 15)
        self.assertEqual(by_label["Correct genus: other errors"], 2)
        self.assertEqual(by_label["Other errors"], 5)
        self.assertEqual(sum(by_label.values()), 61)

        figures = []
        close = plt.close

        def capture_figure(fig):
            figures.append(fig)
            close(fig)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture_figure):
            ModelPlotter(tmp).plot_species_prediction_donut(counts, "Bombus terrestris")
        ax, _, legend_axis = figures[0].axes
        labels = [
            text.get_text().rsplit(": ", 1)[0]
            for text in legend_axis.get_legend().get_texts()
        ]
        self.assertEqual(labels[:4], [
            "Correct: Bombus terrestris", "Bombus hortorum", "Bombus lucorum",
            "Correct genus: other errors",
        ])
        self.assertEqual(labels[-1], "Other errors")
        self.assertIn("61 images\nGenus 43%", [text.get_text() for text in ax.texts])

    def test_dataset_subtitle_and_bottom_margin(self):
        counts = pd.DataFrame([
            {"predicted_species": "Correct: Bombus terrestris", "count": 3},
            {"predicted_species": "Bombus lucorum", "count": 1},
        ])
        figures = []
        close = plt.close

        def capture_figure(fig):
            figures.append(fig)
            close(fig)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture_figure):
            output = ModelPlotter(tmp).plot_species_prediction_donut(
                counts, "Bombus terrestris", dataset_label="TL (pad)"
            )
            with Image.open(output) as image:
                image = image.convert("RGB")
                bounds = ImageChops.difference(
                    image, Image.new("RGB", image.size, "white")
                ).getbbox()
                self.assertLessEqual(image.height - bounds[3], 40)
        self.assertIn("TL (pad)", [
            text.get_text() for text in figures[0].axes[0].texts
        ])

    def test_test_dataset_labels(self):
        for key, expected in (
            ("gbif_test", "GBIF test"),
            ("bjerge_pad_test", "TL (pad)"),
            ("ip102_discard_test", "IP102 (discard)"),
        ):
            with self.subTest(key=key):
                self.assertEqual(dataset_label_for_key(key), expected)

    def test_circle_cli_passes_dataset_subtitle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key, expected in (
                ("gbif_test", "GBIF test"),
                ("bjerge_pad_test", "TL (pad)"),
            ):
                pd.DataFrame([
                    {"class_id": 1, "class_name": "Bombus terrestris", "support": 1}
                ]).to_csv(root / f"{key}_species_performance.csv", index=False)
                pd.DataFrame(columns=[
                    "true_class_id", "predicted_class_id", "predicted_species"
                ]).to_csv(root / f"{key}_species_misclassifications.csv", index=False)
                pd.DataFrame([
                    {"true_class_id": 1, "image_path": "example.jpg"}
                ]).to_csv(root / f"{key}_species_correct_examples.csv", index=False)
                with self.subTest(key=key), patch("sys.argv", [
                    "circle_diagram.py", "--results_dir", str(root),
                    "--output_dir", str(root / "plots"),
                    "--dataset_key", key, "--species", "Bombus terrestris",
                ]), patch.object(
                    ModelPlotter, "plot_species_prediction_donut", return_value=root / "plot.png"
                ) as plot:
                    circle_diagram_main()
                    self.assertEqual(plot.call_args.kwargs["dataset_label"], expected)

    def test_evaluation_tables_use_tl_for_bjerge_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (
                "test_history_bjerge.csv",
                "test_history_bjerge_pad.csv",
                "test_history_bjerge_resize.csv",
                "val_subset_history_bjerge_species.csv",
                "test_subset_history_bjerge_species.csv",
            ):
                pd.DataFrame([{"species_acc": 0.5}]).to_csv(root / name, index=False)
            output_paths = [
                create_evaluation_table(root, root),
                create_comparison_table([("model", "run", root)], root, "insects"),
            ]
            for output in output_paths:
                text = output.read_text()
                self.assertIn("TL (pad)", text)
                self.assertIn("TL (resize)", text)
                self.assertIn("TL test", text)
                self.assertIn("Validation subset: TL species", text)
                self.assertNotIn("Bjerge", text)
            self.assertEqual(
                _dataset_history("bjerge_pad_test"),
                ("test_history_bjerge_pad.csv", "TL (pad) test"),
            )

    def test_donut_sorts_classes_before_assigning_colors(self):
        counts = pd.DataFrame([
            {"predicted_species": "Zeta species", "count": 8},
            {"predicted_species": "Bombus z", "count": 1},
            {"predicted_species": "Alpha species", "count": 3},
            {"predicted_species": "Correct: Bombus terrestris", "count": 10},
            {"predicted_species": "Bombus a", "count": 4},
            {"predicted_species": "Omega species", "count": 6},
        ])
        figures = []
        close = plt.close

        def capture_figure(fig):
            figures.append(fig)
            close(fig)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture_figure):
            ModelPlotter(tmp).plot_species_prediction_donut(counts, "Bombus terrestris")

        ax, _, legend_axis = figures[0].axes
        labels = [
            text.get_text().rsplit(": ", 1)[0]
            for text in legend_axis.get_legend().get_texts()
        ]
        self.assertEqual(labels, [
            "Correct: Bombus terrestris", "Bombus a", "Bombus z",
            "Zeta species", "Omega species", "Alpha species",
        ])
        self.assertEqual(
            [wedge.get_facecolor() for wedge in ax.patches[:6]],
            [to_rgba(color) for color in [
                COLOR_PALETTE["eval"]["correct"], *COLOR_PALETTE["teal"].values(),
                COLOR_PALETTE["blue"]["light"], COLOR_PALETTE["blue"]["mid"],
            ]],
        )

    def test_all_error_classes_contribute_to_genus_percentage(self):
        performance = pd.DataFrame([
            {"class_id": 1, "class_name": "Bombus terrestris", "support": 22}
        ])
        mistakes = pd.DataFrame([
            {
                "true_class_id": 1,
                "predicted_class_id": class_id,
                "predicted_species": f"Genus{class_id} species",
            }
            for class_id in range(2, 10)
            for _ in range(2)
        ] + [{
            "true_class_id": 1, "predicted_class_id": 10,
            "predicted_species": "Bombus lucorum",
        }])
        counts = build_single_species_prediction_counts(
            performance, mistakes, "Bombus terrestris"
        )
        self.assertIn("Bombus lucorum", counts["predicted_species"].tolist())
        self.assertNotIn("Other errors", counts["predicted_species"].tolist())

        figures = []
        close = plt.close

        def capture_figure(fig):
            figures.append(fig)
            close(fig)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture_figure):
            ModelPlotter(tmp).plot_species_prediction_donut(counts, "Bombus terrestris")
        self.assertIn("22 images\nGenus 27%", [
            text.get_text() for text in figures[0].axes[0].texts
        ])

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
