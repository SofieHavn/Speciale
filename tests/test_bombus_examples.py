import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modeling.plotting.bombus_examples import create_plots, load_candidates, main, select_images


class BombusExamplesTest(unittest.TestCase):
    def test_examples_use_evaluation_geometry_and_bjerge_padding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gbif = root / "gbif.png"
            bjerge = root / "bjerge.png"
            Image.new("RGB", (100, 50), "red").save(gbif)
            Image.new("RGB", (100, 50), "red").save(bjerge)
            candidates = {
                ("GBIF", "Bombus terrestris"): {str(gbif)},
                ("GBIF", "Bombus hortorum"): {str(gbif)},
                ("Bjerge", "Bombus terrestris"): {str(bjerge)},
            }
            selections = select_images(candidates, [42])
            images = [item[2] for item in selections[0][1]]
            self.assertTrue(all(image.size == (224, 224) for image in images))
            self.assertEqual(images[0].getpixel((0, 0)), (255, 0, 0))
            self.assertEqual(images[2].getpixel((0, 0)), (124, 116, 104))
            self.assertEqual(images[2].getpixel((112, 112)), (255, 0, 0))
            figures = []
            close = plt.close

            def capture(figure):
                figures.append(figure)
                close(figure)

            with patch.object(plt, "close", capture):
                create_plots(selections, root)
            axes = figures[0].axes
            self.assertEqual(axes[2].get_title(), "Bombus terrestris\nTL")
            self.assertEqual([axis.images[0].get_array().shape for axis in axes], [(224, 224, 3)] * 3)
            self.assertTrue(all(abs(axis.get_position().width - axes[0].get_position().width) < 1e-8 for axis in axes))
            figure = figures[0]
            FigureCanvasAgg(figure)
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            padding = 0.1 * figure.dpi
            for axis in axes:
                bounds = axis.title.get_window_extent(renderer)
                self.assertGreaterEqual(bounds.x0, padding)
                self.assertLessEqual(bounds.x1, figure.bbox.width - padding)
                self.assertLessEqual(bounds.y1, figure.bbox.height - padding)

    def test_seeded_plots_use_distinct_correct_species_and_record_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hierarchy = root / "occurrences.csv"
            manifest = root / "gbif.csv"
            bjerge = root / "bjerge.csv"
            with hierarchy.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["gbifID", "species"])
                for species_index, species in enumerate(
                    ("Bombus terrestris", "Bombus hortorum")
                ):
                    for i in range(3):
                        writer.writerow([species_index * 10 + i, species])
            with manifest.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["gbifID", "image_path"])
                for species_index in range(2):
                    for i in range(3):
                        image = root / f"gbif_{species_index}_{i}.png"
                        Image.new("RGB", (20, 30), (species_index * 100, i * 50, 0)).save(image)
                        writer.writerow([species_index * 10 + i, image])
            with bjerge.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["image_path", "species_name"])
                for i in range(3):
                    image = root / f"bjerge_{i}.png"
                    Image.new("RGB", (20, 20), (0, i * 50, 0)).save(image)
                    writer.writerow([image, "Hymenoptera Apidae Bombus terrestris"])
                writer.writerow([root / "wrong.png", "Hymenoptera Apidae Bombus"])

            candidates = load_candidates(manifest, hierarchy, bjerge)
            seeds = [42, 43, 44]
            first = select_images(candidates, seeds)
            second = select_images(candidates, seeds)
            paths = [[item[1] for item in selection] for _, selection in first]
            self.assertEqual(paths, [[item[1] for item in selection] for _, selection in second])
            for panel_index in range(3):
                self.assertEqual(len({row[panel_index] for row in paths}), 3)
            self.assertTrue(all("gbif_0_" in row[0] for row in paths))
            self.assertTrue(all("gbif_1_" in row[1] for row in paths))
            self.assertTrue(all("bjerge_" in row[2] for row in paths))

            output = root / "plots"
            arguments = [
                "bombus_examples.py", "--gbif-manifest", str(manifest),
                "--gbif-hierarchy", str(hierarchy), "--bjerge-manifest", str(bjerge),
                "--output-dir", str(output), "--seeds", *map(str, seeds),
            ]
            with patch.object(sys, "argv", arguments):
                main()
            for seed, selected in zip(seeds, paths):
                self.assertTrue((output / f"bombus_examples_seed_{seed}.png").is_file())
                with (output / f"bombus_examples_seed_{seed}_sources.csv").open() as file:
                    self.assertEqual([row["image_path"] for row in csv.DictReader(file)], selected)
            with self.assertRaisesRegex(ValueError, "Not enough usable distinct images"):
                select_images(candidates, [1, 2, 3, 4])

    def test_missing_and_unreadable_images_fail_explicitly(self):
        panel = ("GBIF", "Bombus terrestris")
        candidates = {
            panel: {"/missing/image.jpg"},
            ("GBIF", "Bombus hortorum"): {"unused"},
            ("Bjerge", "Bombus terrestris"): {"unused"},
        }
        with self.assertRaisesRegex(ValueError, "Not enough usable distinct images"):
            select_images(candidates, [1])
        with self.assertRaisesRegex(ValueError, "Seeds must be distinct"):
            select_images(candidates, [1, 1])


if __name__ == "__main__":
    unittest.main()
