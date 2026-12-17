import csv
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modeling.plotting.taxonomy_tree import (
    family_summary, load_taxonomy, main, plot_taxonomy, sample_species,
)


class InsectTaxonomyTreeTest(unittest.TestCase):
    def test_plot_prints_distinct_species_total_for_both_domains(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hierarchy = root / "hierarchy.csv"
            hierarchy.write_text(
                "order,family,genus,species\n"
                "Order,Family,Genus,Genus one\n"
                "Order,Family,Genus,Genus one\n"
                "Order,Family,Genus,Genus two\n"
            )
            for domain in ("insects", "plants"):
                output = root / f"{domain}.png"
                arguments = [
                    "taxonomy_tree.py", "plot", "--domain", domain,
                    "--hierarchy", str(hierarchy), "--output", str(output),
                ]
                stdout = io.StringIO()
                with patch.object(sys, "argv", arguments), contextlib.redirect_stdout(stdout):
                    main()
                self.assertIn("Total species: 2", stdout.getvalue())
                self.assertTrue(output.is_file())

    def test_load_counts_distinct_species_and_rejects_bad_mappings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            taxonomy = root / "taxonomy.txt"
            taxonomy.write_text("species\nclass_name num_images num_gbifID\nGenus one 2 2\nGenus two 1 1\nOther one 1 1\n")
            hierarchy = root / "hierarchy.csv"
            with hierarchy.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["order", "family", "genus", "species"])
                writer.writerows([
                    ["Order", "Family", "Genus", "Genus one"],
                    ["Order", "Family", "Genus", "Genus one"],
                    ["Order", "Family", "Genus", "Genus two"],
                    ["Order", "Family", "Other", "Other one"],
                    ["Order", "Family", "Genus", "Genus ignored"],
                ])
            mappings = load_taxonomy(taxonomy, hierarchy)
            self.assertEqual(family_summary(mappings), {("Order", "Family"): (2, 3, 1.5)})
            output = root / "tree.png"
            labels = []
            positions = {}
            artists = {}
            original_text = Axes.text

            def record_text(axes, x, y, text, *args, **kwargs):
                labels.append(text)
                positions[text] = (x, y)
                artist = original_text(axes, x, y, text, *args, **kwargs)
                artists[text] = artist
                return artist

            with patch.object(Axes, "text", autospec=True, side_effect=record_text):
                plot_taxonomy(mappings, output)
            self.assertTrue(output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            with Image.open(output) as image:
                self.assertEqual(image.width, 2760)
            self.assertIn("Insecta", labels)
            self.assertIn("Order", labels)
            self.assertIn("Family", labels)
            self.assertIn("2 genera", labels)
            self.assertIn("3 species (1.50 sp. / genus)", labels)
            self.assertIn("Genus", labels)
            self.assertIn("Species", labels)
            self.assertEqual(positions["2 genera"][0], positions["Genus"][0])
            self.assertEqual(
                positions["3 species (1.50 sp. / genus)"][0], positions["Species"][0]
            )
            species_artist = artists["3 species (1.50 sp. / genus)"]
            figure = species_artist.figure
            canvas = FigureCanvasAgg(figure)
            canvas.draw()
            renderer = canvas.get_renderer()
            species_box = species_artist.get_window_extent(renderer)
            self.assertLessEqual(species_box.x1, figure.bbox.x1)
            self.assertGreater(species_box.x0, artists["2 genera"].get_window_extent(renderer).x1)
            self.assertNotEqual(positions["2 genera"][1], positions["Other"][1])
            self.assertNotIn("# Genera, # Species (mean species/genus)", labels)
            self.assertIn("Other", labels)
            self.assertIn("Other one", labels)
            self.assertEqual(
                artists["Other"].get_bbox_patch().get_facecolor(),
                artists["Other one"].get_bbox_patch().get_facecolor(),
            )
            self.assertGreaterEqual(artists["Other"].get_fontsize(), 11)
            self.assertIn("2 species", labels)
            for name in ("2 genera", "3 species (1.50 sp. / genus)", "2 species"):
                self.assertEqual(artists[name].get_fontstyle(), "italic")
            for artist in artists.values():
                self.assertEqual(artist.get_ha(), "left")
            self.assertNotIn("Genus one", labels)
            self.assertNotIn("Genus two", labels)

            with hierarchy.open("a") as file:
                file.write("Order,Other,Genus,Genus one\n")
            with self.assertRaisesRegex(ValueError, "Conflicting taxonomy"):
                load_taxonomy(taxonomy, hierarchy)
            hierarchy.write_text("order,family,genus,species\nOrder,Family,Genus,Genus one\n")
            taxonomy.write_text("species\nclass_name num_images num_gbifID\nMissing name 1 1\n")
            with self.assertRaisesRegex(ValueError, "missing from hierarchy"):
                load_taxonomy(taxonomy, hierarchy)

    def test_family_median_is_per_genus_not_mean(self):
        mappings = {
            "A one": ("Order", "Family", "A"),
            "B one": ("Order", "Family", "B"),
            **{
                f"C {index}": ("Order", "Family", "C")
                for index in range(5)
            },
        }
        self.assertEqual(family_summary(mappings), {("Order", "Family"): (3, 7, 1)})

    def test_summary_labels_do_not_overlap_at_print_width(self):
        mappings = {
            f"species-{index}": ("Order", "Family", f"genus-{index % 16}")
            for index in range(22)
        }
        artists = {}
        original_text = Axes.text

        def record_text(axes, x, y, text, *args, **kwargs):
            artist = original_text(axes, x, y, text, *args, **kwargs)
            artists[text] = artist
            return artist

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Axes, "text", autospec=True, side_effect=record_text):
                plot_taxonomy(mappings, Path(tmp) / "tree.png")
        genus = artists["16 genera"]
        species = artists["22 species (1.38 sp. / genus)"]
        canvas = FigureCanvasAgg(genus.figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        self.assertLess(
            genus.get_window_extent(renderer).x1,
            species.get_window_extent(renderer).x0,
        )
        self.assertLessEqual(
            species.get_window_extent(renderer).x1, genus.figure.bbox.x1
        )

    def test_plant_tree_fits_long_taxonomy_labels(self):
        mappings = {
            "Stellaria media": ("Caryophyllales", "Caryophyllaceae", "Stellaria"),
        }
        artists = {}
        original_text = Axes.text

        def record_text(axes, x, y, text, *args, **kwargs):
            artist = original_text(axes, x, y, text, *args, **kwargs)
            artists[text] = artist
            return artist

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Axes, "text", autospec=True, side_effect=record_text):
                plot_taxonomy(mappings, Path(tmp) / "tree.png", domain="plants")
        self.assertIn("Plantae", artists)
        order = artists["Caryophyllales"]
        family = artists["Caryophyllaceae"]
        canvas = FigureCanvasAgg(order.figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        self.assertFalse(
            order.get_bbox_patch().get_window_extent(renderer).overlaps(
                family.get_bbox_patch().get_window_extent(renderer)
            )
        )

    def test_left_aligned_long_labels_fit_in_each_column(self):
        names = [
            "Verylongordernameexample",
            "Verylongfamilynameexample",
            "Verylonggenusnameexample",
            "Verylonggenusnameexample verylongspeciesnameexample",
        ]
        mappings = {names[3]: tuple(names[:3])}
        artists = {}
        original_text = Axes.text

        def record_text(axes, x, y, text, *args, **kwargs):
            artist = original_text(axes, x, y, text, *args, **kwargs)
            artists[text] = artist
            return artist

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Axes, "text", autospec=True, side_effect=record_text):
                plot_taxonomy(mappings, Path(tmp) / "tree.png", domain="plants")
        figure = artists[names[0]].figure
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        boxes = [
            artists[name].get_bbox_patch().get_window_extent(renderer)
            for name in ["Plantae", *names]
        ]
        for left, right in zip(boxes, boxes[1:]):
            self.assertLess(left.x1, right.x0)
        self.assertLessEqual(boxes[-1].x1, figure.bbox.x1)

    def test_expands_families_with_fewer_than_four_genera(self):
        mappings = {
            **{
                f"Small genus {index} species": ("Order", "Small", f"Small genus {index}")
                for index in range(3)
            },
            **{
                f"Large genus {index} species": ("Order", "Large", f"Large genus {index}")
                for index in range(4)
            },
        }
        mappings.update({
            "Average A": ("Order", "Average", "A"),
            "Average B": ("Order", "Average", "B"),
            **{
                f"Average C {index}": ("Order", "Average", "C")
                for index in range(5)
            },
        })
        labels = []
        original_text = Axes.text

        def record_text(axes, x, y, text, *args, **kwargs):
            labels.append(text)
            return original_text(axes, x, y, text, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Axes, "text", autospec=True, side_effect=record_text):
                plot_taxonomy(mappings, Path(tmp) / "tree.png")
        self.assertIn("7 species (2.33 sp. / genus)", labels)
        self.assertIn("4 species (1.00 sp. / genus)", labels)
        self.assertNotIn("3 species (1.00 sp. / genus)", labels)
        for index in range(3):
            self.assertIn(f"Small genus {index}", labels)
            self.assertIn(f"Small genus {index} species", labels)
        for index in range(4):
            self.assertNotIn(f"Large genus {index}", labels)
            self.assertNotIn(f"Large genus {index} species", labels)

    def test_sample_supports_custom_n(self):
        mappings = {
            f"s-{o}-{i}": (f"order-{o}", f"family-{i % 2}", f"genus-{i}")
            for o in range(3) for i in range(6)
        }
        result = sample_species(mappings, 1, n=12)
        self.assertEqual(len(set(result)), 12)
        self.assertEqual(len({mappings[n][0] for n in result}), 3)
        with self.assertRaisesRegex(ValueError, "Cannot select"):
            sample_species(mappings, 1, n=2)

    def test_sample_represents_every_order_and_prefers_distinct_families(self):
        mappings = {}
        for order in range(6):
            for family in range(1 if order == 0 else 2):
                name = f"species-{order}-{family}"
                mappings[name] = (f"order-{order}", f"family-{family}", f"genus-{family}")
        result = sample_species(mappings, 42)
        self.assertEqual(result, sample_species(mappings, 42))
        self.assertEqual(len(result), 10)
        self.assertEqual(len(set(result)), 10)
        by_order = {}
        for name in result:
            order, family, _ = mappings[name]
            by_order.setdefault(order, []).append(family)
        self.assertEqual(len(by_order), 6)
        self.assertTrue(all(1 <= len(families) <= 2 for families in by_order.values()))
        self.assertTrue(all(len(families) == len(set(families)) for families in by_order.values()))
        self.assertEqual(len(by_order["order-0"]), 1)


if __name__ == "__main__":
    unittest.main()
