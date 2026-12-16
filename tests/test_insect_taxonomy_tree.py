import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
from matplotlib.axes import Axes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modeling.plotting.taxonomy_tree import (
    family_summary, load_taxonomy, plot_taxonomy, sample_species,
)


class InsectTaxonomyTreeTest(unittest.TestCase):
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
            original_text = Axes.text

            def record_text(axes, x, y, text, *args, **kwargs):
                labels.append(text)
                return original_text(axes, x, y, text, *args, **kwargs)

            with patch.object(Axes, "text", autospec=True, side_effect=record_text):
                plot_taxonomy(mappings, output)
            self.assertTrue(output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertIn("Insecta", labels)
            self.assertIn("Order", labels)
            self.assertIn("Family", labels)
            self.assertIn("2 genera, 3 species (1.500 species / genus on average)", labels)
            self.assertIn("Genus", labels)
            self.assertIn("Species", labels)
            self.assertNotIn("# Genera, # Species (mean species/genus)", labels)
            self.assertIn("Other", labels)
            self.assertIn("Other one", labels)
            self.assertIn("2 species", labels)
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
        self.assertIn("3 genera, 7 species (2.333 species / genus on average)", labels)
        self.assertIn("4 genera, 4 species (1.000 species / genus on average)", labels)
        self.assertNotIn("3 genera, 3 species (1.000 species / genus on average)", labels)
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
