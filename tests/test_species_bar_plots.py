import contextlib
from functools import partial
import io
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import pandas as pd
from PIL import Image
from torch.utils.data import Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dataset_creation.scripts.data_description import species_bar_plots
from modeling.data_processing import preparation
from modeling.data_processing.preparation import BjergePreparationStrategy, IP102PreparationStrategy
from modeling.runners import runner_data


class SpeciesBarPlotsTest(unittest.TestCase):
    def test_plant_overlap_outputs_gbif_cnw_variants(self):
        figures = []
        close = plt.close

        def capture(figure):
            figures.append(figure)
            close(figure)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture):
            root = Path(tmp)
            species_bar_plots.plot_species_overlap({
                "GBIF": pd.Series({"A a": 10, "B b": 9, "C c": 8, "D d": 7}),
                "CNW": pd.Series({"B b": 2, "D d": 1, "E e": 3}),
            }, "plants", root)
            for suffix in ("", "_labeled", "_shared"):
                self.assertTrue((root / f"gbif_cnw_species_overlap{suffix}.png").is_file())
            counts = pd.read_csv(root / "gbif_cnw_species_overlap.csv", index_col="species")

        self.assertEqual(counts.loc["E e"].to_dict(),
                         {"GBIF": 0, "CNW": 3, "datasets": "CNW"})
        self.assertEqual(counts.loc["B b"].to_dict(),
                         {"GBIF": 9, "CNW": 2, "datasets": "GBIF + CNW"})
        all_axis = figures[0].axes[0]
        self.assertEqual([bar.get_height() for bar in all_axis.patches], [10, 9, 8, 7])
        self.assertEqual([text.get_text() for text in all_axis.get_legend().get_texts()],
                         ["GBIF only (2)", "GBIF + CNW (2)"])
        self.assertEqual(all_axis.get_title(), "Species overlap: GBIF and CNW")
        shared = figures[2].axes[0]
        self.assertEqual([text.get_text() for text in shared.get_xticklabels()], ["B b", "D d"])
        self.assertEqual([bar.get_height() for bar in shared.patches], [9, 7])
        self.assertEqual([text.get_text() for text in shared.get_legend().get_texts()],
                         ["GBIF + CNW (2)"])

    def test_plant_overlap_without_shared_species(self):
        figures = []
        close = plt.close

        def capture(figure):
            figures.append(figure)
            close(figure)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture):
            species_bar_plots.plot_species_overlap({
                "GBIF": pd.Series({"A a": 1}),
                "CNW": pd.Series({"B b": 1}),
            }, "plants", Path(tmp))
        shared = figures[2].axes[0]
        self.assertEqual(len(shared.patches), 0)
        self.assertEqual([text.get_text() for text in shared.texts],
                         ["No species shared with CNW"])

    def test_venn_writes_species_membership_tables(self):
        insects = {
            "GBIF": {"A a", "C c", "Species_B & test"},
            "IP102": {"B b", "C c"},
            "TL": {"C c", "D d"},
        }
        plants = {"GBIF": {"A a", "C c"}, "CNW": {"B b", "C c"}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            species_bar_plots.plot_species_venn(insects, "insects", root)
            species_bar_plots.plot_species_venn(plants, "plants", root)
            insect_table = (root / "insects_species_membership.tex").read_text(encoding="utf-8")
            plant_table = (root / "plants_species_membership.tex").read_text(encoding="utf-8")

        self.assertIn(r"\begin{longtable}{lccc}", insect_table)
        self.assertIn(r"Species & GBIF & IP102 & TL \\", insect_table)
        self.assertIn(r"A a & $\checkmark$ &  &  \\", insect_table)
        self.assertIn(r"B b &  & $\checkmark$ &  \\", insect_table)
        self.assertIn(r"C c & $\checkmark$ & $\checkmark$ & $\checkmark$ \\", insect_table)
        self.assertIn(r"D d &  &  & $\checkmark$ \\", insect_table)
        self.assertIn(r"Species\_B \& test & $\checkmark$ &  &  \\", insect_table)
        self.assertLess(insect_table.index("A a &"), insect_table.index("B b &"))
        self.assertIn(r"Species & GBIF & CNW \\", plant_table)
        self.assertIn(r"B b &  & $\checkmark$ \\", plant_table)
        self.assertIn(r"C c & $\checkmark$ & $\checkmark$ \\", plant_table)

    def test_venn_tables_include_discard_without_changing_circles(self):
        figures = []
        close = plt.close

        def capture(figure):
            figures.append(figure)
            close(figure)

        insects = {"GBIF": {"A a"}, "IP102": {"A a", "B b"}, "TL": {"A a"}}
        plants = {"GBIF": {"A a"}, "CNW": {"A a", "B b"}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture):
            root = Path(tmp)
            species_bar_plots.plot_species_venn(
                insects, "insects", root,
                membership_datasets={
                    "GBIF": insects["GBIF"],
                    "IP102": insects["IP102"],
                    "IP102 (discard)": {"B b"},
                    "TL": insects["TL"],
                },
            )
            species_bar_plots.plot_species_venn(
                plants, "plants", root,
                membership_datasets={**plants, "CNW (discard)": {"B b"}},
            )
            insect_table = (root / "insects_species_membership.tex").read_text(encoding="utf-8")
            plant_table = (root / "plants_species_membership.tex").read_text(encoding="utf-8")

        self.assertIn(r"Species & GBIF & IP102 & IP102 (discard) & TL \\", insect_table)
        self.assertIn(r"A a & $\checkmark$ & $\checkmark$ &  & $\checkmark$ \\", insect_table)
        self.assertIn(r"B b &  & $\checkmark$ & $\checkmark$ &  \\", insect_table)
        self.assertIn(r"Species & GBIF & CNW & CNW (discard) \\", plant_table)
        self.assertIn(r"A a & $\checkmark$ & $\checkmark$ &  \\", plant_table)
        self.assertIn(r"B b &  & $\checkmark$ & $\checkmark$ \\", plant_table)
        self.assertEqual(len(figures[0].axes[0].patches), 3)
        self.assertEqual(len(figures[1].axes[0].patches), 2)

    @unittest.skipUnless(shutil.which("pdflatex"), "pdflatex is not installed")
    def test_membership_table_compiles_across_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            species_bar_plots.plot_species_venn({
                "GBIF": {f"Species_{i} & test" for i in range(150)},
                "IP102": {"Species_1 & test"},
                "TL": {"External species"},
            }, "insects", root)
            (root / "main.tex").write_text(
                "\\documentclass{article}\n"
                "\\usepackage{booktabs}\n\\usepackage{longtable}\n\\usepackage{amssymb}\n"
                "\\begin{document}\n\\input{insects_species_membership.tex}\n\\end{document}\n",
                encoding="utf-8",
            )
            result = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                cwd=root, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            pages = re.search(r"Output written on main\.pdf \((\d+) pages?", result.stdout)
            self.assertIsNotNone(pages, result.stdout)
            self.assertGreater(int(pages.group(1)), 1)

    def test_species_venn_counts_exclusive_regions(self):
        regions = {
            "A": {"a1"}, "B": {"b1", "b2"}, "AB": {"ab1", "ab2", "ab3"},
            "C": {"c1", "c2", "c3", "c4"},
            "AC": {f"ac{i}" for i in range(5)},
            "BC": {f"bc{i}" for i in range(6)},
            "ABC": {f"abc{i}" for i in range(7)},
        }
        datasets = {
            name: set().union(*(species for members, species in regions.items() if key in members))
            for name, key in (("GBIF", "A"), ("IP102", "B"), ("TL", "C"))
        }
        figures = []
        close = plt.close

        def capture(figure):
            figures.append(figure)
            close(figure)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture):
            root = Path(tmp)
            species_bar_plots.plot_species_venn(datasets, "insects", root)
            species_bar_plots.plot_species_venn(
                {"GBIF": {"a", "shared"}, "CNW": {"b", "shared"}}, "plants", root,
            )
            self.assertTrue((root / "insects_species_venn.png").is_file())
            self.assertTrue((root / "plants_species_venn.png").is_file())

        insects = figures[0].axes[0]
        self.assertEqual(insects.get_title(), "Insects: Species overlap")
        self.assertGreaterEqual(insects.title.get_fontsize(), 20)
        self.assertTrue(all(text.get_fontsize() >= 17 for text in insects.texts))
        self.assertEqual(figures[0].texts, [])
        self.assertEqual([text.get_text() for text in insects.texts[:7]],
                         ["1", "2", "3", "4", "5", "6", "7"])
        self.assertEqual([text.get_text() for text in insects.texts[7:]],
                         ["GBIF\n(n=16)", "IP102\n(n=18)", "TL\n(n=22)"])
        for text, membership in zip(insects.texts[:7], [
            (True, False, False), (False, True, False), (True, True, False),
            (False, False, True), (True, False, True), (False, True, True),
            (True, True, True),
        ]):
            x, y = text.get_position()
            self.assertEqual(
                tuple(math.hypot(x - circle.center[0], y - circle.center[1]) < circle.radius
                      for circle in insects.patches),
                membership,
            )
        plants = figures[1].axes[0]
        self.assertEqual(plants.get_title(), "Plants: Species overlap")
        self.assertEqual(figures[1].texts, [])
        self.assertEqual([text.get_text() for text in plants.texts[:3]], ["1", "1", "1"])
        self.assertEqual([text.get_text() for text in plants.texts[3:]],
                         ["GBIF\n(n=2)", "CNW\n(n=2)"])

    def test_species_venn_shows_zero_intersections(self):
        figures = []
        close = plt.close

        def capture(figure):
            figures.append(figure)
            close(figure)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture):
            species_bar_plots.plot_species_venn(
                {"GBIF": {"a"}, "IP102": {"b"}, "TL": {"c"}}, "insects", Path(tmp),
            )
        self.assertEqual([text.get_text() for text in figures[0].axes[0].texts[:7]],
                         ["1", "1", "0", "1", "0", "0", "0"])

    def test_labeled_overlap_condenses_gbif_only_stretches(self):
        names = [f"{letter} a" for letter in "ABCDEFGHIJKL"]
        gbif = pd.Series(range(12, 0, -1), index=names)
        ip102 = pd.Series({"E a": 2, "H a": 3})
        bjerge = pd.Series({"H a": 4})
        figures = []
        close = plt.close

        def capture(figure):
            figures.append(figure)
            close(figure)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture):
            root = Path(tmp)
            species_bar_plots.plot_insect_overlap(gbif, ip102, bjerge, root)
            self.assertTrue((root / "gbif_ip102_tl_species_overlap_labeled.png").is_file())
            self.assertEqual(len(pd.read_csv(root / "gbif_ip102_tl_species_overlap.csv")), 12)

        axis = figures[1].axes[0]
        self.assertEqual([label.get_text() for label in axis.get_xticklabels()], [
            "A a", "... 2 GBIF-only omitted ...", "D a", "E a", "F a", "G a",
            "H a", "I a", "... 2 GBIF-only omitted ...", "L a",
        ])
        self.assertEqual([bar.get_height() for bar in axis.patches], [12, 9, 8, 7, 6, 5, 4, 1])
        self.assertEqual([bar.get_x() + bar.get_width() / 2 for bar in axis.patches],
                         [0, 2, 3, 4, 5, 6, 7, 9])
        self.assertEqual(
            axis.patches[2].get_facecolor(),
            matplotlib.colors.to_rgba(species_bar_plots.OVERLAP_COLORS["GBIF + IP102"]),
        )
        self.assertEqual(
            axis.patches[5].get_facecolor(),
            matplotlib.colors.to_rgba(species_bar_plots.OVERLAP_COLORS["GBIF + IP102 + TL"]),
        )
        self.assertEqual(
            [text.get_text() for text in axis.get_legend().get_texts()],
            ["GBIF only (10)", "GBIF + IP102 (1)", "GBIF + TL (0)", "GBIF + IP102 + TL (1)"],
        )
        self.assertIn("all GBIF species", axis.get_legend().get_title().get_text())
        self.assertEqual(axis.get_xlabel(), "GBIF species")
        axis.set_yticks([0, 1000, 1_000_000])
        canvas = FigureCanvasAgg(figures[1])
        canvas.draw()
        self.assertEqual([label.get_text() for label in axis.get_yticklabels()],
                         ["0", "1,000", "1,000,000"])
        labels = axis.get_xticklabels()
        boxes = [label.get_window_extent(canvas.get_renderer()) for label in labels]
        self.assertTrue(all(label.get_rotation() == 45 for label in labels))
        self.assertTrue(all(box.x0 >= 0 and box.x1 <= figures[1].bbox.width and
                            box.y0 >= 0 and box.y1 <= figures[1].bbox.height for box in boxes))

    def test_insect_overlap_colors_gbif_species_and_records_external_only(self):
        gbif = pd.Series({"A a": 9, "B b": 8, "C c": 7, "D d": 6})
        ip102 = pd.Series({"B b": 2, "D d": 3, "E e": 4, "G g": 5})
        bjerge = pd.Series({"C c": 3, "D d": 4, "F f": 5, "G g": 6})
        figures = []
        close = plt.close

        def capture(figure):
            figures.append(figure)
            close(figure)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture):
            root = Path(tmp)
            species_bar_plots.plot_insect_overlap(gbif, ip102, bjerge, root)
            self.assertTrue((root / "gbif_ip102_tl_species_overlap.png").is_file())
            self.assertTrue((root / "gbif_ip102_tl_species_overlap_shared.png").is_file())
            counts = pd.read_csv(root / "gbif_ip102_tl_species_overlap.csv", index_col="species")

        self.assertEqual(counts.loc["D d"].to_dict(), {
            "GBIF": 6, "IP102": 3, "TL": 4, "datasets": "GBIF + IP102 + TL"
        })
        self.assertEqual(counts.loc["G g"].to_dict(), {
            "GBIF": 0, "IP102": 5, "TL": 6, "datasets": "IP102 + TL"
        })
        axis = figures[0].axes[0]
        self.assertEqual([bar.get_height() for bar in axis.patches], [9, 8, 7, 6])
        self.assertEqual(
            [bar.get_facecolor() for bar in axis.patches],
            [matplotlib.colors.to_rgba(color) for color in species_bar_plots.OVERLAP_COLORS.values()],
        )
        self.assertEqual(
            [text.get_text() for text in axis.get_legend().get_texts()],
            [f"{name} (1)" for name in species_bar_plots.OVERLAP_COLORS],
        )
        self.assertEqual(
            axis.get_xlim(),
            (axis.patches[0].get_x(), axis.patches[-1].get_x() + axis.patches[-1].get_width()),
        )
        self.assertGreaterEqual(axis.title.get_fontsize(), 20)
        self.assertTrue(all(text.get_fontsize() >= 14 for text in axis.get_legend().get_texts()))

        shared = figures[2].axes[0]
        self.assertEqual([label.get_text() for label in shared.get_xticklabels()],
                         ["B b", "C c", "D d"])
        self.assertEqual([bar.get_height() for bar in shared.patches], [8, 7, 6])
        self.assertEqual(
            [bar.get_facecolor() for bar in shared.patches],
            [matplotlib.colors.to_rgba(species_bar_plots.OVERLAP_COLORS[name])
             for name in ("GBIF + IP102", "GBIF + TL", "GBIF + IP102 + TL")],
        )
        self.assertEqual([text.get_text() for text in shared.get_legend().get_texts()],
                         ["GBIF + IP102 (1)", "GBIF + TL (1)", "GBIF + IP102 + TL (1)"])

    def test_overlap_only_plot_when_no_species_are_shared(self):
        figures = []
        close = plt.close

        def capture(figure):
            figures.append(figure)
            close(figure)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture):
            root = Path(tmp)
            species_bar_plots.plot_insect_overlap(
                pd.Series({"A a": 3}), pd.Series({"B b": 2}), pd.Series({"C c": 1}), root,
            )
            self.assertTrue((root / "gbif_ip102_tl_species_overlap_shared.png").is_file())
        axis = figures[2].axes[0]
        self.assertEqual(len(axis.patches), 0)
        self.assertEqual(axis.get_xticks().tolist(), [])
        self.assertEqual([text.get_text() for text in axis.texts],
                         ["No species shared with IP102 or TL"])

    def test_vertical_all_and_top_bottom_plot(self):
        counts = pd.Series(
            list(range(30, 0, -1)),
            index=[f"Species {i}" for i in range(30)],
            name="count",
        )
        figures = []
        close = plt.close

        def capture_figure(figure):
            figures.append(figure)
            close(figure)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture_figure):
            root = Path(tmp)
            species_bar_plots.plot_counts(counts, "gbif_sampled", "insects", root)
            self.assertTrue((root / "gbif_sampled_species_all.png").is_file())
            self.assertTrue((root / "gbif_sampled_species_all_labeled.png").is_file())
            self.assertTrue((root / "gbif_sampled_species_all_compact.png").is_file())
            self.assertTrue((root / "gbif_sampled_species_top_bottom_10.png").is_file())
            self.assertEqual(len(pd.read_csv(root / "gbif_sampled_species_counts.csv")), 30)

        self.assertEqual(len(figures[0].axes[0].patches), 30)
        first, last = figures[0].axes[0].patches[0], figures[0].axes[0].patches[-1]
        self.assertEqual(
            figures[0].axes[0].get_xlim(),
            (first.get_x(), last.get_x() + last.get_width()),
        )
        self.assertEqual(figures[0].axes[0].get_xticks().tolist(), [])
        self.assertEqual(figures[0].axes[0].get_title(), "Samples per species: GBIF full dataset")
        for figure in figures:
            axis = figure.axes[0]
            self.assertGreaterEqual(axis.title.get_fontsize(), 20)
            self.assertGreaterEqual(axis.xaxis.label.get_fontsize(), 17)
            self.assertGreaterEqual(axis.yaxis.label.get_fontsize(), 17)
            self.assertTrue(all(label.get_fontsize() >= 14 for label in axis.get_yticklabels()))
        reduced = figures[1].axes[0]
        self.assertEqual(reduced.get_xlabel(), "Species")
        self.assertEqual(len(reduced.patches), 20)
        self.assertEqual(
            [patch.get_height() for patch in reduced.patches],
            list(range(30, 20, -1)) + list(range(10, 0, -1)),
        )
        self.assertIn("10 omitted", reduced.get_xticklabels()[10].get_text())
        self.assertEqual([text.get_text() for text in reduced.texts],
                         [""] * 10 + [str(value) for value in range(10, 0, -1)])
        canvas = FigureCanvasAgg(figures[1])
        canvas.draw()
        renderer = canvas.get_renderer()
        axis_box = reduced.get_window_extent(renderer)
        for label in reduced.texts:
            if not label.get_text():
                continue
            box = label.get_window_extent(renderer)
            self.assertGreaterEqual(box.x0, axis_box.x0)
            self.assertLessEqual(box.x1, axis_box.x1)
            self.assertLessEqual(box.y1, axis_box.y1)
            self.assertLessEqual(label.get_fontsize(), 12)
        first, last = reduced.patches[0], reduced.patches[-1]
        self.assertLess(first.get_x() - reduced.get_xlim()[0], 0.5)
        self.assertLess(reduced.get_xlim()[1] - (last.get_x() + last.get_width()), 0.5)

        labeled = figures[2].axes[0]
        self.assertEqual([label.get_text() for label in labeled.get_xticklabels()], list(counts.index))
        canvas = FigureCanvasAgg(figures[2])
        canvas.draw()
        renderer = canvas.get_renderer()
        boxes = [label.get_window_extent(renderer) for label in labeled.get_xticklabels()]
        self.assertTrue(all(label.get_fontsize() >= 14 for label in labeled.get_xticklabels()))
        self.assertTrue(all(label.get_rotation() == 45 for label in labeled.get_xticklabels()))
        self.assertTrue(all(box.x0 >= 0 and box.x1 <= figures[2].bbox.width and
                            box.y0 >= 0 and box.y1 <= figures[2].bbox.height for box in boxes))
        compact = figures[3].axes[0]
        self.assertAlmostEqual(figures[3].get_figwidth(), figures[0].get_figwidth() * 0.6)
        self.assertEqual(len(compact.patches), len(counts))
        self.assertEqual([bar.get_height() for bar in compact.patches], list(counts))
        self.assertEqual(compact.get_xticks().tolist(), [])

    def test_long_count_labels_fit_within_bar_widths(self):
        counts = pd.Series(
            [2_000_000 - i * 10_000 for i in range(20)],
            index=[f"Species {i}" for i in range(20)],
        )
        figures = []
        close = plt.close

        def capture(figure):
            figures.append(figure)
            close(figure)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture):
            species_bar_plots.plot_counts(counts, "test", "insects", Path(tmp))

        figure = figures[1]
        figure.set_dpi(200)
        canvas = FigureCanvasAgg(figure)
        axis = figure.axes[0]
        axis.set_yticks([0, 1000, 1_000_000])
        canvas.draw()
        renderer = canvas.get_renderer()
        self.assertEqual([label.get_text() for label in axis.get_yticklabels()],
                         ["0", "1,000", "1,000,000"])
        for label, bar in zip(axis.texts, axis.patches):
            if not label.get_text():
                continue
            label_box = label.get_window_extent(renderer)
            bar_box = bar.get_window_extent(renderer)
            self.assertGreaterEqual(label_box.x0, bar_box.x0)
            self.assertLessEqual(label_box.x1, bar_box.x1)

    def test_counts_only_real_species_and_reduced_plot_has_no_duplicates(self):
        data = pd.DataFrame({"species": ["A a", "A a", "B b", None, "nan", "<UNK>"]})
        with contextlib.redirect_stdout(io.StringIO()) as output:
            counts = species_bar_plots.species_counts(data, "test")
        self.assertEqual(counts.to_dict(), {"A a": 2, "B b": 1})
        self.assertIn("3 without a species label", output.getvalue())
        figures = []
        close = plt.close

        def capture(figure):
            figures.append(figure)
            close(figure)

        with tempfile.TemporaryDirectory() as tmp, patch.object(plt, "close", capture):
            root = Path(tmp)
            species_bar_plots.plot_counts(counts, "cnw_discard", "plants", root)
            self.assertTrue((root / "cnw_discard_species_all_labeled.png").is_file())
            self.assertTrue((root / "cnw_discard_species_all_compact.png").is_file())
        self.assertEqual(len(figures[1].axes[0].patches), 2)
        self.assertEqual([text.get_text() for text in figures[1].axes[0].texts], ["", ""])
        self.assertEqual(figures[1].axes[0].get_title(), "Samples per species: CNW (discard)")
        self.assertEqual([label.get_text() for label in figures[0].axes[0].get_xticklabels()], ["A a", "B b"])
        self.assertEqual(figures[3].axes[0].get_xticks().tolist(), [])

    def test_make_plots_uses_filtered_loader_subsets_for_both_domains(self):
        ranks = {
            "kingdom": ["K", "K"], "phylum": ["P", "P"], "class": ["C", "C"],
            "order": ["O", "O"], "family": ["F", "F"], "genus": ["A", "B"],
            "species": ["A a", "B b"],
        }
        gbif_hierarchy = pd.DataFrame({"gbifID": [1, 2], **ranks}).set_index("gbifID")
        external_hierarchy = pd.DataFrame({"label_id": [1, 2], **ranks}).set_index("label_id")
        external = SimpleNamespace(strategy=SimpleNamespace(
            df=pd.DataFrame({"image_path": ["a", "b", "c"], "label_id": [1, 2, 2]}),
            hierarchy_df=external_hierarchy,
        ))

        def loader(indices):
            return SimpleNamespace(dataset=SimpleNamespace(dataset=Subset(external, indices)))

        for domain, keys in (
            ("insects", ("bjerge_pad", "ip102_pad", "ip102_discard")),
            ("plants", ("cnw_pad", "cnw_discard")),
        ):
            with self.subTest(domain=domain), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for split, identifier in (("train", 1), ("val", 2), ("test", 3)):
                    pd.DataFrame({"gbifID": [identifier], "image_path": [split]}).to_csv(
                        root / f"{split}_moved.csv", index=False
                    )
                gbif = SimpleNamespace(
                    hierarchy_df=gbif_hierarchy, get_label_mappings=lambda: {"species": {}}
                )
                loaders = {
                    key: loader([0] if "discard" in key else [0, 1])
                    for key in keys
                }
                with patch.object(species_bar_plots, "GBIFPreparationStrategy", return_value=gbif), \
                     patch.object(species_bar_plots, "_dataset_paths", return_value={}), \
                     patch.object(species_bar_plots, "_image_transforms", return_value=(None, None)), \
                     patch.object(species_bar_plots, "_build_test_datasets", return_value=(loaders, {}, {}, {})), \
                     patch.object(species_bar_plots, "plot_counts") as plot, \
                     patch.object(species_bar_plots, "plot_insect_overlap") as overlap, \
                     patch.object(species_bar_plots, "plot_species_venn") as venn:
                    species_bar_plots.make_plots(domain, root, root, root)
                self.assertEqual(len(plot.call_args_list), len(keys) + 1)
                self.assertEqual(plot.call_args_list[0].args[0].to_dict(), {"A a": 1, "B b": 1})
                for call, key in zip(plot.call_args_list[1:], keys):
                    expected = {"A a": 1} if "discard" in key else {"A a": 1, "B b": 1}
                    self.assertEqual(call.args[0].to_dict(), expected)
                if domain == "insects":
                    overlap.assert_called_once()
                    self.assertEqual(
                        [value.to_dict() for value in overlap.call_args.args[:3]],
                        [{"A a": 1, "B b": 1}] * 3,
                    )
                else:
                    overlap.assert_not_called()
                venn.assert_called_once()
                self.assertEqual(
                    venn.call_args.args[0],
                    {name: {"A a", "B b"} for name in
                     (("GBIF", "IP102", "TL") if domain == "insects" else ("GBIF", "CNW"))},
                )
                self.assertEqual(
                    venn.call_args.kwargs["membership_datasets"],
                    ({name: {"A a", "B b"} for name in ("GBIF", "IP102", "TL")}
                     | {"IP102 (discard)": {"A a"}}
                     if domain == "insects" else
                     {"GBIF": {"A a", "B b"}, "CNW": {"A a", "B b"},
                      "CNW (discard)": {"A a"}}),
                )

    def test_insect_plots_follow_real_evaluation_loader_and_discard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            taxonomy = {
                "kingdom": "Animalia", "phylum": "Arthropoda", "class": "Insecta",
                "order": "Hymenoptera", "family": "Apidae", "genus": "Bombus",
                "species": "Bombus terrestris",
            }
            pd.DataFrame([{"gbifID": i, **taxonomy} for i in (1, 2, 3)]).to_csv(
                root / "occurrences.csv", index=False
            )
            for split, identifier in (("train", 1), ("val", 2), ("test", 3)):
                pd.DataFrame({"gbifID": [identifier], "image_path": ["unused"]}).to_csv(
                    root / f"{split}_moved.csv", index=False
                )
            bjerge_hierarchy = root / "bjerge_hierarchy.csv"
            ip_hierarchy = root / "ip_hierarchy.csv"
            pd.DataFrame([{"scientific_label_id": 1, **taxonomy}]).to_csv(
                bjerge_hierarchy, index=False
            )
            pd.DataFrame([{"label_id": 1, **taxonomy}]).to_csv(ip_hierarchy, index=False)
            image_paths = []
            for size in (100, 250):
                image_path = root / f"{size}.jpg"
                Image.new("RGB", (size, size), "green").save(image_path)
                image_paths.append(str(image_path))
            bjerge_manifest = root / "bjerge.csv"
            ip_manifest = root / "ip.csv"
            pd.DataFrame({
                "image_path": image_paths,
                "species_name": ["Hymenoptera Apidae Bombus terrestris"] * 2,
            }).to_csv(bjerge_manifest, index=False)
            pd.DataFrame({"image_path": image_paths, "label_id": [1, 1]}).to_csv(
                ip_manifest, index=False
            )
            paths = {
                "bjerge_images": root,
                "bjerge_hierarchy": bjerge_hierarchy,
                "ip102_images": root,
                "ip102_hierarchy": ip_hierarchy,
            }
            with patch.object(species_bar_plots, "_dataset_paths", return_value=paths), \
                 patch.object(runner_data, "BjergePreparationStrategy",
                              partial(BjergePreparationStrategy, prepared_data_path=bjerge_manifest)), \
                 patch.object(runner_data, "IP102PreparationStrategy",
                              partial(IP102PreparationStrategy, prepared_data_path=ip_manifest)), \
                 patch.object(species_bar_plots, "plot_counts") as plot:
                species_bar_plots.make_plots("insects", root, root, root)
            observed = {
                call.args[1]: call.args[0].to_dict()
                for call in plot.call_args_list
            }
            self.assertEqual(observed, {
                "gbif_sampled": {"Bombus terrestris": 3},
                "bjerge_pad_resize": {"Bombus terrestris": 2},
                "ip102_pad_resize": {"Bombus terrestris": 2},
                "ip102_discard": {"Bombus terrestris": 1},
            })

    def test_plant_plots_follow_real_evaluation_loader_and_discard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            taxonomy = {
                "kingdom": "Plantae", "phylum": "Tracheophyta", "class": "Liliopsida",
                "order": "Poales", "family": "Poaceae", "genus": "Avena",
                "species": "Avena fatua",
            }
            pd.DataFrame([{"gbifID": i, **taxonomy} for i in (1, 2, 3)]).to_csv(
                root / "occurrences.csv", index=False
            )
            for split, identifier in (("train", 1), ("val", 2), ("test", 3)):
                pd.DataFrame({"gbifID": [identifier], "image_path": ["unused"]}).to_csv(
                    root / f"{split}_moved.csv", index=False
                )
            hierarchy = root / "cnw_hierarchy.csv"
            pd.DataFrame([{"scientific_label_id": 1, **taxonomy}]).to_csv(
                hierarchy, index=False
            )
            for size in (100, 250):
                Image.new("RGB", (size, size), "green").save(root / f"{size}.jpg")
                (root / f"{size}.csv").write_text(f"0,0,{size},{size},1,0,0\n")
            paths = {"cnw_images": root, "cnw_bboxes": root, "cnw_hierarchy": hierarchy}
            prepared = root / "prepared.csv"
            prepared.write_text("existing manifest\n")
            with patch.object(species_bar_plots, "_dataset_paths", return_value=paths), \
                 patch.object(preparation, "PREPARED_DATA_NAME_CNW", str(prepared)), \
                 patch.object(species_bar_plots, "plot_counts") as plot:
                species_bar_plots.make_plots("plants", root, root, root)
            self.assertEqual(prepared.read_text(), "existing manifest\n")
            self.assertFalse((root / "cnw_valid_idx.csv").exists())
            observed = {
                call.args[1]: call.args[0].to_dict()
                for call in plot.call_args_list
            }
            self.assertEqual(observed, {
                "gbif_sampled": {"Avena fatua": 3},
                "cnw_pad_resize": {"Avena fatua": 2},
                "cnw_discard": {"Avena fatua": 1},
            })
            for suffix in ("", "_labeled", "_shared"):
                self.assertTrue((root / f"gbif_cnw_species_overlap{suffix}.png").is_file())
            self.assertTrue((root / "gbif_cnw_species_overlap.csv").is_file())
            self.assertTrue((root / "plants_species_venn.png").is_file())
            self.assertTrue((root / "plants_species_membership.tex").is_file())


if __name__ == "__main__":
    unittest.main()
