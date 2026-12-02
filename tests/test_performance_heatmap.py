from pathlib import Path
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modeling.plotting.plotting import ModelPlotter
from modeling.plotting.performance_heatmap import (
    dataset_display_name,
    main as performance_heatmap_main,
    reconstruct_ip102_performance,
)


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
    def test_cli_plots_available_runs_when_another_performance_file_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = ["model/first", "model/missing", "model/last"]
            for run in (runs[0], runs[2]):
                run_dir = root / run
                run_dir.mkdir(parents=True)
                performance().to_csv(run_dir / "gbif_test_species_performance.csv", index=False)
            figures = []
            close = plt.close

            def capture(fig):
                figures.append(fig)
                close(fig)

            stderr = StringIO()
            with patch("sys.argv", [
                "performance_heatmap.py", "--results_dir", str(root),
                "--runs", *runs, "--model_labels", "First", "Missing", "Last",
                "--output_dir", str(root / "plots"),
            ]), patch.object(plt, "close", capture), redirect_stderr(stderr):
                performance_heatmap_main()

            self.assertEqual(len(list((root / "plots").glob("*.png"))), 2)
            self.assertEqual(
                [fig.axes[0].get_title() for fig in figures],
                ["Hierarchical performance on GBIF test: First",
                 "Hierarchical performance on GBIF test: Last"],
            )
            self.assertIn("model/missing", stderr.getvalue())
            self.assertIn("gbif_test_species_performance.csv", stderr.getvalue())

    def test_cli_errors_when_no_performance_files_exist(self):
        with tempfile.TemporaryDirectory() as tmp, patch("sys.argv", [
            "performance_heatmap.py", "--results_dir", tmp,
            "--runs", "model/missing",
        ]):
            with self.assertRaisesRegex(FileNotFoundError, "gbif_test_species_performance.csv"):
                performance_heatmap_main()

    def test_cli_reconstructs_unseen_ip102_species_from_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = "vanilla_single/100_epochs"
            run_dir = root / run
            run_dir.mkdir(parents=True)
            dataset = "ip102_resize_test"
            pd.DataFrame({
                "class_name": ["A", "<UNK>"],
                "support": [1, 2],
                "species_accuracy": [1.0, 0.0],
            }).to_csv(run_dir / f"{dataset}_species_performance.csv", index=False)
            images = ["/ip102/0/a.jpg", "/ip102/1/b.jpg", "/ip102/2/c.jpg"]
            manifest = root / "manifest.csv"
            pd.DataFrame({"image_path": images, "label_id": [0, 1, 2]}).to_csv(
                manifest, index=False
            )
            hierarchy = root / "hierarchy.csv"
            pd.DataFrame({
                "label_id": [0, 1, 2],
                "species": ["A", "Unseen X", "Unseen Y"],
                "order": ["O", "O", "O"],
                "family": ["F", "F", "F"],
                "genus": ["G", "G", "G"],
            }).to_csv(hierarchy, index=False)
            tree = root / "tree.json"
            tree.write_text(json.dumps([[0, 0, 0, 0], [0, 0, 0, 2]]))
            for level, correct_name in (
                ("order", "O"), ("family", "F"), ("genus", "G"), ("species", "A")
            ):
                predictions = [correct_name, correct_name, correct_name]
                ids = [0, 0, 0]
                if level in ("family", "genus"):
                    predictions[2] = "Other"
                    ids[2] = 1
                if level == "species":
                    predictions[1] = "<UNK>"
                    ids[1] = 2
                pd.DataFrame({
                    "dataset_index": [0, 1, 2],
                    "image_path": images,
                    "predicted_class_id": ids,
                    f"predicted_{level}": predictions,
                }).to_csv(run_dir / f"{dataset}_{level}_all_predictions.csv", index=False)
            species_file = root / "species.txt"
            species_file.write_text("Unseen X\nUnseen Y\n")
            figures = []
            close = plt.close

            def capture(fig):
                figures.append(fig)
                close(fig)

            with patch("sys.argv", [
                "performance_heatmap.py", "--results_dir", str(root),
                "--runs", run, "--dataset_key", dataset,
                "--output_dir", str(root / "plots"),
                "--species_file", str(species_file), "--no-support",
                "--ip102_manifest", str(manifest), "--ip102_hierarchy", str(hierarchy),
                "--prediction_tree", str(tree),
            ]), patch.object(plt, "close", capture):
                performance_heatmap_main()

            self.assertEqual(len(figures), 1)
            ax = figures[0].axes[0]
            self.assertEqual(
                ax.get_title(),
                "Hierarchical performance on IP102 (resize): Vanilla single",
            )
            self.assertEqual(
                [label.get_text() for label in ax.get_yticklabels()],
                ["All species", "Unseen X", "Unseen Y"],
            )
            self.assertEqual(
                [text.get_text() for text in ax.texts],
                ["1.00", "0.67", "0.67", "0.33", "0.33", "0.33",
                 "1.00", "1.00", "1.00", "0.00", "0.00", "0.00",
                 "1.00", "0.00", "0.00", "0.00", "0.00", "1.00"],
            )
            genus_path = run_dir / f"{dataset}_genus_all_predictions.csv"
            genus_predictions = pd.read_csv(genus_path)
            genus_predictions.loc[0, "image_path"] = "/wrong.jpg"
            genus_predictions.to_csv(genus_path, index=False)
            with self.assertRaisesRegex(ValueError, "Prediction rows do not match"):
                reconstruct_ip102_performance(
                    run_dir, dataset, manifest, hierarchy, tree
                )

    def test_ip102_dataset_name_is_always_capitalized(self):
        for variant in ("pad", "resize", "discard"):
            with self.subTest(variant=variant):
                self.assertEqual(
                    dataset_display_name(f"ip102_{variant}_test"), f"IP102 ({variant})"
                )

    def test_bjerge_heatmap_titles_use_tl(self):
        self.assertEqual(dataset_display_name("bjerge_pad_test"), "TL (pad)")
        self.assertEqual(dataset_display_name("bjerge_resize_test"), "TL (resize)")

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
