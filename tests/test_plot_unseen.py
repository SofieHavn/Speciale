import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/modeling/plotting"))
import plot_unseen


class UnseenSummaryTest(unittest.TestCase):
    def test_unseen_summary_is_sample_weighted_and_plot_groups_summaries(self):
        labels = ["Seen", "Unseen A", "Unseen A", "Unseen A", "Unseen B"]
        predictions = pd.DataFrame({
            "image_path": [f"image{i}" for i in range(len(labels))],
            "predicted_order": ["O", "O", "O", "Wrong", "Wrong"],
            "predicted_family": ["F"] * len(labels),
            "predicted_genus": ["G"] * len(labels),
            "order_prediction_id": [0, 0, 0, 1, 1],
            "family_prediction_id": [0] * len(labels),
            "genus_prediction_id": [0] * len(labels),
        })
        manifest = pd.DataFrame({
            "image_path": predictions["image_path"],
            "species": labels,
            "order": ["O"] * len(labels),
            "family": ["F"] * len(labels),
            "genus": ["G"] * len(labels),
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree = root / "tree.json"
            tree.write_text(json.dumps([[0, 0, 0, 0]]), encoding="utf-8")
            with patch.object(plot_unseen, "load_external_predictions", return_value=predictions), \
                 patch.object(plot_unseen, "load_ip102_manifest", return_value=manifest), \
                 contextlib.redirect_stdout(io.StringIO()):
                result = plot_unseen.evaluate(
                    root, "ip102_resize_test", root, root, tree,
                    ["Unseen A", "Unseen B", "Absent"],
                )

            unseen = result.iloc[2]
            self.assertEqual(unseen["class_name"], "All species (only unseen)")
            self.assertEqual(unseen["support"], 4)
            self.assertEqual(unseen["order_accuracy"], 0.5)
            self.assertEqual(unseen["fpa3"], 0.5)
            self.assertEqual(unseen["tice3"], 0.5)
            self.assertEqual(result.iloc[0]["support"], 5)
            self.assertEqual(result.iloc[1]["support"], 1)
            self.assertTrue(pd.isna(result.iloc[-1]["order_accuracy"]))

            figures = []
            close = plt.close

            def capture_figure(fig):
                figures.append(fig)
                close(fig)

            with patch.object(plt, "close", capture_figure), patch(
                "matplotlib.figure.Figure.savefig"
            ):
                plot_unseen.plot(result, root / "plot", "Unseen")
            ax = figures[0].axes[0]
            self.assertEqual(list(ax.lines[0].get_ydata()), [2.5, 2.5])
            self.assertEqual(
                [label.get_fontweight() for label in ax.get_yticklabels()[:4]],
                ["bold", "bold", "bold", "normal"],
            )
            self.assertTrue(all(text.get_fontweight() == "bold" for text in ax.texts[:15]))
            self.assertEqual(ax.texts[15].get_fontweight(), "normal")

    def test_unseen_summary_with_no_matching_observations(self):
        predictions = pd.DataFrame({
            "image_path": ["image"],
            "predicted_order": ["O"], "predicted_family": ["F"], "predicted_genus": ["G"],
            "order_prediction_id": [0], "family_prediction_id": [0],
            "genus_prediction_id": [0],
        })
        manifest = pd.DataFrame({
            "image_path": ["image"], "species": ["Seen"],
            "order": ["O"], "family": ["F"], "genus": ["G"],
        })
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp) / "tree.json"
            tree.write_text(json.dumps([[0, 0, 0, 0]]), encoding="utf-8")
            with patch.object(plot_unseen, "load_external_predictions", return_value=predictions), \
                 patch.object(plot_unseen, "load_ip102_manifest", return_value=manifest), \
                 contextlib.redirect_stdout(io.StringIO()):
                result = plot_unseen.evaluate(
                    Path(tmp), "ip102_resize_test", Path(tmp), Path(tmp), tree, ["Absent"]
                )
        self.assertEqual(result.iloc[2]["support"], 0)
        self.assertTrue(result.iloc[2][plot_unseen.METRICS].isna().all())


if __name__ == "__main__":
    unittest.main()
