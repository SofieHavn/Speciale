import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modeling.plotting import plot_openplant_confusion


class ConfusionPlotTest(unittest.TestCase):
    def test_reduced_matrix_labels_fit_without_overlap(self):
        for n_classes in (21, 80):
            with self.subTest(n_classes=n_classes), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                rows = []
                pairs = [(1, i, 5) for i in range(2, 7)] + [(1, 1, 75)]
                pairs += [(i, 1, 1) for i in range(7, n_classes + 1)]
                pairs += [(i, i, 99) for i in range(7, n_classes + 1)]
                for true_id, predicted_id, count in pairs:
                    rows.extend({
                        "true_class_id": true_id,
                        "predicted_class_id": predicted_id,
                        "true_species": f"Species {true_id}",
                        "predicted_species": f"Species {predicted_id}",
                        "image_path": "unused",
                    } for _ in range(count))
                predictions = root / "predictions.csv"
                pd.DataFrame(rows).to_csv(predictions, index=False)
                figures = []
                close = plt.close

                def capture_figure(fig):
                    figures.append(fig)
                    close(fig)

                with patch.object(plt, "close", capture_figure), patch(
                    "matplotlib.figure.Figure.savefig"
                ), patch.object(plot_openplant_confusion, "show_example"), \
                     contextlib.redirect_stdout(io.StringIO()):
                    plot_openplant_confusion.plot_confusion(
                        predictions, root, "test", top5_only=True
                    )

                fig = figures[0]
                FigureCanvasAgg(fig)
                fig.canvas.draw()
                ax = fig.axes[0]
                renderer = fig.canvas.get_renderer()
                for labels, coordinate in ((ax.get_xticklabels(), 0), (ax.get_yticklabels(), 1)):
                    visible = [
                        label for label in labels
                        if label.get_visible() and label.get_text()
                        and 0 <= label.get_position()[coordinate] < n_classes
                    ]
                    if n_classes == 21:
                        self.assertEqual([int(label.get_text()) for label in visible], list(range(21)))
                    else:
                        self.assertLess(len(visible), n_classes)
                    boxes = [label.get_window_extent(renderer) for label in visible]
                    for index, box in enumerate(boxes):
                        for other in boxes[index + 1:]:
                            self.assertFalse(box.overlaps(other))

    def test_reduced_matrix_and_stacked_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "example.png"
            Image.new("RGB", (224, 224), "green").save(image)
            rows = []
            for true_id, predicted_id, count in [
                (10, 20, 4), (10, 30, 3), (10, 40, 2), (10, 60, 1),
                (10, 10, 1), (20, 10, 3), (20, 30, 2), (20, 20, 5),
                (50, 10, 1), (50, 50, 19), (60, 60, 10),
                (70, 80, 1), (70, 70, 19), (80, 80, 20),
            ]:
                rows.extend({
                    "true_class_id": true_id,
                    "predicted_class_id": predicted_id,
                    "true_species": f"Species {true_id}",
                    "predicted_species": f"Species {predicted_id}",
                    "image_path": str(image),
                } for _ in range(count))
            predictions = root / "predictions.csv"
            pd.DataFrame(rows).to_csv(predictions, index=False)
            figures = []
            close = plt.close

            def capture_figure(fig):
                figures.append(fig)
                close(fig)

            with patch.object(plt, "close", capture_figure), patch(
                "matplotlib.figure.Figure.savefig"
            ), contextlib.redirect_stdout(io.StringIO()):
                plot_openplant_confusion.plot_confusion(predictions, root, "test")
                plot_openplant_confusion.plot_confusion(
                    predictions, root, "test", top5_only=True
                )

            prefix = root / "test_species_openplant_confusion_v3"
            full = pd.read_csv(f"{prefix}_class_index.csv")
            reduced = pd.read_csv(f"{prefix}_top5_class_index.csv")
            top = pd.read_csv(f"{prefix}_top5_top_confusions.csv")
            self.assertEqual(full["class_id"].tolist(), [10, 20, 30, 40, 50, 60, 70, 80])
            self.assertEqual(reduced["class_id"].tolist(), [10, 20, 30, 40, 50, 60])
            self.assertEqual(reduced["matrix_index"].tolist(), list(range(6)))
            for pair in top.itertuples():
                self.assertEqual(reduced.iloc[pair.true_index]["class_id"], pair.true_class_id)
                self.assertEqual(
                    reduced.iloc[pair.predicted_index]["class_id"], pair.predicted_class_id
                )
            matrix = figures[1].axes[0].images[0].get_array()
            self.assertAlmostEqual(matrix[0, 1], 4 / 11)
            self.assertAlmostEqual(matrix[4, 0], 1 / 20)
            for figure in figures:
                self.assertTrue(
                    all(np.isclose(circle.radius, np.sqrt(2) / 2)
                        for circle in figure.axes[0].patches)
                )
                badges = [text for text in figure.texts if text.get_bbox_patch() is not None]
                self.assertEqual([badge.get_text() for badge in badges], ["1", "2", "3", "4", "5"])
                self.assertTrue(
                    all(badge.get_bbox_patch().get_facecolor() == to_rgba("cyan")
                        for badge in badges)
                )
            for i in range(len(top)):
                true_axis, predicted_axis = figures[1].axes[2 + 2 * i:4 + 2 * i]
                self.assertAlmostEqual(true_axis.get_position().x0, predicted_axis.get_position().x0)
                self.assertGreater(true_axis.get_position().y0, predicted_axis.get_position().y0)
                self.assertLess(true_axis.get_position().y1, figures[1].axes[0].get_position().y0)


if __name__ == "__main__":
    unittest.main()
