from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import torch
from PIL import Image

from config import COLOR_PALETTE


class ModelPlotter:
    def __init__(self, output_dir, domain="insects"):
        if domain not in {"plants", "insects"}:
            raise ValueError("domain must be either 'plants' or 'insects'")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.domain = domain
        self.colors = COLOR_PALETTE[domain]
        self.confusion_cmap = LinearSegmentedColormap.from_list(
            f"{domain}_confusion",
            ["#FFFFFF", self.colors["dark"]],
        )

    @staticmethod
    def _to_number(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().item()
        if hasattr(value, "item"):
            return value.item()
        return value

    def plot_training_history(self, history, filename="loss_curve.png"):
        if not history:
            return None

        rows = [
            {
                "epoch": self._to_number(entry["epoch"]) + 1,
                "train_loss": self._to_number(entry["train"]["loss"]),
                "val_loss": self._to_number(entry["val"]["loss"]),
            }
            for entry in history
        ]
        history_df = pd.DataFrame(rows)
        history_df.to_csv(self.output_dir / "loss_history.csv", index=False)
        return self.plot_loss_history(history_df, filename)

    def plot_loss_history(self, history_df, filename="loss_curve.png"):
        required_columns = {"epoch", "train_loss", "val_loss"}
        missing_columns = required_columns - set(history_df.columns)
        if missing_columns:
            raise ValueError(f"Loss history is missing columns: {sorted(missing_columns)}")
        if history_df.empty:
            return None

        fig, ax = plt.subplots()
        ax.plot(
            history_df["epoch"],
            history_df["train_loss"],
            color=self.colors["dark"],
            label="Train",
        )
        ax.plot(
            history_df["epoch"],
            history_df["val_loss"],
            color=self.colors["mid"],
            label="Validation",
        )
        ax.set(xlabel="Epoch", ylabel="Loss", title="Training and validation loss")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=200)
        plt.close(fig)
        return output_path

    def plot_confusion_matrix(
        self,
        confusion,
        filename="species_confusion_matrix.png",
        title="Species confusion matrix",
    ):
        if confusion.empty:
            return None

        figure_size = max(8, min(18, len(confusion) * 0.65))
        fig, ax = plt.subplots(figsize=(figure_size, figure_size))
        image = ax.imshow(
            confusion.to_numpy(),
            interpolation="nearest",
            cmap=self.confusion_cmap,
        )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

        x_labels = [str(label) for label in confusion.columns]
        y_labels = [str(label) for label in confusion.index]
        ax.set(
            xlabel="Predicted class",
            ylabel="True class",
            title=title,
        )
        ax.set_xticks(range(len(x_labels)), labels=x_labels)
        ax.set_yticks(range(len(y_labels)), labels=y_labels)
        plt.setp(ax.get_xticklabels(), rotation=90, ha="center")
        fig.tight_layout()

        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def plot_single_species_confusion(
        self,
        confusion,
        true_species,
        filename="species_confusion_xylocopa_iris.png",
    ):
        if confusion.empty or len(confusion) != 1:
            return None

        values = confusion.to_numpy()
        fig, ax = plt.subplots(figsize=(9, 2.8))
        image = ax.imshow(
            values,
            interpolation="nearest",
            aspect="auto",
            cmap=self.confusion_cmap,
        )
        fig.colorbar(image, ax=ax, fraction=0.035, pad=0.04)

        column_labels = [str(label) for label in confusion.columns]
        ax.set_xticks(range(len(column_labels)), labels=column_labels)
        ax.set_yticks([0], labels=[true_species])
        ax.set_xlabel("Prediction outcome")
        ax.set_ylabel("True species")
        ax.set_title(f"Predictions for {true_species}")
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right")

        threshold = values.max() / 2 if values.size else 0
        for column_index, value in enumerate(values[0]):
            ax.text(
                column_index,
                0,
                str(int(value)),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontweight="bold",
            )

        fig.tight_layout()
        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def plot_species_prediction_donut(
        self,
        prediction_counts,
        true_species,
        filename="species_prediction_distribution.png",
    ):
        required_columns = {"predicted_species", "count"}
        missing_columns = required_columns - set(prediction_counts.columns)
        if missing_columns:
            raise ValueError(f"Prediction counts are missing columns: {sorted(missing_columns)}")

        prediction_counts = prediction_counts.loc[prediction_counts["count"] > 0].copy()
        if prediction_counts.empty:
            return None

        labels = prediction_counts["predicted_species"].astype(str).tolist()
        counts = prediction_counts["count"].astype(int).tolist()
        total = sum(counts)
        error_indices = [
            index
            for index, label in enumerate(labels)
            if not label.startswith("Correct:") and label != "Other errors"
        ]
        colors: list[str | tuple[float, float, float, float]] = [
            self.colors["light"]
        ] * len(labels)
        for rank, index in enumerate(error_indices):
            color_position = 1.0 - 0.65 * rank / max(1, len(error_indices) - 1)
            colors[index] = self.confusion_cmap(color_position)
        if labels and labels[0].startswith("Correct:"):
            colors[0] = "#FFFFFF"
        for index, label in enumerate(labels):
            if label == "Other errors":
                colors[index] = self.colors["light"]

        fig, ax = plt.subplots(figsize=(10, 7))
        wedges, _ = ax.pie(
            counts,
            startangle=90,
            counterclock=False,
            colors=colors,
            wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 1.5},
        )
        ax.text(
            0,
            0,
            f"{total}\nimages",
            ha="center",
            va="center",
            fontsize=15,
            fontweight="bold",
            color=self.colors["dark"],
        )
        ax.set_title(f"Predictions for {true_species}", fontsize=17, fontweight="bold")

        legend_labels = [
            f"{label}: {count} ({count / total:.1%})"
            for label, count in zip(labels, counts)
        ]
        ax.legend(
            wedges,
            legend_labels,
            title="Predicted class",
            loc="center left",
            bbox_to_anchor=(1.0, 0.5),
            frameon=False,
        )
        ax.set_aspect("equal")
        fig.tight_layout()

        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def plot_species_misclassification_examples(
        self,
        misclassifications,
        correct_examples,
        id_to_name,
        filename="species_misclassification_examples.png",
        max_examples=5,
        hardest_class_ids=None,
    ):
        if misclassifications.empty:
            return None

        correct_by_class = (
            correct_examples.drop_duplicates("true_class_id")
            .set_index("true_class_id")["image_path"]
            .to_dict()
        )
        if hardest_class_ids is not None:
            selected_class_ids = list(hardest_class_ids)[:max_examples]
        else:
            selected_class_ids = (
                misclassifications.groupby("true_class_id")
                .size()
                .sort_values(ascending=False)
                .head(max_examples)
                .index.tolist()
            )
        if not selected_class_ids:
            return None

        fig, axes = plt.subplots(max_examples, 2, figsize=(12, 4 * max_examples))
        axes = axes.reshape(max_examples, 2)

        for row_index, class_id in enumerate(selected_class_ids):
            true_class_id = int(class_id)
            class_mistakes = misclassifications[
                misclassifications["true_class_id"] == class_id
            ]
            left_axis, right_axis = axes[row_index]

            if class_mistakes.empty:
                left_axis.text(0.5, 0.5, "No misclassified image found", ha="center", va="center")
                right_axis.text(0.5, 0.5, "No predicted species available", ha="center", va="center")
                left_axis.axis("off")
                right_axis.axis("off")
                continue

            mistake = class_mistakes.iloc[0]
            predicted_class_id = int(mistake["predicted_class_id"])
            true_name = mistake.get("true_species")
            if true_name is None or pd.isna(true_name):
                true_name = id_to_name.get(true_class_id, str(true_class_id))
            predicted_name = mistake.get("predicted_species")
            if predicted_name is None or pd.isna(predicted_name):
                predicted_name = id_to_name.get(predicted_class_id, str(predicted_class_id))

            try:
                with Image.open(mistake["image_path"]) as image:
                    left_axis.imshow(image.convert("RGB"))
                left_axis.set_title(
                    f"Misclassified: {true_name} predicted as {predicted_name}",
                    color=self.colors["dark"],
                    fontsize=10,
                )
            except (OSError, TypeError, ValueError) as error:
                left_axis.text(0.5, 0.5, f"Could not load image\n{error}", ha="center", va="center")
            left_axis.axis("off")

            correct_image_path = correct_by_class.get(predicted_class_id)
            if correct_image_path is None:
                right_axis.text(
                    0.5,
                    0.5,
                    f"No correct example available\nfor {predicted_name}",
                    ha="center",
                    va="center",
                )
            else:
                try:
                    with Image.open(correct_image_path) as image:
                        right_axis.imshow(image.convert("RGB"))
                    right_axis.set_title(
                        f"Example of {predicted_name}",
                        color=self.colors["dark"],
                        fontsize=10,
                    )
                except (OSError, TypeError, ValueError) as error:
                    right_axis.text(0.5, 0.5, f"Could not load image\n{error}", ha="center", va="center")
            right_axis.axis("off")

        for row_index in range(len(selected_class_ids), max_examples):
            axes[row_index, 0].axis("off")
            axes[row_index, 1].axis("off")

        fig.suptitle(
            "Species misclassifications and predicted-class examples",
            y=0.995,
            fontsize=18
        )
        fig.tight_layout(rect=(0, 0, 1, 0.994))
        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        return output_path