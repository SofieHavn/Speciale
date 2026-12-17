import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.transforms import Bbox as MatplotlibBbox
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torchvision import transforms
import re

PROJECT_SRC = Path(__file__).resolve().parents[2]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from config import COLOR_PALETTE
from modeling.data_processing.image_transforms import evaluation_geometry
from modeling.data_processing.preparation import (
    BjergePreparationStrategy,
    CropAndWeedPreparationStrategy,
    IP102PreparationStrategy,
)


CORRECT_GENUS_OTHER_ERRORS = "Correct genus: other errors"
OTHER_ERRORS = "Other errors"
LOSS_MAX_EPOCHS = {"insects": 65, "plants": 50}


def maximum_visible_loss(histories, domain):
    if domain not in LOSS_MAX_EPOCHS:
        raise ValueError("domain must be either 'plants' or 'insects'")
    max_epoch = LOSS_MAX_EPOCHS[domain]
    maxima = []
    for history in histories:
        missing = {"epoch", "train_loss", "val_loss"} - set(history.columns)
        if missing:
            raise ValueError(f"Loss history is missing columns: {sorted(missing)}")
        if history.empty:
            raise ValueError("Loss history is empty")
        epochs = pd.to_numeric(history["epoch"], errors="raise")
        if not np.isfinite(epochs).all():
            raise ValueError("Loss history contains non-finite epochs")
        visible = epochs.between(0, max_epoch)
        if not visible.any():
            raise ValueError(f"Loss history has no epochs in the plotted range 0–{max_epoch}")
        losses = history.loc[visible, ["train_loss", "val_loss"]].apply(
            pd.to_numeric, errors="raise"
        )
        if not np.isfinite(losses.to_numpy()).all():
            raise ValueError(
                f"Loss history contains non-finite values in epochs 0–{max_epoch}"
            )
        maxima.append(float(losses.to_numpy().max()))
    if not maxima:
        raise ValueError("No loss histories provided")
    maximum = max(maxima)
    if maximum <= 0:
        raise ValueError("Maximum loss must exceed the y-axis minimum of 0.0")
    return maximum


def prediction_matches_genus(prediction, true_species):
    target_parts = true_species.split()
    prediction_parts = prediction.removeprefix("Correct: ").split()
    return bool(target_parts) and (
        prediction == CORRECT_GENUS_OTHER_ERRORS
        or bool(prediction_parts) and prediction_parts[0] == target_parts[0]
    )


def _exclude_unknown_species(dataframe, columns, id_to_name=None):
    filtered = dataframe
    for column in columns:
        if column in filtered.columns:
            is_unknown = (
                filtered[column]
                .astype("string")
                .str.strip()
                .str.casefold()
                .eq("<unk>")
                .fillna(False)
            )
            filtered = filtered.loc[~is_unknown]
    if id_to_name is not None:
        for column in ("true_class_id", "predicted_class_id"):
            if column not in filtered.columns:
                continue
            names = filtered[column].map(
                lambda class_id: id_to_name.get(int(class_id), "")
                if pd.notna(class_id)
                else ""
            )
            is_unknown = names.astype("string").str.strip().str.casefold().eq("<unk>")
            filtered = filtered.loc[~is_unknown]
    return filtered


def _dataset_display_name(dataset):
    names = {"ip102": "IP102", "cnw": "CNW", "bjerge": "TL", "gbif": "GBIF"}
    return names.get(dataset.lower().split("_", 1)[0], dataset)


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
            ["#FFFFFF", self.colors["mid"]],
        )

    @staticmethod
    def _to_number(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().item()
        if hasattr(value, "item"):
            return value.item()
        return value

    @staticmethod
    def _prepare_plot_image(image):
        image = image.convert("RGB")
        image.thumbnail((224, 224), resample=Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (224, 224), (255, 255, 255))
        left = (224 - image.width) // 2
        top = (224 - image.height) // 2
        canvas.paste(image, (left, top))
        return canvas

    @staticmethod
    def _load_plot_image(image_path, bbox=None, transform=None):
        with Image.open(image_path) as image:
            image = image.convert("RGB")

            if isinstance(bbox, str) and bbox.startswith("Bbox("):
                coordinates = {
                    key: int(value)
                    for key, value in re.findall(
                        r"(left|top|right|bottom)=(-?\d+)",
                        bbox
                    )
                }

                if set(coordinates) != {"left", "top", "right", "bottom"}:
                    raise ValueError(f"Invalid bbox: {bbox}")

                image = image.crop((
                    coordinates["left"],
                    coordinates["top"],
                    coordinates["right"],
                    coordinates["bottom"],
                ))

            if transform is not None:
                return transform(image)
            return ModelPlotter._prepare_plot_image(image)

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

    def plot_loss_history(
        self,
        history_df,
        filename="loss_curve.png",
        early_stop_epoch=None,
        model_name=None,
        max_loss=None,
    ):
        required_columns = {"epoch", "train_loss", "val_loss"}
        missing_columns = required_columns - set(history_df.columns)
        if missing_columns:
            raise ValueError(f"Loss history is missing columns: {sorted(missing_columns)}")
        if history_df.empty:
            return None

        if max_loss is None:
            max_loss = maximum_visible_loss([history_df], self.domain)
        if not np.isfinite(max_loss) or max_loss <= 0:
            raise ValueError("Maximum loss must be finite and exceed 0.0")
        if model_name is not None and model_name.casefold().startswith("consistency-aware"):
            max_loss = 2.0

        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        ax.plot(
            history_df["epoch"],
            history_df["train_loss"],
            color=self.colors["mid"],
            label="Train",
        )
        ax.plot(
            history_df["epoch"],
            history_df["val_loss"],
            color=self.colors["complementary"],
            label="Validation",
        )
        if early_stop_epoch is not None:
            selected_epoch = pd.to_numeric(
                history_df["epoch"], errors="coerce"
            )
            selected_point = history_df.loc[
                selected_epoch == float(early_stop_epoch)
            ]
            if not selected_point.empty:
                ax.scatter(
                    selected_point["epoch"],
                    selected_point["val_loss"],
                    s=20,
                    color=self.colors["accent"],
                    edgecolors=self.colors["dark"],
                    linewidths=0.5,
                    zorder=5,
                    label=f"Selected epoch ({early_stop_epoch:g})",
                )
        ax.set_xlim(0, LOSS_MAX_EPOCHS[self.domain])
        ax.set_ylim(0, max_loss)
        ax.set_xticks(np.arange(0, LOSS_MAX_EPOCHS[self.domain] + 1, 10))
        ax.set_xlabel("Epoch", fontsize=20)
        ax.set_ylabel("Loss", fontsize=20)
        title = "Training and validation loss"
        if model_name is not None:
            title += f": {model_name}"
        ax.set_title(title, fontsize=20)
        ax.tick_params(axis="both", labelsize=20)
        ax.legend(fontsize=20)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=200)
        plt.close(fig)
        return output_path

    @staticmethod
    def training_support_from_manifest(manifest, species_column="species"):
        """Count training images per species in a manifest with a species column."""
        if species_column not in manifest.columns:
            raise ValueError(f"Training manifest is missing column: {species_column}")
        return manifest[species_column].dropna().astype(str).value_counts().to_dict()

    def plot_hierarchical_performance_heatmap(
        self,
        performance_df,
        top_n=30,
        filename="species_hierarchical_performance_heatmap.png",
        species=None,
        training_support=None,
        include_overall=True,
        title=None,
    ):
        """Plot per-species hierarchical metrics.

        title: figure title; defaults to a description of the species selection.
        species: names to plot in the given order; overrides the top_n hardest
            species (lowest species accuracy).
        training_support: species name -> number of training images, shown as
            "(n=x)" after each name.
        include_overall: add an "All species" row at the top with each metric
            averaged over all evaluated species, weighted by evaluation support.
        """
        required_columns = {"class_name", "support", "species_accuracy"}
        missing_columns = required_columns - set(performance_df.columns)
        if missing_columns:
            raise ValueError(
                "Species performance data is missing columns: "
                f"{sorted(missing_columns)}"
            )
        if species is None and top_n <= 0:
            raise ValueError("top_n must be greater than zero")

        metric_columns = [
            "order_accuracy",
            "family_accuracy",
            "genus_accuracy",
            "species_accuracy",
            "fpa",
            "tice",
        ]
        available_columns = [
            column for column in metric_columns if column in performance_df.columns
        ]
        evaluated = performance_df.loc[performance_df["support"] > 0]
        if species is not None:
            species = list(dict.fromkeys(species))
            if not species:
                raise ValueError("species must contain at least one name")
            indexed = evaluated.drop_duplicates("class_name").set_index("class_name")
            missing_species = [name for name in species if name not in indexed.index]
            if missing_species:
                raise ValueError(
                    "Species not found with positive support: "
                    f"{', '.join(missing_species)}"
                )
            selected = indexed.loc[species].reset_index()
        else:
            selected = evaluated.sort_values(
                ["species_accuracy", "class_name"], ascending=True
            ).head(top_n)
        if selected.empty:
            return None

        heatmap_data = selected.set_index("class_name")[available_columns].astype(float)
        row_labels = [str(name) for name in heatmap_data.index]
        if training_support is not None:
            row_labels = [
                f"{name} (n={int(training_support.get(name, 0)):,})"
                for name in row_labels
            ]
        if include_overall:
            weights = evaluated["support"].to_numpy(dtype=float)
            overall = {}
            for column in available_columns:
                column_values = evaluated[column].to_numpy(dtype=float)
                valid = ~np.isnan(column_values)
                overall[column] = (
                    np.average(column_values[valid], weights=weights[valid])
                    if valid.any() and weights[valid].sum() > 0
                    else np.nan
                )
            overall_label = "All species"
            if training_support is not None:
                total_training = sum(
                    int(training_support.get(str(name), 0))
                    for name in evaluated["class_name"].drop_duplicates()
                )
                overall_label += f" (n={total_training:,})"
            heatmap_data = pd.concat(
                [pd.DataFrame([overall], index=["All species"]), heatmap_data]
            )
            row_labels = [overall_label, *row_labels]

        values = heatmap_data.to_numpy(dtype=float)
        quality_values = values.copy()
        if "tice" in available_columns:
            tice_column = available_columns.index("tice")
            quality_values[:, tice_column] = 1.0 - values[:, tice_column]
        fig, ax = plt.subplots(
            figsize=(10, max(6, len(heatmap_data) * 0.3))
        )
        image = ax.imshow(
            quality_values,
            aspect="auto",
            cmap="PiYG",
            vmin=0.0,
            vmax=1.0,
        )
        ax.set_xticks(range(len(available_columns)))
        ax.set_xticklabels(
            {
                "order_accuracy": "Order acc",
                "family_accuracy": "Family acc",
                "genus_accuracy": "Genus acc",
                "species_accuracy": "Species acc",
                "fpa": "FPA",
                "tice": "TICE",
            }[column]
            for column in available_columns
        )
        ax.set_yticks(range(len(heatmap_data)))
        ax.set_yticklabels(row_labels)
        species_count = len(heatmap_data) - int(include_overall)
        if title is not None:
            ax.set_title(title)
        elif species is not None:
            ax.set_title(f"Hierarchical Performance: {species_count} Selected Species")
        else:
            ax.set_title(f"Hierarchical Performance: {species_count} Hardest Species")
        ax.set_xlabel("Metric")
        ax.set_ylabel("Species")
        ax.tick_params(axis="x", labelrotation=45)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
        if include_overall:
            ax.axhline(0.5, color="black", linewidth=2)
            ax.get_yticklabels()[0].set_fontweight("bold")

        for row_index in range(values.shape[0]):
            for column_index in range(values.shape[1]):
                value = values[row_index, column_index]
                if pd.notna(value):
                    ax.text(
                        column_index,
                        row_index,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontweight="bold" if include_overall and row_index == 0 else None,
                    )

        colorbar = fig.colorbar(image, ax=ax)
        colorbar.set_label("Normalized score")
        fig.tight_layout()

        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return output_path

    @staticmethod
    def _build_species_confusion_matrix(
        misclassifications,
        species_performance,
        target_species,
    ):
        required_mistake_columns = {
            "true_class_id",
            "predicted_class_id",
            "true_species",
            "predicted_species",
        }
        missing = required_mistake_columns - set(misclassifications.columns)
        if missing:
            raise ValueError(
                "Species misclassification data is missing columns: "
                f"{sorted(missing)}"
            )
        required_performance_columns = {"class_id", "class_name", "support"}
        missing = required_performance_columns - set(species_performance.columns)
        if missing:
            raise ValueError(
                "Species performance data is missing columns: "
                f"{sorted(missing)}"
            )

        performance = species_performance.copy()
        performance["_species"] = performance["class_name"].where(
            performance["class_name"].notna(),
            "Class " + performance["class_id"].astype(str),
        ).astype(str).str.strip()
        support_by_species = (
            performance.groupby("_species")["support"].sum().astype(int).to_dict()
        )
        if target_species not in support_by_species:
            return None, {}

        mistakes = misclassifications.copy()
        for column, id_column in (
            ("true_species", "true_class_id"),
            ("predicted_species", "predicted_class_id"),
        ):
            mistakes[f"_{column}"] = mistakes[column].where(
                mistakes[column].notna(),
                "Class " + mistakes[id_column].astype(str),
            ).astype(str).str.strip()

        true_species = mistakes["_true_species"]
        predicted_species = mistakes["_predicted_species"]
        related_species = set(
            predicted_species.loc[true_species == target_species]
        ) | set(true_species.loc[predicted_species == target_species])
        related_species.discard(target_species)
        species_names = [target_species, *sorted(related_species)]
        confusion = pd.DataFrame(
            0,
            index=species_names,
            columns=species_names,
            dtype=int,
        )

        selected_mistakes = mistakes.loc[
            true_species.isin(species_names)
            & predicted_species.isin(species_names)
        ]
        pair_counts = selected_mistakes.groupby(
            ["_true_species", "_predicted_species"]
        ).size()
        for (true_name, predicted_name), count in pair_counts.items():
            confusion.loc[true_name, predicted_name] = int(count)

        all_errors_by_true_species = true_species.value_counts()
        for species_name in species_names:
            support = support_by_species.get(species_name, 0)
            errors = int(all_errors_by_true_species.get(species_name, 0))
            if errors > support:
                raise ValueError(
                    f"Misclassification count for {species_name!r} ({errors}) "
                    f"exceeds its support ({support})"
                )
            confusion.loc[species_name, species_name] = support - errors

        return confusion, support_by_species

    def plot_species_confusion_matrix(
        self,
        misclassifications,
        species_performance,
        target_species,
        filename="species_confusion_matrix.png",
    ):
        confusion, support_by_species = self._build_species_confusion_matrix(
            misclassifications,
            species_performance,
            target_species,
        )
        if confusion is None:
            return None

        counts = confusion.to_numpy(dtype=int)
        supports = np.array(
            [support_by_species.get(species, 0) for species in confusion.index],
            dtype=float,
        )
        percentages = np.divide(
            counts * 100.0,
            supports[:, None],
            out=np.zeros_like(counts, dtype=float),
            where=supports[:, None] > 0,
        )
        figure_size = (
            max(8, len(confusion.columns) * 0.9),
            max(6, len(confusion.index) * 0.7),
        )
        fig, ax = plt.subplots(figsize=figure_size)
        image = ax.imshow(
            percentages,
            cmap=self.confusion_cmap,
            vmin=0,
            vmax=100,
            aspect="auto",
        )
        ax.set_xticks(range(len(confusion.columns)))
        ax.set_xticklabels(confusion.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(confusion.index)))
        ax.set_yticklabels(
            [
                f"{species} (n={support_by_species.get(species, 0)})"
                for species in confusion.index
            ]
        )
        ax.set_xlabel("Predicted species")
        ax.set_ylabel("True species (support)")
        ax.set_title(f"Species Confusions for {target_species}")

        for row_index in range(counts.shape[0]):
            for column_index in range(counts.shape[1]):
                count = counts[row_index, column_index]
                percentage = percentages[row_index, column_index]
                text_color = "white" if percentage > 55 else self.colors["dark"]
                ax.text(
                    column_index,
                    row_index,
                    f"{count}\n{percentage:.1f}%",
                    ha="center",
                    va="center",
                    color=text_color,
                )

        colorbar = fig.colorbar(image, ax=ax)
        colorbar.set_label("Percent of true-species support")
        fig.tight_layout()

        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=250, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def plot_species_prediction_donut(
        self,
        prediction_counts,
        true_species,
        filename="species_prediction_distribution.png",
        example_images=None,
        dataset_label=None,
    ):
        required_columns = {"predicted_species", "count"}
        missing_columns = required_columns - set(prediction_counts.columns)
        if missing_columns:
            raise ValueError(f"Prediction counts are missing columns: {sorted(missing_columns)}")

        prediction_counts = prediction_counts.loc[prediction_counts["count"] > 0].copy()
        if prediction_counts.empty:
            return None

        prediction_counts["predicted_species"] = prediction_counts[
            "predicted_species"
        ].astype(str)
        count_by_label = (
            prediction_counts.set_index("predicted_species")["count"]
            .astype(int)
            .to_dict()
        )
        def _is_correct_genus(label):
            return prediction_matches_genus(label, true_species)

        def _error_order(label):
            if label == CORRECT_GENUS_OTHER_ERRORS:
                group = 1
            elif _is_correct_genus(label):
                group = 0
            elif label == OTHER_ERRORS:
                group = 3
            else:
                group = 2
            return group, -count_by_label[label], label.casefold()

        correct_labels = [
            label
            for label in prediction_counts["predicted_species"]
            if label.startswith("Correct:")
        ]
        error_labels = sorted(
            (
                label
                for label in prediction_counts["predicted_species"]
                if not label.startswith("Correct:")
            ),
            key=_error_order,
        )
        labels = correct_labels + error_labels
        counts = [count_by_label[label] for label in labels]
        total = sum(counts)
        species_colors = [
            color
            for palette_name, palette in COLOR_PALETTE.items()
            for color in palette.values()
            if palette_name not in {"plants", "eval", self.domain}
        ]
        colors = []
        next_species_color = 0
        for label in labels:
            if label.startswith("Correct:"):
                colors.append(COLOR_PALETTE["eval"]["correct"])
            else:
                colors.append(
                    species_colors[next_species_color % len(species_colors)]
                )
                next_species_color += 1

        fig = plt.figure(figsize=(10, 7))
        grid = fig.add_gridspec(2, 2, width_ratios=[1.5, 1], height_ratios=[1.5, 4.5])
        ax = fig.add_subplot(grid[:, 0])
        image_axis = fig.add_subplot(grid[0, 1])
        legend_axis = fig.add_subplot(grid[1, 1])
        image_axis.axis("off")
        legend_axis.axis("off")
        if example_images is not None:
            if "image_path" not in example_images.columns:
                raise ValueError("Species examples are missing the image_path column")
            reported_error = False
            for _, example in example_images.iterrows():
                image_path = example["image_path"]
                if pd.isna(image_path):
                    continue
                try:
                    image = self._load_plot_image(image_path, example.get("bbox"))
                except (OSError, TypeError, ValueError) as error:
                    if not reported_error:
                        print(f"Could not load species example {image_path}: {error}")
                        reported_error = True
                    continue
                image_axis.imshow(image)
                break
            else:
                print(f"No usable example image found for {true_species}")
        outer_radius = 1.0
        donut_width = 0.3
        inner_ring_radius = outer_radius - donut_width
        inner_ring_width = 0.12
        wedges, _ = ax.pie(
            counts,
            startangle=90,
            counterclock=False,
            radius=outer_radius,
            colors=colors,
            wedgeprops={
                "width": donut_width,
                "edgecolor": "white",
                "linewidth": 1.5,
            },
        )
        start_angle = 90.0
        for label, count in zip(labels, counts):
            sweep = 360.0 * count / total
            if _is_correct_genus(label):
                ax.add_patch(
                    Wedge(
                        (0, 0),
                        inner_ring_radius,
                        start_angle - sweep,
                        start_angle,
                        width=inner_ring_width,
                        facecolor=COLOR_PALETTE["eval"]["muted_correct"],
                        edgecolor="white",
                        linewidth=0.5,
                        zorder=4,
                    )
                )
            start_angle -= sweep
        correct_genus_count = sum(
            count for label, count in zip(labels, counts) if _is_correct_genus(label)
        )
        genus_accuracy_label = (
            f"Genus {correct_genus_count / total:.0%}" if total else "Genus n/a"
        )
        ax.text(
            0,
            0,
            f"{total} images\n{genus_accuracy_label}",
            ha="center",
            va="center",
            fontsize=10,
            color=self.colors["dark"],
            zorder=5,
        )
        ax.set_title(
            f"Predictions for {true_species}", fontsize=18,
            pad=26 if dataset_label is not None else None,
        )
        if dataset_label is not None:
            ax.text(
                0.5, 1.02, dataset_label, transform=ax.transAxes,
                ha="center", va="bottom", fontsize=11,
            )

        legend_labels = [
            f"{label}: {count} ({count / total:.1%})"
            for label, count in zip(labels, counts)
        ]
        legend = legend_axis.legend(
            wedges,
            legend_labels,
            title="Predicted class",
            loc="upper left",
            frameon=False,
        )
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bounds = [
            artist.get_window_extent(renderer)
            for artist in [*wedges, *ax.texts, ax.title, legend]
        ]
        if image_axis.images:
            bounds.append(image_axis.images[0].get_window_extent(renderer))
        tight_bbox = MatplotlibBbox.union(bounds).transformed(
            fig.dpi_scale_trans.inverted()
        ).padded(0.1)

        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=200, bbox_inches=tight_bbox)
        plt.close(fig)
        return output_path

    def plot_ca_prediction_confidence_distributions(
        self,
        distributions,
        filename="ca_prediction_confidence_distributions.png",
    ):
        required_columns = {
            "level",
            "source",
            "temperature",
            "bin_left",
            "bin_right",
            "fraction",
        }
        missing_columns = required_columns - set(distributions.columns)
        if missing_columns:
            raise ValueError(
                "Prediction distributions are missing columns: "
                f"{sorted(missing_columns)}"
            )

        levels = [
            level
            for level in ("order", "family", "genus")
            if level in set(distributions["level"])
        ]
        if not levels:
            return None

        temperatures = sorted(
            distributions.loc[
                distributions["source"] == "induced", "temperature"
            ].dropna().unique()
        )
        temperature_colors = plt.cm.viridis(
            np.linspace(0.08, 0.9, max(len(temperatures), 1))
        )
        fig, axes = plt.subplots(
            2,
            len(levels),
            figsize=(5 * len(levels), 7.5),
            sharey=True,
            squeeze=False,
        )

        for column_index, level in enumerate(levels):
            level_data = distributions.loc[distributions["level"] == level]
            classifier_data = level_data.loc[
                level_data["source"] == "classifier"
            ].sort_values("bin_left")
            baseline_induced_data = level_data.loc[
                (level_data["source"] == "induced")
                & (level_data["temperature"] == 1.0)
            ].sort_values("bin_left")

            baseline_ax = axes[0, column_index]
            if not classifier_data.empty:
                bin_centers = (
                    classifier_data["bin_left"]
                    + classifier_data["bin_right"]
                ) / 2
                baseline_ax.plot(
                    bin_centers,
                    classifier_data["fraction"],
                    color=self.colors["dark"],
                    linestyle="--",
                    linewidth=2,
                    label="Classifier (unscaled)",
                )
            if not baseline_induced_data.empty:
                bin_centers = (
                    baseline_induced_data["bin_left"]
                    + baseline_induced_data["bin_right"]
                ) / 2
                baseline_ax.plot(
                    bin_centers,
                    baseline_induced_data["fraction"],
                    color=self.colors["mid"],
                    linewidth=1.8,
                    label="Induced (T=1, unscaled)",
                )

            temperature_ax = axes[1, column_index]
            if not classifier_data.empty:
                bin_centers = (
                    classifier_data["bin_left"]
                    + classifier_data["bin_right"]
                ) / 2
                temperature_ax.plot(
                    bin_centers,
                    classifier_data["fraction"],
                    color=self.colors["dark"],
                    linestyle="--",
                    linewidth=2,
                    label="Classifier (fixed reference)",
                )
            for temperature, color in zip(temperatures, temperature_colors):
                induced_data = level_data.loc[
                    (level_data["source"] == "induced")
                    & (level_data["temperature"] == temperature)
                ].sort_values("bin_left")
                if induced_data.empty:
                    continue
                bin_centers = (
                    induced_data["bin_left"] + induced_data["bin_right"]
                ) / 2
                temperature_ax.plot(
                    bin_centers,
                    induced_data["fraction"],
                    color=color,
                    linewidth=1.8,
                    label=f"Induced T={temperature:g}",
                )

            for row_index, ax in enumerate(
                (baseline_ax, temperature_ax)
            ):
                ax.set_title(level.capitalize() if row_index == 0 else "")
                ax.set_xlabel("Maximum class probability")
                ax.set_xlim(0, 1)
                ax.grid(True, alpha=0.25)

        axes[0, 0].set_ylabel("Unscaled baseline\nFraction per confidence bin")
        axes[1, 0].set_ylabel("Temperature sweep\nFraction per confidence bin")
        baseline_handles, baseline_labels = (
            axes[0, 0].get_legend_handles_labels()
        )
        temperature_handles, temperature_labels = (
            axes[1, 0].get_legend_handles_labels()
        )
        fig.legend(
            baseline_handles,
            baseline_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=max(len(baseline_labels), 1),
            frameon=False,
        )
        fig.legend(
            temperature_handles,
            temperature_labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.02),
            ncol=min(len(temperature_labels), 4),
            frameon=False,
        )
        fig.suptitle(
            "Classifier and induced confidence distributions",
            y=1.02,
        )
        fig.tight_layout(rect=(0, 0.12, 1, 0.91))

        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def plot_true_vs_predicted_labels(
        self,
        predictions,
        level="species",
        filename="true_vs_predicted_labels.png",
        top_outliers=5,
    ):
        required_columns = {
            "true_class_id",
            "predicted_class_id",
            "true_" + level,
            "predicted_" + level,
            "confidence",
            "is_correct",
        }
        missing_columns = required_columns - set(predictions.columns)
        if missing_columns:
            raise ValueError(
                "Prediction data is missing columns: "
                f"{sorted(missing_columns)}"
            )
        if predictions.empty:
            return None

        predictions = predictions.copy()
        predictions["is_correct"] = predictions["is_correct"].astype(bool)
        predictions["sample_index"] = np.arange(len(predictions))
        errors = predictions.loc[~predictions["is_correct"]].nlargest(
            top_outliers,
            "confidence",
        )
        correct = predictions.loc[predictions["is_correct"]]
        mistakes = predictions.loc[~predictions["is_correct"]]

        fig, (ax, outlier_ax) = plt.subplots(
            1,
            2,
            figsize=(14, 7),
            gridspec_kw={"width_ratios": [3, 2]},
        )

        def plot_points(frame, *, color, label, marker="o", size=15, alpha=0.35):
            if frame.empty:
                return
            indices = frame["sample_index"].to_numpy(dtype=float)
            ax.scatter(
                indices,
                frame["true_class_id"].to_numpy(dtype=float),
                c=color,
                label=f"True label — {label}",
                marker="o",
                s=size,
                alpha=alpha,
                rasterized=True,
            )
            ax.scatter(
                indices,
                frame["predicted_class_id"].to_numpy(dtype=float),
                c=color,
                label=f"Predicted — {label}",
                marker="x",
                s=size,
                alpha=alpha,
                rasterized=True,
            )

        plot_points(correct, color=self.colors["mid"], label="Correct")
        plot_points(mistakes, color=self.colors["complementary"], label="Incorrect")
        plot_points(
            errors,
            color=self.colors["accent"],
            label="Top confident errors",
            marker="*",
            size=130,
            alpha=0.95,
        )

        ax.set(
            xlabel="Test sample index",
            ylabel=f"True/predicted {level} class ID",
            title=f"All {len(predictions)} test-sample predictions",
        )
        ax.set_xlim(-0.5, max(len(predictions) - 0.5, 0.5))

        id_to_name = {}
        for _, row in predictions.iterrows():
            id_to_name[int(row["true_class_id"])] = str(row["true_" + level])
            id_to_name[int(row["predicted_class_id"])] = str(row["predicted_" + level])

        if len(correct) <= 30:
            tick_labels = [
                id_to_name.get(int(class_id), str(int(class_id)))
                for class_id in correct["true_class_id"]
            ]
            ax.set_xticks(correct["true_class_id"], labels=tick_labels, rotation=45, ha="right")
            ax.set_yticks(correct["true_class_id"], labels=tick_labels)

        ax.legend(frameon=False, loc="best")
        ax.grid(True, alpha=0.2)

        outlier_ax.axis("off")
        outlier_ax.set_title(
            f"Most confident errors ({len(errors)})",
            loc="left",
        )
        if errors.empty:
            outlier_ax.text(0, 0.9, "No misclassified samples", va="top")
        else:
            lines = []
            for _, row in errors.iterrows():
                true_name = str(row["true_" + level])
                predicted_name = str(row["predicted_" + level])
                lines.append(
                    f"Sample {int(row['dataset_index'])}\n"
                    f"{true_name}  ->  {predicted_name}\n"
                    f"Confidence: {row['confidence']:.1%}"
                )
            outlier_ax.text(
                0,
                0.9,
                "\n\n".join(lines),
                va="top",
                fontsize=10,
                linespacing=1.35,
            )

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
        gbif_reference=None,
    ):
        misclassifications = _exclude_unknown_species(
            misclassifications,
            ("true_species", "predicted_species"),
            id_to_name,
        )
        correct_by_class = {}
        if {"true_class_id", "image_path"}.issubset(correct_examples.columns):
            columns = ["image_path"]

            if "bbox" in correct_examples.columns:
                columns.append("bbox")

            correct_by_class = (
                correct_examples.drop_duplicates("true_class_id")
                .set_index("true_class_id")[columns]
                .to_dict("index")
            )
        if hardest_class_ids is not None:
            selected_class_ids = [
                class_id
                for class_id in hardest_class_ids
                if str(id_to_name.get(int(class_id), "")).strip().casefold()
                != "<unk>"
            ][:max_examples]
        elif misclassifications.empty:
            selected_class_ids = []
        else:
            selected_class_ids = (
                misclassifications.groupby("true_class_id")
                .size()
                .sort_values(ascending=False)
                .head(max_examples)
                .index.tolist()
            )

        debug_species = {"Bombus pascuorum", "Bombus hortorum"}
        selected_ids = {int(class_id) for class_id in selected_class_ids}
        dataset_species = set()
        for examples in (misclassifications, correct_examples):
            if "true_species" in examples.columns:
                dataset_species.update(
                    examples["true_species"].dropna().astype(str).str.strip()
                )
            elif "true_class_id" in examples.columns:
                dataset_species.update(
                    id_to_name.get(int(class_id))
                    for class_id in examples["true_class_id"].dropna().unique()
                )

        gbif_paths = {}
        references = None
        if gbif_reference is not None and {"species", "image_path"}.issubset(
            gbif_reference.columns
        ):
            references = gbif_reference.dropna(subset=["species", "image_path"])
            requested_species = set()
            for class_id in selected_class_ids:
                class_mistakes = misclassifications.loc[
                    misclassifications["true_class_id"] == class_id
                ]
                if class_mistakes.empty:
                    continue
                predicted_name = class_mistakes.iloc[0].get("predicted_species")
                if predicted_name is None or pd.isna(predicted_name):
                    predicted_name = id_to_name.get(
                        int(class_mistakes.iloc[0]["predicted_class_id"])
                    )
                if predicted_name is not None and not pd.isna(predicted_name):
                    requested_species.add(str(predicted_name).strip())
            requested_species.update(debug_species)

            for species in requested_species:
                species_rows = references.loc[
                    references["species"].astype(str).str.strip() == species
                ]
                existing_paths = [
                    Path(str(path))
                    for path in species_rows["image_path"]
                    if Path(str(path)).is_file()
                ]
                gbif_paths[species] = (
                    existing_paths[0] if existing_paths else None
                )
                if species not in debug_species:
                    print(
                        f"[species-misclassifications] GBIF fallback lookup "
                        f"for {species}: {len(species_rows)} matching rows, "
                        f"image={gbif_paths[species]}"
                    )

        for species in sorted(debug_species):
            species_rows = misclassifications.loc[
                misclassifications["true_species"].astype("string").str.strip()
                == species
            ] if "true_species" in misclassifications.columns else misclassifications.iloc[0:0]
            class_ids = sorted(
                int(class_id)
                for class_id in species_rows["true_class_id"].dropna().unique()
            )
            selected_species_ids = [
                class_id for class_id in class_ids if class_id in selected_ids
            ]
            print(
                f"[species-misclassifications] {species}: "
                f"present in dataset true labels={species in dataset_species}; "
                f"{len(species_rows)} matching mistake rows; "
                f"true class IDs={class_ids}; "
                f"selected for plot={bool(selected_species_ids)}; "
                f"GBIF fallback image={gbif_paths.get(species)}"
            )
            if not species_rows.empty:
                image_path = species_rows.iloc[0].get("image_path")
                print(
                    f"[species-misclassifications] {species}: first source image="
                    f"{image_path!s}; exists={Path(str(image_path)).is_file()}"
                )
            elif species in id_to_name.values():
                mapped_ids = [
                    class_id
                    for class_id, name in id_to_name.items()
                    if name == species
                ]
                print(
                    f"[species-misclassifications] {species}: found in ID/name "
                    f"mapping as {mapped_ids}, but no matching true-species rows"
                )
            else:
                print(
                    f"[species-misclassifications] {species}: absent from "
                    "misclassification rows and ID/name mapping"
                )

        if not selected_class_ids:
            return None

        row_count = max_examples
        fig, axes = plt.subplots(row_count, 2, figsize=(12, 4 * row_count))
        axes = axes.reshape(row_count, 2)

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

            if true_name in debug_species:
                source_image_path = Path(str(mistake["image_path"]))
                print(
                    f"[species-misclassifications] plotting {true_name}: "
                    f"source image={source_image_path}; "
                    f"exists={source_image_path.is_file()}"
                )

            try:
                left_axis.imshow(
                    self._load_plot_image(
                        mistake["image_path"],
                        mistake.get("bbox"),
                    )
                )
                
                left_axis.set_title(
                    f"Misclassified: {true_name} predicted as {predicted_name}",
                    color="#222222",
                    fontsize=12,
                    fontweight="normal",
                )
            except (OSError, TypeError, ValueError) as error:
                if true_name in debug_species:
                    print(
                        f"[species-misclassifications] failed to open "
                        f"{true_name} source image: {error}"
                    )
                left_axis.text(0.5, 0.5, f"Could not load image\n{error}", ha="center", va="center")
            left_axis.axis("off")

            correct_example = correct_by_class.get(predicted_class_id)

            if correct_example is None:
                gbif_image_path = gbif_paths.get(str(predicted_name).strip())
                if gbif_image_path is not None:
                    try:
                        with Image.open(gbif_image_path) as image:
                            right_axis.imshow(self._prepare_plot_image(image))
                        right_axis.set_title(
                            f"{predicted_name} (GBIF)",
                            color="#222222",
                            fontsize=12,
                            fontweight="normal",
                        )
                        print(
                            f"[species-misclassifications] using GBIF fallback "
                            f"for predicted {predicted_name} in row for "
                            f"{true_name}: {gbif_image_path}"
                        )
                    except (OSError, TypeError, ValueError) as error:
                        print(
                            f"[species-misclassifications] failed to open GBIF "
                            f"fallback for predicted {predicted_name}: {error}"
                        )
                        right_axis.text(
                            0.5,
                            0.5,
                            f"Could not load GBIF image\n{error}",
                            ha="center",
                            va="center",
                        )
                else:
                    right_axis.text(
                        0.5,
                        0.5,
                        f"No correct example available\nfor {predicted_name}",
                        ha="center",
                        va="center",
                    )
            else:
                try:
                    right_axis.imshow(
                        self._load_plot_image(
                            correct_example["image_path"],
                            correct_example.get("bbox"),
                        )
                    )
                    
                    
                except (OSError, TypeError, ValueError) as error:
                    right_axis.text(0.5, 0.5, f"Could not load image\n{error}", ha="center", va="center")
            right_axis.axis("off")

        for row_index in range(len(selected_class_ids), row_count):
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

    def plot_cross_dataset_species_examples(
        self,
        misclassifications,
        gbif_reference,
        filename="species_cross_dataset_examples.png",
        max_examples=5,
        image_path=None,
        image_bbox=None,
        dataset_name="Test",
        preprocessing_variant=None,
    ):
        required_mistake_columns = {
            "image_path",
            "true_species",
            "predicted_species",
        }
        missing_mistake_columns = required_mistake_columns - set(
            misclassifications.columns
        )
        if missing_mistake_columns:
            raise ValueError(
                "Misclassification data is missing columns: "
                f"{sorted(missing_mistake_columns)}"
            )
        required_reference_columns = {"image_path", "species"}
        missing_reference_columns = required_reference_columns - set(
            gbif_reference.columns
        )
        if missing_reference_columns:
            raise ValueError(
                "GBIF reference data is missing columns: "
                f"{sorted(missing_reference_columns)}"
            )
        if max_examples <= 0:
            raise ValueError("max_examples must be greater than zero")
        dataset_parts = dataset_name.lower().split("_")
        strategies = {
            "bjerge": BjergePreparationStrategy,
            "ip102": IP102PreparationStrategy,
            "cnw": CropAndWeedPreparationStrategy,
        }
        source_strategy = strategies.get(dataset_parts[0])
        if preprocessing_variant is None:
            preprocessing_variant = (
                dataset_parts[1]
                if len(dataset_parts) > 1 and dataset_parts[1] in {"pad", "resize", "discard"}
                else "pad"
            )
        if preprocessing_variant not in {"pad", "resize", "discard"}:
            raise ValueError(f"Unknown preprocessing variant: {preprocessing_variant}")
        evaluation_transform = transforms.Compose(evaluation_geometry())

        def source_transform(image):
            if source_strategy is None:
                if dataset_parts[0] == "gbif":
                    return evaluation_transform(image)
                return self._prepare_plot_image(image)
            if preprocessing_variant == "pad":
                image = source_strategy._pad_image(image)
            elif preprocessing_variant == "resize":
                image = source_strategy._resize_and_crop_image(image)
            elif min(image.size) < 224:
                raise ValueError(
                    "Discard preprocessing requires an image at least 224 pixels on each side."
                )
            return evaluation_transform(image)

        selected = _exclude_unknown_species(
            misclassifications,
            ("true_species", "predicted_species"),
        ).copy()
        if image_path is not None:
            selected = selected.loc[
                selected["image_path"].astype("string") == str(image_path)
            ]
            if selected.empty:
                raise ValueError(
                    f"Image path not found among known-species misclassifications: {image_path}"
                )
            if len(selected) != 1:
                raise ValueError(
                    f"Image path matches multiple misclassifications: {image_path}"
                )
        if selected.empty:
            return None

        selected["true_species"] = selected["true_species"].astype("string")
        selected["predicted_species"] = selected["predicted_species"].astype("string")
        if image_path is None:
            selected = selected.drop_duplicates("true_species").head(max_examples)

        references = gbif_reference.dropna(subset=["species", "image_path"])
        requested_species = set(selected["true_species"].dropna().astype(str))
        requested_species.update(
            selected["predicted_species"].dropna().astype(str)
        )
        print(
            f"[cross-dataset] GBIF reference rows: {len(references)}; "
            f"requested species: {sorted(requested_species)}"
        )
        reference_paths = {}
        matching_references = references.loc[
            references["species"].astype(str).isin(requested_species)
        ]
        for species, rows in matching_references.groupby("species", sort=False):
            existing_paths = [
                str(path)
                for path in rows["image_path"]
                if Path(str(path)).is_file()
            ]
            if existing_paths:
                reference_paths[str(species)] = existing_paths[0]

        for species in sorted(requested_species):
            exact_rows = references.loc[
                references["species"].astype(str) == species
            ]
            usable_paths = [
                str(path)
                for path in exact_rows["image_path"]
                if Path(str(path)).is_file()
            ]
            print(
                f"[cross-dataset] {species!r}: "
                f"{len(exact_rows)} exact CSV rows, "
                f"{len(usable_paths)} existing image paths"
            )
            if exact_rows.empty:
                trimmed_matches = references.loc[
                    references["species"].astype(str).str.strip() == species,
                    "species",
                ].drop_duplicates().tolist()
                if trimmed_matches:
                    print(
                        f"[cross-dataset] near-match species values: "
                        f"{trimmed_matches[:5]}"
                    )
            elif not usable_paths:
                print(
                    f"[cross-dataset] missing path examples: "
                    f"{exact_rows['image_path'].astype(str).head(3).tolist()}"
                )

        if image_path is not None:
            missing_species = sorted(requested_species - set(reference_paths))
            if missing_species:
                raise FileNotFoundError(
                    f"No GBIF reference image found for: {', '.join(missing_species)}"
                )
            if not Path(image_path).is_file():
                raise FileNotFoundError(f"Misclassified image not found: {image_path}")

        num_rows = 1 if image_path is not None else max_examples
        fig, axes = plt.subplots(
            num_rows,
            3,
            figsize=(9, 3.8 * num_rows),
            squeeze=False,
        )
        for row_index, (_, mistake) in enumerate(selected.iterrows()):
            true_species = str(mistake["true_species"])
            predicted_species = str(mistake["predicted_species"])
            row_axes = axes[row_index]
            if image_path is not None:
                row_axes[0].set_title(
                    f"Misclassified {_dataset_display_name(dataset_name)} image",
                    fontsize=10,
                )
                row_axes[1].set_title("True species (GBIF)", fontsize=10)
                row_axes[2].set_title("Pred. species (GBIF)", fontsize=10)
            else:
                row_axes[1].set_title(f"GBIF reference: {true_species}", fontsize=10)
                row_axes[2].set_title(f"GBIF reference: {predicted_species}", fontsize=10)
                row_axes[0].set_title(
                    f"Misclassified: {true_species} predicted as {predicted_species}",
                    color="#222222",
                    fontsize=10,
                )
            image_specs = (
                (
                    mistake["image_path"],
                    None,
                    image_bbox if image_bbox is not None else mistake.get("bbox"),
                ),
                (
                    reference_paths.get(true_species),
                    f"GBIF: {true_species}",
                    None,
                ),
                (
                    reference_paths.get(predicted_species),
                    f"GBIF prediction: {predicted_species}",
                    None,
                ),
            )

            for index, (axis, (plot_image_path, title, bbox)) in enumerate(
                zip(row_axes, image_specs)
            ):
                axis.axis("off")
                if title is not None and image_path is None:
                    axis.set_xlabel(title, fontsize=9, labelpad=5)
                if plot_image_path is None or pd.isna(plot_image_path):
                    axis.text(
                        0.5,
                        0.5,
                        "No GBIF reference image found",
                        ha="center",
                        va="center",
                        wrap=True,
                    )
                    continue
                try:
                    axis.imshow(
                        self._load_plot_image(                        plot_image_path, bbox,
                        source_transform if index == 0 else evaluation_transform,)
                    )
                except (OSError, TypeError, ValueError) as error:
                    if image_path is not None:
                        plt.close(fig)
                        raise ValueError(
                            f"Could not load comparison image {plot_image_path}: {error}"
                        ) from error
                    axis.text(
                        0.5,
                        0.5,
                        f"Could not load image\n{error}",
                        ha="center",
                        va="center",
                        wrap=True,
                    )

        for row_index in range(len(selected), num_rows):
            for axis in axes[row_index]:
                axis.axis("off")

        if image_path is not None:
            mistake = selected.iloc[0]
            title = (
                f"{_dataset_display_name(dataset_name)}: {mistake['true_species']} "
                f"misclassified as {mistake['predicted_species']}"
            )
        else:
            title = "Cross-dataset species misclassifications"
        fig.suptitle(title, fontsize=16)
        fig.tight_layout(
            rect=(0, 0, 1, 0.92 if image_path is not None else 0.985),
            w_pad=0.4,
        )
        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        return output_path


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Plot source-dataset misclassifications beside GBIF images for "
            "their true and predicted species."
        )
    )
    parser.add_argument(
        "--misclassifications",
        type=Path,
        default=None,
        help="Species misclassification CSV from any supported dataset.",
    )
    parser.add_argument(
        "--matches_csv",
        type=Path,
        default=None,
        help="Derived match CSV with corrected source labels and model predictions.",
    )
    parser.add_argument(
        "--gbif_reference_csv",
        type=Path,
        required=True,
        help="GBIF manifest CSV containing image_path and species columns.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--domain", choices=("plants", "insects"), default="insects")
    parser.add_argument("--max_examples", type=int, default=5)
    parser.add_argument(
        "--preprocessing_variant", choices=("pad", "resize", "discard"), default=None,
        help="Test-image preprocessing; inferred from the CSV name, or pad by default.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Dataset name for the single-image title; inferred from standard CSV names.",
    )
    parser.add_argument(
        "--image_path",
        default=None,
        help="Exact misclassified image path from the CSV; plots only that image.",
    )
    parser.add_argument(
        "--species",
        default=None,
        help="Select the first known-species misclassification for this true species.",
    )
    parser.add_argument(
        "--image_csv",
        type=Path,
        default=None,
        help="CSV containing an image_path and bbox coordinates for a single image.",
    )
    parser.add_argument(
        "--row_index",
        type=int,
        default=None,
        help="Zero-based data-row index to select from --image_csv.",
    )
    args = parser.parse_args()
    if (args.misclassifications is None) == (args.matches_csv is None):
        parser.error("Provide exactly one of --misclassifications or --matches_csv.")
    if args.species is not None and (
        args.matches_csv is not None or args.image_path is not None
        or args.image_csv is not None or args.row_index is not None
    ):
        parser.error("--species cannot be combined with image or CSV-row selection.")
    if args.species is not None and not args.species.strip():
        parser.error("--species must not be empty.")

    image_bbox = None
    if args.matches_csv is not None:
        if args.image_csv is not None or args.image_path is not None:
            parser.error(
                "Do not combine --matches_csv with --image_csv or --image_path."
            )
        if args.row_index is None:
            parser.error("--row_index is required with --matches_csv.")
        if not args.matches_csv.is_file():
            parser.error(f"Matches CSV does not exist: {args.matches_csv}")
        match_rows = pd.read_csv(args.matches_csv)
        required_match_columns = {
            "image_path",
            "left",
            "top",
            "right",
            "bottom",
            "true_species",
            "predicted_species",
        }
        missing_match_columns = required_match_columns - set(match_rows.columns)
        if missing_match_columns:
            parser.error(
                "Matches CSV is missing columns: "
                f"{sorted(missing_match_columns)}"
            )
        if args.row_index < 0 or args.row_index >= len(match_rows):
            parser.error(
                f"Row index {args.row_index} is out of range for "
                f"{len(match_rows)} CSV rows."
            )
        match_row = match_rows.iloc[args.row_index]
        args.image_path = str(match_row["image_path"])
        image_bbox = (
            f"Bbox(left={int(match_row['left'])}, "
            f"top={int(match_row['top'])}, "
            f"right={int(match_row['right'])}, "
            f"bottom={int(match_row['bottom'])})"
        )
        misclassifications = pd.DataFrame([match_row])
    elif args.image_csv is not None:
        if args.image_path is not None:
            parser.error("Use either --image_path or --image_csv, not both.")
        if args.row_index is None:
            parser.error("--row_index is required with --image_csv.")
        if not args.image_csv.is_file():
            parser.error(f"Image CSV does not exist: {args.image_csv}")
        image_rows = pd.read_csv(args.image_csv)
        required_image_columns = {
            "image_path",
            "left",
            "top",
            "right",
            "bottom",
        }
        missing_image_columns = required_image_columns - set(image_rows.columns)
        if missing_image_columns:
            parser.error(
                "Image CSV is missing columns: "
                f"{sorted(missing_image_columns)}"
            )
        if args.row_index < 0 or args.row_index >= len(image_rows):
            parser.error(
                f"Row index {args.row_index} is out of range for "
                f"{len(image_rows)} CSV rows."
            )
        image_row = image_rows.iloc[args.row_index]
        args.image_path = str(image_row["image_path"])
        image_bbox = (
            f"Bbox(left={int(image_row['left'])}, "
            f"top={int(image_row['top'])}, "
            f"right={int(image_row['right'])}, "
            f"bottom={int(image_row['bottom'])})"
        )
    elif args.row_index is not None:
        parser.error("--row_index requires --image_csv or --matches_csv.")

    dataset_name = args.dataset
    if (args.image_path is not None or args.species is not None) and dataset_name is None:
        input_path = args.matches_csv or args.misclassifications
        prefix = input_path.name.split("_", 1)[0].lower()
        if prefix in {"ip102", "cnw", "bjerge", "gbif"}:
            dataset_name = prefix
        else:
            print("Dataset could not be inferred; use --dataset to label the plot.")
    if dataset_name is None:
        dataset_name = "Test"
    preprocessing_variant = args.preprocessing_variant
    if preprocessing_variant is None and args.misclassifications is not None:
        filename_parts = args.misclassifications.name.lower().split("_")
        if len(filename_parts) > 1 and filename_parts[1] in {"pad", "resize", "discard"}:
            preprocessing_variant = filename_parts[1]

    input_paths = [args.gbif_reference_csv]
    if args.misclassifications is not None:
        input_paths.append(args.misclassifications)
    for path in input_paths:
        if not path.is_file():
            parser.error(f"Input CSV does not exist: {path}")

    if args.matches_csv is None:
        misclassifications = pd.read_csv(args.misclassifications)
    if args.species is not None:
        selected = _exclude_unknown_species(
            misclassifications, ("true_species", "predicted_species")
        )
        selected = selected.loc[
            selected["true_species"].astype("string").str.strip() == args.species.strip()
        ]
        if selected.empty:
            raise ValueError(
                f"No known-species misclassification found for: {args.species.strip()}"
            )
        misclassifications = selected.iloc[[0]].copy()
        selected_path = misclassifications.iloc[0]["image_path"]
        if pd.isna(selected_path) or not str(selected_path).strip():
            raise ValueError(f"Selected misclassification has no image path: {args.species.strip()}")
        args.image_path = str(selected_path)
        print(f"Selected misclassified image: {args.image_path}")
    gbif_reference = pd.read_csv(args.gbif_reference_csv)
    output_path = args.output.resolve()
    plotter = ModelPlotter(output_path.parent, domain=args.domain)
    result = plotter.plot_cross_dataset_species_examples(
        misclassifications,
        gbif_reference,
        filename=output_path.name,
        max_examples=args.max_examples,
        image_path=args.image_path,
        image_bbox=image_bbox,
        dataset_name=dataset_name,
        preprocessing_variant=preprocessing_variant,
    )
    if result is None:
        print("No misclassifications available to plot.")
    else:
        print(f"Saved {result}")


if __name__ == "__main__":
    main()