from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import pandas as pd
from PIL import Image

from modeling.entities.bbox import Bbox


@dataclass
class DatasetDescriber:
    """Describe a prepared dataset using its manifest and taxonomy table."""

    dataset: object
    hierarchy_df: pd.DataFrame | None = None
    splits: dict[str, pd.DataFrame] = field(default_factory=dict)
    group_id_col: str | None = None
    manifest_df: pd.DataFrame | None = None
    df: pd.DataFrame = field(init=False)

    TAXONOMIC_LEVELS = (
        "kingdom",
        "phylum",
        "class",
        "order",
        "family",
        "genus",
        "species",
    )

    CLASSIFICATION_LEVELS = (
        "order",
        "family",
        "genus",
        "species",
    )

    JOIN_KEYS = (
        ("gbifID", "gbifID"),
        ("label_id", "label_id"),
        ("hierarchy_id", "hierarchy_id"),
        ("hierarchy_id", "scientific_label_id"),
        ("scientific_label_id", "scientific_label_id"),
    )

    def __post_init__(self):
        source = getattr(self.dataset, "strategy", self.dataset)

        if isinstance(self.dataset, pd.DataFrame):
            if self.hierarchy_df is None:
                raise ValueError(
                    "hierarchy_df is required when describing a DataFrame directly"
                )
            dataset_df = self.dataset
        else:
            dataset_df = getattr(source, "df", None)
            if dataset_df is None:
                raise TypeError(
                    "dataset must expose a prepared manifest as dataset.strategy.df"
                )
            if self.hierarchy_df is None:
                self.hierarchy_df = getattr(source, "hierarchy_df", None)
            if self.hierarchy_df is None:
                raise TypeError(
                    "dataset strategy must expose its hierarchy_df"
                )

        self.df = self.manifest_df if self.manifest_df is not None else dataset_df

        if "image_path" not in self.df:
            raise ValueError("Dataset manifest is missing required column: image_path")

        if self.hierarchy_df is None:
            raise ValueError("A hierarchy table is required to describe this dataset")

        missing_taxonomy = set(self.TAXONOMIC_LEVELS) - set(self.hierarchy_df.columns)
        if missing_taxonomy:
            raise ValueError(
                "Hierarchy is missing columns: "
                f"{sorted(missing_taxonomy)}"
            )

        if self.group_id_col is None and "gbifID" in self.df:
            self.group_id_col = "gbifID"

        for split_name, split_df in self.splits.items():
            if "image_path" not in split_df:
                raise ValueError(
                    f"Split '{split_name}' is missing required column: image_path"
                )

    @property
    def _hierarchy(self) -> pd.DataFrame:
        if self.hierarchy_df is None:
            raise ValueError("A hierarchy table is required to describe this dataset")
        return self.hierarchy_df

    def _resolve_join(self, df: pd.DataFrame):
        for manifest_key, taxonomy_key in self.JOIN_KEYS:
            if manifest_key in df and (
                taxonomy_key in self._hierarchy
                or self._hierarchy.index.name == taxonomy_key
            ):
                if taxonomy_key in self._hierarchy:
                    lookup = self._hierarchy.set_index(taxonomy_key)
                else:
                    lookup = self._hierarchy
                return manifest_key, taxonomy_key, lookup

        if "species_name" in df and "species" in self._hierarchy:
            return "species_name", "species", self._hierarchy.set_index("species")

        raise ValueError(
            "Cannot match manifest rows to taxonomy. Expected a shared key "
            "(gbifID, label_id, hierarchy_id, scientific_label_id) "
            "or a species_name column."
        )

    def _enrich_bjerge_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Resolve Bjerge folder labels at their actual taxonomic rank."""
        taxonomy_by_folder = {}
        for folder in df["species_name"].dropna().unique():
            folder = str(folder)
            exact_species = self._hierarchy[
                self._hierarchy["species"].astype(str) == folder
            ]
            if not exact_species.empty:
                target_level = "species"
                target_name = folder
                matches = exact_species
            else:
                parts = folder.split(" ")
                if len(parts) >= 4:
                    target_level = "species"
                    target_name = " ".join(parts[2:])
                elif len(parts) == 3:
                    target_level = "genus"
                    target_name = parts[2]
                elif len(parts) == 2:
                    target_level = "family"
                    target_name = parts[1]
                else:
                    target_level = "order"
                    target_name = parts[0]

                matches = self._hierarchy[
                    self._hierarchy[target_level].astype(str) == target_name
                ]

            if matches.empty:
                taxonomy_by_folder[folder] = {}
                continue

            row = matches.iloc[0]
            taxonomy_by_folder[folder] = {
                level: row[level] for level in self.TAXONOMIC_LEVELS
            }
            if target_level != "species":
                taxonomy_by_folder[folder]["species"] = pd.NA

        for level in self.TAXONOMIC_LEVELS:
            df[level] = df["species_name"].map(
                lambda folder: taxonomy_by_folder.get(folder, {}).get(level, pd.NA)
            )
        return df

    def _get_enriched_df(self, source_df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Return manifest rows enriched with taxonomy via the dataset's key."""
        df = (self.df if source_df is None else source_df).copy()

        if set(self.TAXONOMIC_LEVELS).issubset(df.columns):
            return df

        if "species_name" in df:
            return self._enrich_bjerge_df(df)

        join_key, taxonomy_key, lookup = self._resolve_join(df)
        taxonomy = lookup.reset_index()
        if taxonomy_key not in taxonomy:
            taxonomy_key = taxonomy.columns[0]
        required_columns = list(dict.fromkeys([taxonomy_key, *self.TAXONOMIC_LEVELS]))
        taxonomy = taxonomy.loc[:, required_columns].copy()

        # Preparation strategies resolve duplicate identifiers by taking the first row.
        taxonomy = taxonomy.drop_duplicates(taxonomy_key).set_index(
            taxonomy_key,
            drop=False,
        )
        source_keys = df[join_key]

        # CSV manifests may encode numeric IDs as strings while hierarchy tables
        # load them as integers. Normalize both sides when they are numeric.
        numeric_source = pd.to_numeric(source_keys, errors="coerce")
        numeric_lookup = pd.to_numeric(
            pd.Series(taxonomy.index.to_list()),
            errors="coerce",
        )
        if numeric_source.notna().all() and pd.notna(numeric_lookup     ).all():
            taxonomy.index = numeric_lookup.to_numpy()
            source_keys = numeric_source

        for level in self.TAXONOMIC_LEVELS:
            if level not in df:
                df[level] = source_keys.map(taxonomy[level])
            else:
                df[level] = df[level].where(df[level].notna(), source_keys.map(taxonomy[level]))
            if pd.api.types.is_object_dtype(df[level].dtype):
                df[level] = df[level].replace(
                    {"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA}
                )

        return df

    def enriched_manifest(self) -> pd.DataFrame:
        """Return the manifest enriched with its resolved taxonomy labels."""
        return self._get_enriched_df()

    def dataset_summary(self) -> dict:
        """Summarize image counts, label IDs, and file integrity."""
        df = self.df
        paths = df["image_path"]
        existing_files = paths.map(lambda path: Path(str(path)).is_file())

        summary: dict[str, int | float] = {
            "total_images": len(df),
            "unique_image_paths": paths.nunique(),
            "duplicate_image_path_rows": int(paths.duplicated().sum()),
            "existing_image_files": int(existing_files.sum()),
            "missing_image_files": int((~existing_files).sum()),
        }

        if self.group_id_col and self.group_id_col in df:
            group_ids = df[self.group_id_col]
            valid_ids = group_ids.notna()
            summary.update({
                f"valid_{self.group_id_col}_rows": int(valid_ids.sum()),
                f"missing_{self.group_id_col}_rows": int((~valid_ids).sum()),
                f"unique_{self.group_id_col}": int(group_ids[valid_ids].nunique()),
                "images_per_group": (
                    int(valid_ids.sum()) / group_ids[valid_ids].nunique()
                    if group_ids[valid_ids].nunique() else 0.0
                ),
            })

        return summary

    def image_size_distribution(self, before_padding: bool = True) -> pd.DataFrame:
        """Return binned image or bounding-box dimensions; unreadable sizes are unknown."""
        size_counts: Counter[tuple[int | None, int | None]] = Counter()
        bbox_columns = ("left", "top", "right", "bottom")
        has_bounding_boxes = all(column in self.df for column in bbox_columns)
        strategy = getattr(self.dataset, "strategy", self.dataset)

        for _, row in self.df.iterrows():
            path = row["image_path"]
            if pd.isna(path):
                size_counts[(None, None)] += 1
                continue

            bbox = None
            if has_bounding_boxes:
                coordinates = pd.to_numeric(
                    row[list(bbox_columns)],
                    errors="coerce",
                )
                if coordinates.isna().any():
                    size_counts[(None, None)] += 1
                    continue
                left, top, right, bottom = (int(value) for value in coordinates)
                width, height = right - left, bottom - top
                if width <= 0 or height <= 0:
                    size_counts[(None, None)] += 1
                    continue
                bbox = Bbox(left=left, top=top, right=right, bottom=bottom)
                if before_padding:
                    size_counts[(width, height)] += 1
                    continue

            try:
                with Image.open(str(path)) as image:
                    if before_padding:
                        size_counts[image.size] += 1
                    else:
                        pad_image = getattr(strategy, "_pad_image", None)
                        padded_image = (
                            pad_image(image, bbox=bbox, target_size=224)
                            if callable(pad_image)
                            else image
                        )
                        size_counts[getattr(padded_image, "size", image.size)] += 1
            except (OSError, ValueError):
                size_counts[(None, None)] += 1

        total = len(self.df)
        side_counts: Counter[str] = Counter()
        boundaries = (50, 100, 150, 200, 224, 250, 300, 350, 400, 450, 500)
        for (width, height), count in size_counts.items():
            if width is None or height is None:
                side_counts["unknown"] += count
                continue

            smallest_side = min(width, height)
            if smallest_side < 50:
                size_bin = "<50"
            elif smallest_side >= 500:
                size_bin = ">=500"
            else:
                lower_bound = max(
                    boundary for boundary in boundaries if boundary <= smallest_side
                )
                upper_bound = next(
                    boundary for boundary in boundaries if boundary > smallest_side
                )
                size_bin = f"{lower_bound}-<{upper_bound}"
            side_counts[size_bin] += count

        ordered_bins = ["<50"] + [
            f"{lower_bound}-<{upper_bound}"
            for lower_bound, upper_bound in zip(boundaries, boundaries[1:])
        ] + [">=500", "unknown"]
        rows = [
            {
                "smallest_side_bin": size_bin,
                "num_images": side_counts[size_bin],
                "percent": 100 * side_counts[size_bin] / total if total else 0.0,
            }
            for size_bin in ordered_bins
            if side_counts[size_bin]
        ]
        return pd.DataFrame(
            rows,
            columns=["smallest_side_bin", "num_images", "percent"],
        )

    def average_image_size(self) -> dict[str, str | float | None]:
        """Return mean width, height, and area for images or bounding boxes."""
        bbox_columns = ("left", "top", "right", "bottom")
        if all(column in self.df for column in bbox_columns):
            coordinates = self.df.loc[:, bbox_columns].apply(
                pd.to_numeric,
                errors="coerce",
            )
            widths = coordinates["right"] - coordinates["left"]
            heights = coordinates["bottom"] - coordinates["top"]
            valid = (widths > 0) & (heights > 0)
            widths = widths[valid]
            heights = heights[valid]
            areas = widths * heights
            source = "bounding box"
        else:
            widths = []
            heights = []
            for path in self.df["image_path"]:
                if pd.isna(path):
                    continue
                try:
                    with Image.open(str(path)) as image:
                        width, height = image.size
                        widths.append(width)
                        heights.append(height)
                except (OSError, ValueError):
                    continue
            areas = [width * height for width, height in zip(widths, heights)]
            source = "image"

        if len(widths) == 0:
            return {
                "size_source": source,
                "average_width_px": None,
                "average_height_px": None,
                "average_area_px2": None,
            }

        return {
            "size_source": source,
            "average_width_px": float(pd.Series(widths).mean()),
            "average_height_px": float(pd.Series(heights).mean()),
            "average_area_px2": float(pd.Series(areas).mean()),
        }

    def taxonomy_summary(self) -> pd.DataFrame:
        """Summarize unique labels and missing taxonomy per rank."""
        df = self._get_enriched_df()
        total = len(df)
        rows = []

        for level in self.TAXONOMIC_LEVELS:
            labels = df[level]
            missing = int(labels.isna().sum())
            rows.append({
                "level": level,
                "num_classes": labels.nunique(dropna=True),
                "missing_samples": missing,
                "missing_percent": 100 * missing / total if total else 0.0,
            })

        return pd.DataFrame(rows).set_index("level")

    def class_distribution(self, level: str) -> pd.DataFrame:
        """Return image and group counts per class at a classification rank."""
        if level not in self.CLASSIFICATION_LEVELS:
            raise ValueError(f"Unsupported classification level: {level}")

        df = self._get_enriched_df()
        labeled = df.dropna(subset=[level])
        aggregation = {"num_images": ("image_path", "size")}
        if self.group_id_col and self.group_id_col in labeled:
            aggregation[f"num_{self.group_id_col}"] = (self.group_id_col, "nunique")

        distribution = (
            labeled.groupby(level, sort=True)
            .agg(**aggregation)
            .reset_index()
            .rename(columns={level: "class_name"})
        )
        return distribution.sort_values("num_images", ascending=False).reset_index(drop=True)

    def class_summary(self) -> pd.DataFrame:
        """Summarize class imbalance at each classification level."""
        rows = []
        for level in self.CLASSIFICATION_LEVELS:
            counts = self.class_distribution(level)["num_images"]
            rows.append({
                "level": level,
                "num_classes": len(counts),
                "min_images": int(counts.min()) if not counts.empty else None,
                "median_images": float(counts.median()) if not counts.empty else None,
                "mean_images": float(counts.mean()) if not counts.empty else None,
                "std_images": float(counts.std(ddof=0)) if not counts.empty else None,
                "max_images": int(counts.max()) if not counts.empty else None,
                "singleton_classes": int((counts == 1).sum()),
                "classes_below_5_images": int((counts < 5).sum()),
                "classes_below_10_images": int((counts < 10).sum()),
            })
        return pd.DataFrame(rows).set_index("level")

    def split_class_counts(self) -> pd.DataFrame:
        """Return per-class image counts for each split, including zero counts."""
        if not self.splits:
            return pd.DataFrame(columns=["level", "class_name", "split", "num_images"])

        enriched = {
            name: self._get_enriched_df(split_df)
            for name, split_df in self.splits.items()
        }
        rows = []
        for level in self.CLASSIFICATION_LEVELS:
            all_classes = sorted(set().union(*(
                set(df[level].dropna().unique()) for df in enriched.values()
            )))
            for split_name, split_df in enriched.items():
                counts = split_df[level].value_counts()
                for class_name in all_classes:
                    rows.append({
                        "level": level,
                        "class_name": class_name,
                        "split": split_name,
                        "num_images": int(counts.get(class_name, 0)),
                    })
        return pd.DataFrame(
            rows,
            columns=["level", "class_name", "split", "num_images"],
        )

    def split_class_coverage(self) -> pd.DataFrame:
        """Report how many classes from the union are absent in each split."""
        counts = self.split_class_counts()
        if counts.empty:
            return pd.DataFrame(columns=[
                "level", "split", "classes_in_union", "classes_present", "classes_absent"
            ])
        coverage = (
            counts.assign(present=counts["num_images"] > 0)
            .groupby(["level", "split"], as_index=False)
            .agg(
                classes_in_union=("class_name", "nunique"),
                classes_present=("present", "sum"),
            )
        )
        coverage["classes_absent"] = coverage["classes_in_union"] - coverage["classes_present"]
        return coverage

    def split_overlap(self) -> pd.DataFrame:
        """Report image-path overlap and, when available, occurrence overlap."""
        rows = []
        for first, second in combinations(self.splits, 2):
            first_df = self.splits[first]
            second_df = self.splits[second]
            shared_paths = set(first_df["image_path"].dropna()) & set(
                second_df["image_path"].dropna()
            )
            row = {
                "split_a": first,
                "split_b": second,
                "shared_image_paths": len(shared_paths),
            }
            group_col = self.group_id_col
            if group_col and group_col in first_df and group_col in second_df:
                first_ids = set(first_df[group_col].dropna())
                second_ids = set(second_df[group_col].dropna())
                row[f"shared_{group_col}"] = len(first_ids & second_ids)
            rows.append(row)
        return pd.DataFrame(rows)

    def sample_count(self):
        """Print the per-class image and group counts."""
        for level in self.CLASSIFICATION_LEVELS:
            print(f"\n{level}")
            print(self.class_distribution(level).to_string(index=False))

    def describe(self) -> None:
        """Print dataset, taxonomy, imbalance, and optional split reports."""
        print("\n=== Dataset Summary ===")
        print(pd.Series(self.dataset_summary()).to_string())

        print("\n=== Average Size ===")
        print(pd.Series(self.average_image_size()).to_string())

        print("\n=== Taxonomic Coverage ===")
        print(self.taxonomy_summary().to_string())

        print("\n=== Class Imbalance ===")
        print(self.class_summary().to_string())

        if self.splits:
            print("\n=== Split Overlap ===")
            print(self.split_overlap().to_string(index=False))
            print("\n=== Split Class Coverage ===")
            print(self.split_class_coverage().to_string(index=False))

        print("\n=== Per-Class Counts ===")
        self.sample_count()

        #print("\n=== Image Size Distribution (pixels) before padding ===")
        #print(self.image_size_distribution(before_padding=True).to_string(index=False))

    def bbox_padding_summary(self, size=224) -> pd.DataFrame:
        """Summarize bounding boxes requiring padding."""

        required = {"left", "top", "right", "bottom"}

        if not required.issubset(self.df.columns):
            return pd.DataFrame()

        df = self.df.copy()

        df["width"] = df["right"] - df["left"]
        df["height"] = df["bottom"] - df["top"]

        df = df[(df["width"] > 0) & (df["height"] > 0)].copy()

        df["coverage"] = (
            df["width"] * df["height"] / (size * size)
        )

        small = df[
            (df["width"] <= size) &
            (df["height"] <= size)
        ]

        bins = [0, 0.10, 0.25, 0.50, 0.75, 1.0]
        labels = ["0-10%", "10-25%", "25-50%", "50-75%", "75-100%"]

        distribution = pd.cut(
            small["coverage"],
            bins=bins,
            labels=labels,
            include_lowest=True
        ).value_counts().sort_index()

        result = pd.DataFrame({
            "num_images": distribution,
            "percent_of_padded": (
                100 * distribution / len(small)
                if len(small) else 0.0
            )
        })

        print(f"\n=== Bounding Box Padding ({size}x{size}) ===")
        print(f"Total valid bounding boxes: {len(df):,}")
        print(f"Require padding: {len(small):,} ({len(small)/len(df):.1%})" if len(df) else "No valid bounding boxes")
        print(result.to_string())

        return result