from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class DatasetDescriber:
    """Describe image datasets at image, occurrence, and taxonomic levels."""

    df: pd.DataFrame
    hierarchy_df: pd.DataFrame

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

    def __post_init__(self):
        required = {"image_path", "gbifID"}
        missing = required - set(self.df.columns)

        if missing:
            raise ValueError(
                f"Dataset is missing required columns: {sorted(missing)}"
            )

        missing_taxonomy = (
            set(self.TAXONOMIC_LEVELS) - set(self.hierarchy_df.columns)
        )

        if missing_taxonomy:
            raise ValueError(
                "Hierarchy is missing columns: "
                f"{sorted(missing_taxonomy)}"
            )

        if not self.hierarchy_df.index.is_unique:
            raise ValueError("hierarchy_df must have a unique gbifID index")

    def _get_enriched_df(self) -> pd.DataFrame:
        """Return a copy of the image manifest enriched with taxonomy."""
        df = self.df.copy()

        ids = pd.to_numeric(df["gbifID"], errors="coerce")

        # Reject non-integral IDs rather than silently truncating them.
        non_integral = ids.notna() & (ids % 1 != 0)
        if non_integral.any():
            raise ValueError("gbifID contains non-integral numeric values")

        df["gbifID"] = ids

        valid = ids.notna()
        taxonomy = self.hierarchy_df.reindex(
            pd.Index(
                ids.loc[valid].astype("int64"),
                name=self.hierarchy_df.index.name,
            )
        )

        for level in self.TAXONOMIC_LEVELS:
            df[level] = pd.NA
            df.loc[valid, level] = taxonomy[level].to_numpy()

        return df

    def dataset_summary(self) -> dict:
        """Summarize image counts, occurrence counts, and data integrity."""
        df = self.df

        ids = pd.to_numeric(df["gbifID"], errors="coerce")
        non_integral = ids.notna() & (ids % 1 != 0)
        valid = ids.notna() & ~non_integral

        valid_ids = ids.loc[valid].astype("int64")
        unique_valid_ids = valid_ids.nunique()

        # Count unique occurrences absent from the hierarchy.
        unknown_ids = set(valid_ids.unique()) - set(
            self.hierarchy_df.index
        )

        paths = df["image_path"]
        existing_files = paths.map(
            lambda path: Path(str(path)).is_file()
        )

        return {
            "total_images": len(df),
            "unique_image_paths": paths.nunique(),
            "duplicate_image_path_rows": int(paths.duplicated().sum()),
            "existing_image_files": int(existing_files.sum()),
            "missing_image_files": int((~existing_files).sum()),
            "valid_gbif_id_rows": int(valid.sum()),
            "invalid_or_missing_gbif_id_rows": int(
                (ids.isna() | non_integral).sum()
            ),
            "unique_occurrences": unique_valid_ids,
            "occurrences_without_hierarchy": len(unknown_ids),
            "images_per_occurrence": (
                len(df) / unique_valid_ids
                if unique_valid_ids else 0.0
            ),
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
                "missing_percent": (
                    100 * missing / total if total else 0.0
                ),
            })

        return pd.DataFrame(rows).set_index("level")

    def class_distribution(self, level: str) -> pd.DataFrame:
        """Return the number of images and occurrences per class."""
        if level not in self.CLASSIFICATION_LEVELS:
            raise ValueError(
                f"Unsupported classification level: {level}"
            )

        df = self._get_enriched_df()
        labeled = df.dropna(subset=[level])

        distribution = (
            labeled.groupby(level, sort=True)
            .agg(
                num_images=("image_path", "size"),
                num_occurrences=("gbifID", "nunique"),
            )
            .reset_index()
            .rename(columns={level: "class_name"})
        )

        return distribution.sort_values(
            "num_images", ascending=False
        ).reset_index(drop=True)

    def class_summary(self) -> pd.DataFrame:
        """Summarize class imbalance at each classification level."""
        rows = []

        for level in self.CLASSIFICATION_LEVELS:
            distribution = self.class_distribution(level)
            counts = distribution["num_images"]

            if counts.empty:
                rows.append({
                    "level": level,
                    "num_classes": 0,
                    "min_images": None,
                    "median_images": None,
                    "mean_images": None,
                    "max_images": None,
                    "singleton_classes": 0,
                    "classes_below_5_images": 0,
                    "classes_below_10_images": 0,
                })
                continue

            rows.append({
                "level": level,
                "num_classes": len(counts),
                "min_images": int(counts.min()),
                "median_images": float(counts.median()),
                "mean_images": float(counts.mean()),
                "max_images": int(counts.max()),
                "singleton_classes": int((counts == 1).sum()),
                "classes_below_5_images": int((counts < 5).sum()),
                "classes_below_10_images": int((counts < 10).sum()),
            })

        return pd.DataFrame(rows).set_index("level")

    def sample_count(self): 
        df = self._get_enriched_df()
        for level in self.CLASSIFICATION_LEVELS:
            counts_drop = df.drop_duplicates("gbifID")[level].value_counts().rename("counts (1 image/occurrence)")
            counts = df[level].value_counts().rename("counts (multiple images/occurrences)")
            counts = pd.concat([counts, counts_drop], axis=1)
            print(counts[:15])

    def describe(self) -> None:
        """Print a human-readable dataset report."""
        print("\n=== Dataset Summary ===")
        print(pd.Series(self.dataset_summary()).to_string())

        print("\n=== Taxonomic Coverage ===")
        print(self.taxonomy_summary().to_string())

        print("\n=== Class Imbalance ===")
        print(self.class_summary().to_string())

        print("\n=== Value counts ===")
        self.sample_count()