from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import pandas as pd


@dataclass
class DatasetDescriber:
    """Describe image datasets using their manifest and taxonomy table."""

    df: pd.DataFrame
    hierarchy_df: pd.DataFrame
    splits: dict[str, pd.DataFrame] = field(default_factory=dict)
    group_id_col: str | None = None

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

    JOIN_KEYS = ("gbifID", "label_id", "hierarchy_id", "scientific_label_id")

    def __post_init__(self):
        if "image_path" not in self.df:
            raise ValueError("Dataset manifest is missing required column: image_path")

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

    def _resolve_join(self, df: pd.DataFrame):
        for key in self.JOIN_KEYS:
            if key in df and (key in self.hierarchy_df or self.hierarchy_df.index.name == key):
                if key in self.hierarchy_df:
                    lookup = self.hierarchy_df.set_index(key)
                else:
                    lookup = self.hierarchy_df
                return key, lookup

        if "species_name" in df and "species" in self.hierarchy_df:
            return "species_name", self.hierarchy_df.set_index("species")

        raise ValueError(
            "Cannot match manifest rows to taxonomy. Expected a shared key "
            f"({', '.join(self.JOIN_KEYS)}) or a species_name column."
        )

    def _get_enriched_df(self, source_df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Return manifest rows enriched with taxonomy via the dataset's key."""
        df = (self.df if source_df is None else source_df).copy()

        if set(self.TAXONOMIC_LEVELS).issubset(df.columns):
            return df

        join_key, lookup = self._resolve_join(df)
        taxonomy = lookup.loc[:, self.TAXONOMIC_LEVELS].copy()
        taxonomy = taxonomy.reset_index()
        taxonomy_key = taxonomy.columns[0]

        # Duplicate IDs are safe only if they resolve to the same taxonomy.
        taxonomy = taxonomy.drop_duplicates(subset=[taxonomy_key, *self.TAXONOMIC_LEVELS])
        ambiguous = taxonomy[taxonomy.duplicated(taxonomy_key, keep=False)]
        if not ambiguous.empty:
            raise ValueError(
                f"Hierarchy key '{join_key}' maps to conflicting taxonomy rows"
            )

        taxonomy = taxonomy.drop_duplicates(taxonomy_key).set_index(taxonomy_key)
        source_keys = df[join_key]

        # CSV manifests may encode numeric IDs as strings while hierarchy tables
        # load them as integers. Normalize both sides when they are numeric.
        numeric_source = pd.to_numeric(source_keys, errors="coerce")
        numeric_lookup = pd.to_numeric(pd.Index(taxonomy.index), errors="coerce")
        if numeric_source.notna().all() and pd.notna(numeric_lookup).all():
            taxonomy.index = numeric_lookup
            source_keys = numeric_source

        for level in self.TAXONOMIC_LEVELS:
            if level not in df:
                df[level] = source_keys.map(taxonomy[level])
            else:
                df[level] = df[level].where(df[level].notna(), source_keys.map(taxonomy[level]))

        return df

    def dataset_summary(self) -> dict:
        """Summarize image counts, label IDs, and file integrity."""
        df = self.df
        paths = df["image_path"]
        existing_files = paths.map(lambda path: Path(str(path)).is_file())

        summary = {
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
                    len(df) / group_ids[valid_ids].nunique()
                    if group_ids[valid_ids].nunique() else 0.0
                ),
            })

        return summary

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
        return pd.DataFrame(rows)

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