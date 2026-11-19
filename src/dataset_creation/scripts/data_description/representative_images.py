import argparse
import sys
from pathlib import Path
from random import Random

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[3]))

from config import (
    BBOX_DIR_PATH_CNW,
    HENDRIX_USERS,
    HIERARCHY_PATH_CNW,
    IMAGE_DIR_PATH_CNW,
    PREPARED_DATA_NAME_BJERGE,
    PREPARED_DATA_NAME_CNW,
    PREPARED_DATA_NAME_IP102,
)
from modeling.data_processing.datasets import Bjerge, CropAndWeed, GBIF, IP102
from modeling.data_processing.preparation import (
    BjergePreparationStrategy,
    CropAndWeedPreparationStrategy,
    GBIFPreparationStrategy,
    IP102PreparationStrategy,
)
from modeling.runners.runner_data import (
    _IMAGENET_MEAN,
    _IMAGENET_STD,
    _image_transforms,
)
from modeling.utils import filter_unseen_species

ROWS = 3
COLUMNS = 12
SAMPLE_COUNT = ROWS * COLUMNS


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a grid of representative, validation-transformed images."
    )
    parser.add_argument(
        "--dataset",
        choices=("bjerge", "ip102", "cnw", "gbif"),
        required=True,
    )
    parser.add_argument(
        "--domain",
        choices=("insects", "plants"),
        default=None,
        help="GBIF domain; defaults to insects except for CNW, which uses plants.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def _validate_domain(dataset_name, domain):
    if domain is None:
        return "plants" if dataset_name == "cnw" else "insects"
    if dataset_name in {"bjerge", "ip102"} and domain != "insects":
        raise ValueError(f"{dataset_name} is only available for the insects domain.")
    if dataset_name == "cnw" and domain != "plants":
        raise ValueError("CNW is only available for the plants domain.")
    return domain


def _make_dataset(dataset_name, domain):
    user = HENDRIX_USERS[domain]
    domain_dir = Path("/home") / user / domain
    external_dir = Path("/home") / HENDRIX_USERS["insects"]

    if dataset_name == "bjerge":
        data_dir = external_dir / "bjerge"
        strategy = BjergePreparationStrategy(
            image_dir_path=data_dir / "testNI",
            hierarchy_path=str(data_dir / "bjerge2023_hierarchy_label.csv"),
            prepared_data_path=PREPARED_DATA_NAME_BJERGE,
            transform_strategy="resize_and_crop",
        )
        return Bjerge(strategy), "resize_and_crop"

    if dataset_name == "ip102":
        data_dir = external_dir / "ip102"
        strategy = IP102PreparationStrategy(
            image_dir_path=data_dir / "test",
            hierarchy_path=str(data_dir / "IP102_hierarchy_all_matches.csv"),
            prepared_data_path=PREPARED_DATA_NAME_IP102,
            transform_strategy="resize_and_crop",
        )
        return IP102(strategy), "resize_and_crop"

    if dataset_name == "cnw":
        strategy = CropAndWeedPreparationStrategy(
            bbox_dir_path=str(BBOX_DIR_PATH_CNW),
            image_dir_path=str(IMAGE_DIR_PATH_CNW),
            hierarchy_path=str(HIERARCHY_PATH_CNW),
            transform_strategy="resize_and_crop",
        )
        return CropAndWeed(strategy), "resize_and_crop"

    image_dir = domain_dir / "split_images" / "test"
    strategy = GBIFPreparationStrategy(
        image_dir_path=str(image_dir),
        hierarchy_path=str(domain_dir / "occurrences.csv"),
        prepared_data_path=str(domain_dir / "test_moved.csv"),
    )
    return GBIF(strategy), "validation_transform_only"


def _gbif_training_mappings(domain):
    domain_dir = Path("/home") / HENDRIX_USERS[domain] / domain
    strategy = GBIFPreparationStrategy(
        image_dir_path=str(domain_dir / "split_images" / "train"),
        hierarchy_path=str(domain_dir / "occurrences.csv"),
        prepared_data_path=str(domain_dir / "train_moved.csv"),
    )
    GBIF(strategy)
    return strategy.get_label_mappings()


def _species_level_indices(dataset, indices, identifier_column, dataset_name):
    species_by_identifier = {}
    species_indices = []
    for index in indices:
        identifier = dataset.strategy.df[identifier_column].iloc[index]
        if identifier not in species_by_identifier:
            species = dataset.strategy.get_hierarchy(identifier).species
            species_by_identifier[identifier] = _valid_taxon(species) is not None
        if species_by_identifier[identifier]:
            species_indices.append(index)

    print(
        f"{dataset_name} species-level samples: kept {len(species_indices)} / "
        f"{len(indices)} unseen-filtered samples."
    )
    return species_indices


def _valid_taxon(value):
    if pd.isna(value):
        return None
    value = str(value).strip()
    if value.casefold() in {"", "nan", "none", "<na>"}:
        return None
    return value


def _hierarchy_label(hierarchy):
    for level in ("species", "genus", "family", "order"):
        value = _valid_taxon(getattr(hierarchy, level))
        if value is not None:
            return value if level == "species" else f"{level.title()}: {value}"
    return "Unknown species"


def _taxonomy_labels(hierarchy_df):
    hierarchy_df = hierarchy_df.loc[
        ~hierarchy_df.index.duplicated(keep="first")
    ]
    labels = pd.Series(pd.NA, index=hierarchy_df.index, dtype="string")
    for level in ("species", "genus", "family", "order"):
        values = hierarchy_df[level].astype("string").str.strip()
        valid = values.notna() & ~values.str.casefold().isin(
            {"", "nan", "none", "<na>"}
        )
        formatted = (
            values
            if level == "species"
            else f"{level.title()}: " + values
        )
        labels = labels.fillna(formatted.where(valid))
    return labels.fillna("Unknown species")


def _row_taxon_labels(strategy, dataframe):
    if "species_name" in dataframe:
        labels_by_name = {
            name: _hierarchy_label(strategy.get_hierarchy(name))
            for name in dataframe["species_name"].dropna().unique()
        }
        return (
            dataframe["species_name"]
            .map(labels_by_name)
            .fillna("Unknown species")
            .tolist()
        )

    key_pairs = (
        ("gbifID", "gbifID"),
        ("label_id", "label_id"),
        ("hierarchy_id", "scientific_label_id"),
    )
    key_pair = next(
        (
            (row_key, hierarchy_key)
            for row_key, hierarchy_key in key_pairs
            if row_key in dataframe
        ),
        None,
    )
    if key_pair is None:
        raise ValueError("Dataset manifest has no supported taxonomy identifier.")

    row_key, hierarchy_key = key_pair
    hierarchy_df = strategy.hierarchy_df
    if hierarchy_key in hierarchy_df.columns:
        hierarchy_df = hierarchy_df.set_index(hierarchy_key)
    elif hierarchy_df.index.name != hierarchy_key:
        raise ValueError(
            f"Taxonomy table has no index or column for {hierarchy_key}."
        )

    row_ids = pd.to_numeric(dataframe[row_key], errors="coerce")
    return row_ids.map(_taxonomy_labels(hierarchy_df)).fillna(
        "Unknown species"
    ).tolist()


def _select_balanced_rows(labels, sample_count, rng):
    rows_by_taxon = {}
    for row_index, label in enumerate(labels):
        rows_by_taxon.setdefault(label, []).append(row_index)

    taxa = list(rows_by_taxon)
    rng.shuffle(taxa)
    if len(taxa) >= sample_count:
        return [
            rng.choice(rows_by_taxon[taxon])
            for taxon in taxa[:sample_count]
        ]

    base_count, remainder = divmod(sample_count, len(taxa))
    selected_rows = []
    for taxon_index, taxon in enumerate(taxa):
        count = base_count + (taxon_index < remainder)
        candidates = rows_by_taxon[taxon]
        selected_rows.extend(
            rng.choices(candidates, k=count)
            if count > len(candidates)
            else rng.sample(candidates, k=count)
        )
    rng.shuffle(selected_rows)
    return selected_rows


def _to_display_image(image_tensor):
    image = image_tensor.permute(1, 2, 0).numpy()
    mean = np.asarray(_IMAGENET_MEAN)
    std = np.asarray(_IMAGENET_STD)
    return (image * std + mean).clip(0, 1)


def create_figure(
    dataset_name,
    domain,
    dataset,
    prep_label,
    output_path,
    seed,
    eligible_indices=None,
):
    dataframe = dataset.strategy.df.reset_index(drop=True)
    candidate_positions = (
        range(len(dataframe))
        if eligible_indices is None
        else eligible_indices
    )
    available_positions = [
        row_index for row_index in candidate_positions
        if pd.notna(dataframe.at[row_index, "image_path"])
        and Path(str(dataframe.at[row_index, "image_path"])).is_file()
    ]
    if not available_positions:
        raise RuntimeError(
            f"No existing image files remain for {dataset_name} "
            "after filtering."
        )

    available_df = dataframe.iloc[available_positions].reset_index(drop=True)
    labels = _row_taxon_labels(dataset.strategy, available_df)
    selected_indices = _select_balanced_rows(
        labels,
        SAMPLE_COUNT,
        Random(seed),
    )
    selected_positions = [available_positions[index] for index in selected_indices]

    _, validation_transform = _image_transforms()
    figure, axes = plt.subplots(
        ROWS,
        COLUMNS,
        figsize=(24, 7),
        squeeze=False,
    )
    for axis, row_index in zip(axes.flat, selected_positions):
        image, hierarchy, _, _ = dataset.strategy.sample(row_index)
        transformed = validation_transform(image)
        axis.imshow(_to_display_image(transformed))
        axis.set_title(_hierarchy_label(hierarchy), fontsize=6, pad=2, wrap=True)
        axis.axis("off")

    for axis in axes.flat[len(selected_positions):]:
        axis.axis("off")

    figure.tight_layout(rect=(0, 0, 1, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved representative figure: {output_path}")
    print(
        f"Selected {len(selected_positions)} images from "
        f"{len(set(labels))} available taxa."
    )


def main():
    args = parse_args()
    domain = _validate_domain(args.dataset, args.domain)
    dataset, prep_label = _make_dataset(args.dataset, domain)
    eligible_indices = None
    if args.dataset != "gbif":
        mappings = _gbif_training_mappings(domain)
        eligible_indices = filter_unseen_species(
            dataset,
            mappings,
            args.dataset.upper(),
        )
        if args.dataset in {"bjerge", "ip102"}:
            identifier_column = (
                "species_name" if args.dataset == "bjerge" else "label_id"
            )
            eligible_indices = _species_level_indices(
                dataset,
                eligible_indices,
                identifier_column,
                args.dataset.upper(),
            )
    else:
        print(
            "Using all GBIF test samples; the test runner does not apply "
            "filter_unseen_species to GBIF."
        )

    output_dir = args.output_dir or (
        Path("/home")
        / HENDRIX_USERS[domain]
        / domain
        / "analysis_results"
        / "representative_images"
    )
    output_path = output_dir / f"{args.dataset}_{domain}_representative_images.png"
    create_figure(
        args.dataset,
        domain,
        dataset,
        prep_label,
        output_path,
        args.seed,
        eligible_indices,
    )


if __name__ == "__main__":
    main()
