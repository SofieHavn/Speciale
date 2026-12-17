import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from config import COLOR_PALETTE, HENDRIX_USERS
from modeling.data_processing.description import DatasetDescriber
from modeling.data_processing.preparation import GBIFPreparationStrategy
from modeling.data_processing.prepared_dataset import PreparedDataset
from modeling.runners.runner_data import (
    _build_test_datasets,
    _dataset_paths,
    _image_transforms,
)

DISPLAY_NAMES = {
    "gbif_sampled": "GBIF full dataset",
    "bjerge_pad_resize": "TL",
    "ip102_pad_resize": "IP102",
    "ip102_discard": "IP102 (discard)",
    "cnw_pad_resize": "CNW",
    "cnw_discard": "CNW (discard)",
}


def species_counts(enriched, dataset_name):
    species = enriched["species"].astype("string").str.strip()
    valid = species.notna() & ~species.str.casefold().isin(
        {"", "nan", "none", "<na>", "<unk>"}
    )
    print(
        f"{dataset_name}: {int(valid.sum()):,} species-labeled samples; "
        f"{int((~valid).sum()):,} without a species label",
        flush=True,
    )
    counts = species[valid].value_counts().rename_axis("species").rename("count")
    if counts.empty:
        raise ValueError(f"{dataset_name} has no species-labeled samples")
    return counts.sort_index().sort_values(ascending=False, kind="stable")


def plot_counts(counts, dataset_name, domain, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    counts.to_csv(output_dir / f"{dataset_name}_species_counts.csv", header=True)
    for reduced in (False, True):
        if reduced and len(counts) > 20:
            displayed = pd.concat([counts.head(10), counts.tail(10)])
            positions = list(range(10)) + list(range(11, 21))
            ticks = positions[:10] + [10] + positions[10:]
            labels = list(displayed.index[:10]) + [
                f"... {len(counts) - 20} omitted ..."
            ] + list(displayed.index[10:])
        else:
            displayed = counts
            positions = list(range(len(counts)))
            ticks = positions
            labels = list(counts.index)

        hide_species_names = domain == "insects" and not reduced
        width = max(11, min(24, len(ticks) * (0.08 if hide_species_names else 0.65)))
        figure, axis = plt.subplots(figsize=(width, 7))
        bars = axis.bar(positions, displayed.to_numpy(), color=COLOR_PALETTE[domain]["mid"])
        if not reduced:
            axis.set_xlim(bars[0].get_x(), bars[-1].get_x() + bars[-1].get_width())
        if hide_species_names:
            axis.set_xticks([])
        else:
            axis.set_xticks(ticks, labels, rotation=90, fontsize=9)
        axis.set_xlabel("Species (sorted by sample count)")
        axis.set_ylabel("Number of samples")
        axis.set_title(f"Samples per species: {DISPLAY_NAMES.get(dataset_name, dataset_name)}")
        if reduced:
            axis.bar_label(bars, labels=[f"{value:,}" for value in displayed], padding=3, fontsize=9)
            axis.margins(y=0.2)
        axis.grid(axis="y", linestyle="--", alpha=0.3)
        axis.set_axisbelow(True)
        figure.tight_layout()
        suffix = "top_bottom_10" if reduced else "all"
        output = output_dir / f"{dataset_name}_species_{suffix}.png"
        figure.savefig(output, dpi=200)
        plt.close(figure)
        print(f"Saved {output}", flush=True)


def make_plots(domain, data_dir, external_dir, output_dir):
    hierarchy_path = data_dir / "occurrences.csv"
    train_path = data_dir / "train_moved.csv"
    strategy = GBIFPreparationStrategy(
        str(data_dir / "split_images" / "train"),
        str(hierarchy_path),
        str(train_path),
    )
    mappings = strategy.get_label_mappings()
    splits = [
        pd.read_csv(data_dir / f"{split}_moved.csv")
        for split in ("train", "val", "test")
    ]
    manifest = pd.concat(splits, ignore_index=True)
    if manifest["gbifID"].isna().any() or manifest["gbifID"].duplicated().any():
        raise ValueError("GBIF sampled splits must contain one row per occurrence")
    gbif = PreparedDataset(manifest, strategy.hierarchy_df)
    gbif_enriched = DatasetDescriber(gbif).enriched_manifest()
    plot_counts(species_counts(gbif_enriched, "gbif_sampled"), "gbif_sampled", domain, output_dir)

    _, evaluation_transform = _image_transforms()
    loaders, _, _, _ = _build_test_datasets(
        domain=domain,
        paths=_dataset_paths(domain, external_dir),
        mappings=mappings,
        test_image_dir=data_dir / "split_images" / "test",
        hierarchy_path=hierarchy_path,
        test_data_path=data_dir / "test_moved.csv",
        data_dir=data_dir,
        batch_size=8,
        num_workers=0,
        evaluation_transform=evaluation_transform,
        persist_cnw_artifacts=False,
    )
    variants = (
        (("bjerge_pad", "bjerge_pad_resize"), ("ip102_pad", "ip102_pad_resize"),
         ("ip102_discard", "ip102_discard"))
        if domain == "insects"
        else (("cnw_pad", "cnw_pad_resize"), ("cnw_discard", "cnw_discard"))
    )
    for key, name in variants:
        subset = loaders[key].dataset.dataset
        dataset = subset.dataset
        manifest = dataset.strategy.df.iloc[subset.indices]
        enriched = DatasetDescriber(dataset, manifest_df=manifest).enriched_manifest()
        plot_counts(species_counts(enriched, name), name, domain, output_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Plot sampled GBIF and evaluation-filtered external species counts."
    )
    parser.add_argument("--domain", choices=("insects", "plants"), required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--external-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    home = Path("/home") / HENDRIX_USERS[args.domain]
    data_dir = args.data_dir or home / args.domain
    external_dir = args.external_dir or home
    output_dir = args.output_dir or (
        data_dir / "analysis_results" / "plots" / args.domain / "species_bar_plots"
    )
    make_plots(args.domain, data_dir, external_dir, output_dir)


if __name__ == "__main__":
    main()
