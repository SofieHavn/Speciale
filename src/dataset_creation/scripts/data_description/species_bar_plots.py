import argparse
from itertools import groupby
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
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

OVERLAP_COLORS = {
    "GBIF only": "#9B9B9B",
    "GBIF + IP102": "#2E659B",
    "GBIF + TL": "#E5953A",
    "GBIF + IP102 + TL": "#6D4A8A",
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
    for suffix in ("all", "top_bottom_10", "all_labeled"):
        reduced = suffix == "top_bottom_10"
        labeled = suffix == "all_labeled"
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

        hide_species_names = domain == "insects" and not reduced and not labeled
        if labeled:
            width = max(11, len(ticks) * 0.3 + 2)
        else:
            width = max(11, min(24, len(ticks) * (0.08 if hide_species_names else 0.65)))
        figure, axis = plt.subplots(figsize=(width, 7))
        bars = axis.bar(positions, displayed.to_numpy(), color=COLOR_PALETTE[domain]["mid"])
        if hide_species_names:
            axis.set_xticks([])
        else:
            axis.set_xticks(ticks, labels, rotation=90, fontsize=12)
        padding = 0.4 if reduced else 0
        axis.set_xlim(bars[0].get_x() - padding, bars[-1].get_x() + bars[-1].get_width() + padding)
        axis.tick_params(axis="y", labelsize=12)
        axis.set_xlabel("Species (sorted by sample count)", fontsize=15)
        axis.set_ylabel("Number of samples", fontsize=15)
        axis.set_title(f"Samples per species: {DISPLAY_NAMES.get(dataset_name, dataset_name)}", fontsize=18)
        if reduced:
            axis.bar_label(bars, labels=[f"{value:,}" for value in displayed], padding=3, fontsize=12)
            axis.margins(y=0.2)
        axis.grid(axis="y", linestyle="--", alpha=0.3)
        axis.set_axisbelow(True)
        figure.tight_layout()
        output = output_dir / f"{dataset_name}_species_{suffix}.png"
        figure.savefig(output, dpi=200)
        plt.close(figure)
        print(f"Saved {output}", flush=True)


def plot_insect_overlap(gbif, ip102, bjerge, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = pd.concat(
        [gbif.rename("GBIF"), ip102.rename("IP102"), bjerge.rename("TL")],
        axis=1,
    ).fillna(0).astype(int)
    counts.index.name = "species"
    counts = counts.sort_index().sort_values("GBIF", ascending=False, kind="stable")
    counts["datasets"] = [
        " + ".join(name for name, count in zip(("GBIF", "IP102", "TL"), row) if count)
        for row in counts[["GBIF", "IP102", "TL"]].itertuples(index=False, name=None)
    ]
    counts.loc[counts["datasets"] == "GBIF", "datasets"] = "GBIF only"
    csv_path = output_dir / "gbif_ip102_tl_species_overlap.csv"
    counts.to_csv(csv_path)

    displayed = counts[counts["GBIF"] > 0]
    all_entries = list(displayed[["GBIF", "datasets"]].itertuples(name=None))
    for labeled in (False, True):
        entries = all_entries
        if labeled:
            entries = []
            for gbif_only, group in groupby(all_entries, key=lambda row: row[2] == "GBIF only"):
                stretch = list(group)
                if gbif_only and len(stretch) > 2:
                    entries.extend([
                        stretch[0],
                        (f"... {len(stretch) - 2} GBIF-only omitted ...", 0, ""),
                        stretch[-1],
                    ])
                else:
                    entries.extend(stretch)

        width = max(11, len(entries) * 0.3 + 2) if labeled else max(11, min(24, len(entries) * 0.08))
        figure, axis = plt.subplots(figsize=(width, 7))
        visible = [(i, entry) for i, entry in enumerate(entries) if entry[2]]
        bars = axis.bar(
            [i for i, _ in visible],
            [entry[1] for _, entry in visible],
            color=[OVERLAP_COLORS[entry[2]] for _, entry in visible],
        )
        if labeled:
            axis.set_xticks(range(len(entries)), [entry[0] for entry in entries], rotation=90, fontsize=12)
        else:
            axis.set_xticks([])
        axis.set_xlim(bars[0].get_x(), bars[-1].get_x() + bars[-1].get_width())
        axis.tick_params(axis="y", labelsize=12)
        axis.set_xlabel("GBIF species (sorted by sample count)", fontsize=15)
        axis.set_ylabel("Number of GBIF samples", fontsize=15)
        axis.set_title("Species overlap: GBIF, IP102 and TL", fontsize=18)
        axis.legend(
            handles=[
                Patch(facecolor=color, label=f"{name} ({(displayed['datasets'] == name).sum():,})")
                for name, color in OVERLAP_COLORS.items()
            ],
            title="Datasets (all GBIF species)" if labeled else "Datasets (species count)",
            fontsize=12,
            title_fontsize=13,
        )
        axis.grid(axis="y", linestyle="--", alpha=0.3)
        axis.set_axisbelow(True)
        figure.tight_layout()
        suffix = "_labeled" if labeled else ""
        output = output_dir / f"gbif_ip102_tl_species_overlap{suffix}.png"
        figure.savefig(output, dpi=200)
        plt.close(figure)
        print(f"Saved {output}", flush=True)
    print(
        f"Saved {csv_path}; {(counts['GBIF'] == 0).sum():,} external-only species "
        "are listed in the CSV but not shown in the plot",
        flush=True,
    )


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
    counts = {"gbif_sampled": species_counts(gbif_enriched, "gbif_sampled")}
    plot_counts(counts["gbif_sampled"], "gbif_sampled", domain, output_dir)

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
        counts[name] = species_counts(enriched, name)
        plot_counts(counts[name], name, domain, output_dir)
    if domain == "insects":
        plot_insect_overlap(
            counts["gbif_sampled"], counts["ip102_pad_resize"],
            counts["bjerge_pad_resize"], output_dir,
        )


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
