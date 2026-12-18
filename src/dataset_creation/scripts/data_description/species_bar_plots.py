import argparse
from collections import Counter
from itertools import groupby
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from config import COLOR_PALETTE, HENDRIX_USERS
from modeling.data_processing.description import DatasetDescriber
from modeling.data_processing.preparation import GBIFPreparationStrategy
from modeling.data_processing.prepared_dataset import PreparedDataset
from modeling.plotting.species_index_table import escape_latex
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


def format_count_axis(axis):
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))


def plot_counts(counts, dataset_name, domain, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    counts.to_csv(output_dir / f"{dataset_name}_species_counts.csv", header=True)
    for suffix in ("all", "top_bottom_10", "all_labeled", "all_compact"):
        reduced = suffix == "top_bottom_10"
        labeled = suffix == "all_labeled"
        compact = suffix == "all_compact"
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

        hide_species_names = compact or (domain == "insects" and not reduced and not labeled)
        if labeled:
            width = max(11, len(ticks) * 0.3 + 2)
        else:
            original_hides_names = domain == "insects" and not reduced
            width = max(11, min(24, len(ticks) * (0.08 if original_hides_names else 0.65)))
            if compact:
                width *= 0.6
        figure, axis = plt.subplots(figsize=(width, 7))
        bars = axis.bar(positions, displayed.to_numpy(), color=COLOR_PALETTE[domain]["mid"])
        if hide_species_names:
            axis.set_xticks([])
        else:
            axis.set_xticks(ticks, labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=14)
        padding = 0.4 if reduced else 0
        axis.set_xlim(bars[0].get_x() - padding, bars[-1].get_x() + bars[-1].get_width() + padding)
        axis.tick_params(axis="y", labelsize=16)
        format_count_axis(axis)
        axis.set_xlabel("Species", fontsize=18)
        axis.set_ylabel("Number of samples", fontsize=18)
        axis.set_title(f"Samples per species: {DISPLAY_NAMES.get(dataset_name, dataset_name)}", fontsize=20)
        if reduced:
            count_labels = axis.bar_label(
                bars, labels=["" if i < 10 else f"{value:,}" for i, value in enumerate(displayed)],
                padding=3, fontsize=12,
            )
            axis.margins(y=0.2)
        axis.grid(axis="y", linestyle="--", alpha=0.3)
        axis.set_axisbelow(True)
        figure.tight_layout()
        if reduced:
            figure.canvas.draw()
            for bar, label in zip(bars, count_labels):
                bar_width = bar.get_window_extent().width
                label_width = label.get_window_extent().width
                if label_width > 0.9 * bar_width:
                    label.set_fontsize(label.get_fontsize() * 0.9 * bar_width / label_width)
        output = output_dir / f"{dataset_name}_species_{suffix}.png"
        figure.savefig(output, dpi=200)
        plt.close(figure)
        print(f"Saved {output}", flush=True)


def plot_species_overlap(datasets, domain, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_names = list(datasets)
    counts = pd.concat(
        [series.rename(name) for name, series in datasets.items()], axis=1
    ).fillna(0).astype(int)
    counts.index.name = "species"
    counts = counts.sort_index().sort_values("GBIF", ascending=False, kind="stable")
    counts["datasets"] = [
        " + ".join(name for name, count in zip(dataset_names, row) if count)
        for row in counts[dataset_names].itertuples(index=False, name=None)
    ]
    counts.loc[counts["datasets"] == "GBIF", "datasets"] = "GBIF only"
    prefix = "_".join(name.lower() for name in dataset_names)
    csv_path = output_dir / f"{prefix}_species_overlap.csv"
    counts.to_csv(csv_path)

    colors = (
        OVERLAP_COLORS if domain == "insects" else {
            "GBIF only": OVERLAP_COLORS["GBIF only"],
            "GBIF + CNW": COLOR_PALETTE["plants"]["mid"],
        }
    )
    title_names = ", ".join(dataset_names[:-1]) + f" and {dataset_names[-1]}"
    external_names = " or ".join(dataset_names[1:])
    displayed = counts[counts["GBIF"] > 0]
    all_entries = list(displayed[["GBIF", "datasets"]].itertuples(name=None))
    for suffix in ("", "_labeled", "_shared"):
        labeled = bool(suffix)
        shared_only = suffix == "_shared"
        entries = all_entries
        if shared_only:
            entries = [entry for entry in all_entries if entry[2] != "GBIF only"]
        elif labeled:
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
            color=[colors[entry[2]] for _, entry in visible],
        )
        if labeled:
            axis.set_xticks(range(len(entries)), [entry[0] for entry in entries],
                            rotation=45, ha="right", rotation_mode="anchor", fontsize=14)
        else:
            axis.set_xticks([])
        if bars:
            axis.set_xlim(bars[0].get_x(), bars[-1].get_x() + bars[-1].get_width())
        else:
            message = f"No species shared with {external_names}"
            axis.text(0.5, 0.5, message, transform=axis.transAxes,
                      ha="center", va="center", fontsize=18)
            print(message, flush=True)
        axis.tick_params(axis="y", labelsize=16)
        format_count_axis(axis)
        axis.set_xlabel("GBIF species", fontsize=18)
        axis.set_ylabel("Number of GBIF samples", fontsize=18)
        axis.set_title(f"Species overlap: {title_names}", fontsize=20)
        axis.legend(
            handles=[
                Patch(facecolor=color, label=f"{name} ({(displayed['datasets'] == name).sum():,})")
                for name, color in colors.items()
                if not shared_only or name != "GBIF only"
            ],
            title=("Datasets (shared species)" if shared_only else
                   "Datasets (all GBIF species)" if labeled else "Datasets (species count)"),
            fontsize=14,
            title_fontsize=15,
        )
        axis.grid(axis="y", linestyle="--", alpha=0.3)
        axis.set_axisbelow(True)
        figure.tight_layout()
        output = output_dir / f"{prefix}_species_overlap{suffix}.png"
        figure.savefig(output, dpi=200)
        plt.close(figure)
        print(f"Saved {output}", flush=True)
    print(
        f"Saved {csv_path}; {(counts['GBIF'] == 0).sum():,} external-only species "
        "are listed in the CSV but not shown in the plot",
        flush=True,
    )


def plot_insect_overlap(gbif, ip102, bjerge, output_dir):
    plot_species_overlap({"GBIF": gbif, "IP102": ip102, "TL": bjerge}, "insects", output_dir)


def write_species_membership_table(datasets, domain, output_dir):
    species_names = sorted(
        set().union(*datasets.values()), key=lambda name: (name.casefold(), name)
    )
    headers = " & ".join(["Species", *(escape_latex(name) for name in datasets)]) + r" \\"
    columns = len(datasets) + 1
    lines = [
        r"% Requires \usepackage{longtable}, \usepackage{booktabs}, and \usepackage{amssymb}.",
        r"\begin{longtable}{l" + "c" * len(datasets) + "}",
        rf"\caption{{{domain.title()}: Species membership by dataset.}}"
        rf"\label{{tab:{domain}-species-membership}}" + r"\\",
        r"\toprule",
        headers,
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        headers,
        r"\midrule",
        r"\endhead",
        r"\midrule",
        rf"\multicolumn{{{columns}}}{{r}}{{Continued on next page}}" + r"\\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for species in species_names:
        cells = [escape_latex(species)] + [
            r"$\checkmark$" if species in members else ""
            for members in datasets.values()
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\end{longtable}")
    output = output_dir / f"{domain}_species_membership.tex"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)


def plot_species_venn(datasets, domain, output_dir, membership_datasets=None):
    species_sets = list(datasets.values())
    if len(species_sets) == 2:
        centers = [(-0.62, 0), (0.62, 0)]
        label_positions = [(-0.9, 1.4), (0.9, 1.4)]
        regions = [
            ((True, False), (-1.1, 0)),
            ((False, True), (1.1, 0)),
            ((True, True), (0, 0)),
        ]
        y_limits = (-1.4, 1.9)
    elif len(species_sets) == 3:
        centers = [(-0.65, 0.45), (0.65, 0.45), (0, -0.55)]
        label_positions = [(-1.25, 1.8), (1.25, 1.8), (0, -1.9)]
        regions = [
            ((True, False, False), (-1.2, 0.95)),
            ((False, True, False), (1.2, 0.95)),
            ((True, True, False), (0, 0.95)),
            ((False, False, True), (0, -1.3)),
            ((True, False, True), (-0.7, -0.3)),
            ((False, True, True), (0.7, -0.3)),
            ((True, True, True), (0, 0.05)),
        ]
        y_limits = (-2.2, 2.2)
    else:
        raise ValueError("A species Venn diagram requires two or three datasets")

    region_counts = Counter(
        tuple(species in species_set for species_set in species_sets)
        for species in set().union(*species_sets)
    )
    colors = [COLOR_PALETTE[domain]["mid"], COLOR_PALETTE[domain]["complementary"],
              COLOR_PALETTE["teal"]["mid"]]
    figure, axis = plt.subplots(figsize=(9, 7))
    for center, color in zip(centers, colors):
        axis.add_patch(Circle(center, 1.1, facecolor=color, edgecolor=color, alpha=0.35, linewidth=2))
    for membership, position in regions:
        axis.text(*position, f"{region_counts[membership]:,}", ha="center", va="center", fontsize=20)
    for (name, species), position in zip(datasets.items(), label_positions):
        axis.text(*position, f"{name}\n(n={len(species):,})", ha="center", va="center", fontsize=18)
    axis.set_xlim(-2.1, 2.1)
    axis.set_ylim(*y_limits)
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_title(f"{domain.title()}: Species overlap", fontsize=20)
    figure.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{domain}_species_venn.png"
    figure.savefig(output, dpi=200)
    plt.close(figure)
    print(f"Saved {output}", flush=True)
    if membership_datasets is None:
        membership_datasets = datasets
    write_species_membership_table(membership_datasets, domain, output_dir)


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
        datasets = {
            "GBIF": set(counts["gbif_sampled"].index),
            "IP102": set(counts["ip102_pad_resize"].index),
            "TL": set(counts["bjerge_pad_resize"].index),
        }
        membership_datasets = {
            "GBIF": datasets["GBIF"],
            "IP102": datasets["IP102"],
            "IP102 (discard)": set(counts["ip102_discard"].index),
            "TL": datasets["TL"],
        }
    else:
        plot_species_overlap({
            "GBIF": counts["gbif_sampled"],
            "CNW": counts["cnw_pad_resize"],
        }, "plants", output_dir)
        datasets = {
            "GBIF": set(counts["gbif_sampled"].index),
            "CNW": set(counts["cnw_pad_resize"].index),
        }
        membership_datasets = {
            **datasets,
            "CNW (discard)": set(counts["cnw_discard"].index),
        }
    plot_species_venn(datasets, domain, output_dir, membership_datasets=membership_datasets)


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
