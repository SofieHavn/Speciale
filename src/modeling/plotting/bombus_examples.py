import argparse
import csv
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modeling.data_processing.image_transforms import evaluation_geometry
from modeling.data_processing.preparation import BjergePreparationStrategy


PANELS = (
    ("GBIF", "Bombus terrestris"),
    ("GBIF", "Bombus hortorum"),
    ("Bjerge", "Bombus terrestris"),
)
EVALUATION_GEOMETRY = transforms.Compose(evaluation_geometry())


def load_candidates(gbif_manifest, gbif_hierarchy, bjerge_manifest):
    species_names = {species for _, species in PANELS}
    hierarchy = pd.read_csv(
        gbif_hierarchy, usecols=["gbifID", "species"], dtype="string"
    )
    hierarchy = hierarchy.dropna(subset=["gbifID", "species"])
    hierarchy["species"] = hierarchy["species"].str.strip()
    hierarchy = hierarchy[hierarchy["species"].isin(species_names)]
    conflicts = hierarchy.groupby("gbifID")["species"].nunique()
    if (conflicts > 1).any():
        raise ValueError("GBIF hierarchy has conflicting species for an identifier")
    species_by_id = hierarchy.drop_duplicates("gbifID").set_index("gbifID")["species"]

    candidates = {panel: set() for panel in PANELS}
    for chunk in pd.read_csv(
        gbif_manifest, usecols=["gbifID", "image_path"], dtype="string", chunksize=100_000
    ):
        chunk = chunk.dropna(subset=["gbifID", "image_path"])
        chunk["species"] = chunk["gbifID"].map(species_by_id)
        for species in species_names:
            candidates[("GBIF", species)].update(
                chunk.loc[chunk["species"] == species, "image_path"].tolist()
            )

    bjerge = pd.read_csv(
        bjerge_manifest, usecols=["species_name", "image_path"], dtype="string"
    ).dropna(subset=["species_name", "image_path"])
    # Bjerge species-level folders are named "order family genus species".
    parts = bjerge["species_name"].str.split()
    names = parts.map(lambda words: " ".join(words[2:]) if len(words) >= 4 else "")
    candidates[("Bjerge", "Bombus terrestris")].update(
        bjerge.loc[names == "Bombus terrestris", "image_path"].tolist()
    )

    for panel, paths in candidates.items():
        if not paths:
            raise ValueError(f"No {panel[0]} candidates for {panel[1]}")
    return candidates


def select_images(candidates, seeds):
    if len(seeds) != len(set(seeds)):
        raise ValueError("Seeds must be distinct")
    used = {panel: set() for panel in PANELS}
    selections = []
    for seed in seeds:
        rng = random.Random(seed)
        selection = []
        for panel in PANELS:
            paths = sorted(candidates[panel] - used[panel])
            rng.shuffle(paths)
            for path in paths:
                try:
                    with Image.open(path) as image:
                        image = image.convert("RGB")
                        image.load()
                    if panel[0] == "Bjerge":
                        image = BjergePreparationStrategy._pad_image(image)
                    image = EVALUATION_GEOMETRY(image)
                except (OSError, ValueError, UnidentifiedImageError) as error:
                    print(f"Could not load {path}: {error}", flush=True)
                    continue
                used[panel].add(path)
                selection.append((panel, path, image))
                break
            else:
                raise ValueError(
                    f"Not enough usable distinct images for {panel[0]} {panel[1]}"
                )
        selections.append((seed, selection))
    return selections


def create_plots(selections, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for seed, selection in selections:
        rows = []
        figure, axes = plt.subplots(1, 3, figsize=(10.5, 4), layout="constrained")
        figure.get_layout_engine().set(w_pad=0.15, h_pad=0.15)
        for axis, ((dataset, species), path, image) in zip(axes, selection):
            axis.imshow(image)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            display_name = "TL" if dataset == "Bjerge" else dataset
            axis.set_title(f"{species}\n{display_name}", fontsize=15, fontstyle="italic", pad=10)
            rows.append((seed, dataset, species, path))
        output = output_dir / f"bombus_examples_seed_{seed}.png"
        figure.savefig(output, dpi=250, facecolor="white", bbox_inches="tight", pad_inches=0.15)
        plt.close(figure)
        print(f"Saved {output}", flush=True)

        index = output_dir / f"bombus_examples_seed_{seed}_sources.csv"
        with index.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["seed", "dataset", "species", "image_path"])
            writer.writerows(rows)
        print(f"Saved image sources: {index}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Create three-panel GBIF and Bjerge Bombus image examples."
    )
    parser.add_argument("--gbif-manifest", type=Path, required=True)
    parser.add_argument("--gbif-hierarchy", type=Path, required=True)
    parser.add_argument("--bjerge-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    candidates = load_candidates(
        args.gbif_manifest, args.gbif_hierarchy, args.bjerge_manifest
    )
    selections = select_images(candidates, args.seeds)
    create_plots(selections, args.output_dir)


if __name__ == "__main__":
    main()
