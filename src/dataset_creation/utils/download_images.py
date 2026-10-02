import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}


def safe_remove_directory(path, allowed_parent):
    """
    Remove a directory only if it is strictly inside allowed_parent.
    """

    path = Path(path).resolve()
    allowed_parent = Path(allowed_parent).resolve()

    # Never delete the output directory itself.
    if path == allowed_parent:
        raise RuntimeError(
            f"Refusing to delete output directory: {path}"
        )

    # Never delete anything outside the output directory.
    if allowed_parent not in path.parents:
        raise RuntimeError(
            f"Refusing to delete path outside output folder: {path}"
        )

    if path.exists():
        shutil.rmtree(path)


def load_species(occurrence_file):
    """
    Create mapping:
        gbifID -> species name
    """

    lookup = {}

    with open(
        occurrence_file,
        "r",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            gbif_id = row.get(
                "gbifID",
                ""
            ).strip()

            species = row.get(
                "species",
                ""
            ).strip()

            # Fall back to scientificName
            if not species:
                species = row.get(
                    "scientificName",
                    ""
                ).strip()

            if not species:
                species = "Unknown_species"

            if gbif_id:
                lookup[gbif_id] = species

    return lookup


def safe_species_name(name):
    """
    Create a filesystem-safe species directory name.
    """

    unsafe = '<>:"/\\|?*'

    for char in unsafe:
        name = name.replace(
            char,
            "_"
        )

    return "_".join(
        name.split()
    )


def image_already_exists(
    output_folder,
    species,
    gbif_id,
    image_number
):
    """
    Check whether this image has already been downloaded.

    The exact extension may differ, so check all supported
    image extensions.
    """

    species_folder = (
        output_folder
        / safe_species_name(species)
    )

    stem = f"{gbif_id}_{image_number}"

    for extension in IMAGE_EXTENSIONS:

        if (
            species_folder
            / f"{stem}{extension}"
        ).is_file():
            return True

    return False


def multimedia_batches(
    multimedia_file,
    species_lookup,
    output_folder,
    batch_size,
    limit=None
):
    """
    Read multimedia.txt as a stream.

    Only one batch is kept in memory at a time.

    Images that already exist in output_folder are skipped.
    """

    allowed_ids = set(
        species_lookup.keys()
    )

    counts = {}

    batch = []

    total_candidates = 0

    with open(
        multimedia_file,
        "r",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(
            f,
            delimiter="\t"
        )

        for row in reader:

            gbif_id = row.get(
                "gbifID",
                ""
            ).strip()

            if gbif_id not in allowed_ids:
                continue

            media_type = row.get(
                "type",
                ""
            ).strip()

            if (
                media_type
                and media_type != "StillImage"
            ):
                continue

            url = row.get(
                "identifier",
                ""
            ).strip()

            if not url:
                continue

            counts[gbif_id] = (
                counts.get(gbif_id, 0) + 1
            )

            image_number = counts[gbif_id]

            total_candidates += 1

            # --limit refers to candidate image URLs,
            # just like in the previous script.
            if (
                limit is not None
                and total_candidates > limit
            ):
                break

            species = species_lookup.get(
                gbif_id,
                "Unknown_species"
            )

            # Do not download an image that is already
            # safely stored in the final dataset.
            if image_already_exists(
                output_folder,
                species,
                gbif_id,
                image_number
            ):
                continue

            batch.append({
                "url": url,
                "gbifID": gbif_id,
                "species": species,
                "image_number": image_number,
            })

            if len(batch) >= batch_size:

                yield batch

                # Release the previous batch before
                # continuing through multimedia.txt.
                batch = []

    if batch:
        yield batch


def create_img2dataset_input(
    images,
    output_file
):
    """
    Create JSONL input for one img2dataset batch.
    """

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        for item in images:

            record = {
                "url": item["url"],
                "gbifID": item["gbifID"],
                "species": item["species"],
                "image_number": item["image_number"],
            }

            f.write(
                json.dumps(record)
                + "\n"
            )


def run_img2dataset(
    args,
    input_file,
    temp_folder
):
    """
    Run img2dataset for one batch.
    """

    command = [
        "img2dataset",

        f"--url_list={input_file}",

        "--input_format=jsonl",

        "--url_col=url",

        f"--output_folder={temp_folder}",

        "--output_format=files",

        (
            f"--thread_count="
            f"{args.thread_count}"
        ),

        (
            f"--processes_count="
            f"{args.processes_count}"
        ),

        (
            f"--image_size="
            f"{args.image_size}"
        ),
    ]

    if args.resize_mode:

        command.append(
            f"--resize_mode={args.resize_mode}"
        )

    result = subprocess.run(
        command
    )

    if result.returncode != 0:

        raise RuntimeError(
            "img2dataset failed."
        )


def build_image_lookup(
    temp_folder
):
    """
    Scan one img2dataset batch and create:

        image key -> image path
    """

    temp_folder = Path(
        temp_folder
    )

    image_lookup = {}

    for image_path in temp_folder.rglob("*"):

        if not image_path.is_file():
            continue

        if (
            image_path.suffix.lower()
            not in IMAGE_EXTENSIONS
        ):
            continue

        image_lookup[
            image_path.stem
        ] = image_path

    return image_lookup


def organize_images(
    temp_folder,
    output_folder,
    images
):
    """
    Move successfully downloaded images from one batch
    into their final species folders.
    """

    temp_folder = Path(
        temp_folder
    )

    output_folder = Path(
        output_folder
    )

    url_lookup = {}

    for item in images:

        url_lookup[
            item["url"]
        ] = {
            "gbifID": item["gbifID"],
            "species": item["species"],
            "image_number": item["image_number"],
        }

    parquet_files = list(
        temp_folder.rglob(
            "*.parquet"
        )
    )

    if not parquet_files:

        raise RuntimeError(
            "No parquet files produced by img2dataset."
        )

    image_lookup = build_image_lookup(
        temp_folder
    )

    for parquet_file in parquet_files:

        df = pd.read_parquet(
            parquet_file
        )

        for _, row in df.iterrows():

            # Failed downloads are skipped.
            if row["status"] != "success":
                continue

            url = row["url"]

            key = str(
                row["key"]
            )

            metadata = url_lookup.get(
                url
            )

            if metadata is None:
                continue

            source = image_lookup.get(
                key
            )

            if source is None:
                continue

            gbif_id = metadata[
                "gbifID"
            ]

            species = metadata[
                "species"
            ]

            image_number = metadata[
                "image_number"
            ]

            species_folder = (
                output_folder
                / safe_species_name(
                    species
                )
            )

            species_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            destination = (
                species_folder
                / (
                    f"{gbif_id}_"
                    f"{image_number}"
                    f"{source.suffix.lower()}"
                )
            )

            # Never overwrite an existing final image.
            if destination.exists():
                continue

            shutil.move(
                str(source),
                str(destination)
            )


def process_batch(
    args,
    batch,
    output_folder,
    batch_number
):
    """
    Download, organize and clean one batch.
    """

    temp_folder = (
        output_folder
        / (
            "_img2dataset_temp_"
            f"{batch_number:06d}"
        )
    )

    input_file = (
        output_folder
        / (
            "_img2dataset_input_"
            f"{batch_number:06d}.jsonl"
        )
    )

    # A previous interrupted run may have left
    # this batch's temporary directory behind.
    safe_remove_directory(
        temp_folder,
        output_folder
    )

    input_file.unlink(
        missing_ok=True
    )

    create_img2dataset_input(
        batch,
        input_file
    )

    try:

        run_img2dataset(
            args,
            input_file,
            temp_folder
        )

        organize_images(
            temp_folder,
            output_folder,
            batch
        )

    finally:

        # Unless explicitly requested otherwise,
        # clean only this batch's temporary files.
        if not args.keep_temp:

            safe_remove_directory(
                temp_folder,
                output_folder
            )

            input_file.unlink(
                missing_ok=True
            )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Download GBIF images using img2dataset "
            "in memory-safe batches and organize "
            "them by species."
        )
    )

    parser.add_argument(
        "--occurrence",
        default="occurrences.csv"
    )

    parser.add_argument(
        "--multimedia",
        default="multimedia.txt"
    )

    parser.add_argument(
        "--output_folder",
        default="images"
    )

    parser.add_argument(
        "--image_size",
        type=int,
        default=224
    )

    parser.add_argument(
        "--thread_count",
        type=int,
        default=8
    )

    parser.add_argument(
        "--processes_count",
        type=int,
        default=1
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=10000,
        help=(
            "Number of image URLs sent to "
            "img2dataset at a time"
        )
    )

    parser.add_argument(
        "--resize_mode",
        default="keep_ratio"
    )

    parser.add_argument(
        "--keep_temp",
        action="store_true",
        help=(
            "Keep temporary img2dataset batch files"
        )
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Limit number of candidate image URLs "
            "for testing"
        )
    )

    args = parser.parse_args()

    if (
        args.limit is not None
        and args.limit <= 0
    ):
        parser.error(
            "--limit must be greater than 0"
        )

    if args.thread_count <= 0:
        parser.error(
            "--thread_count must be greater than 0"
        )

    if args.processes_count <= 0:
        parser.error(
            "--processes_count must be greater than 0"
        )

    if args.image_size <= 0:
        parser.error(
            "--image_size must be greater than 0"
        )

    if args.batch_size <= 0:
        parser.error(
            "--batch_size must be greater than 0"
        )

    occurrence_file = Path(
        args.occurrence
    ).resolve()

    multimedia_file = Path(
        args.multimedia
    ).resolve()

    if not occurrence_file.is_file():

        raise SystemExit(
            f"Occurrence file not found: "
            f"{occurrence_file}"
        )

    if not multimedia_file.is_file():

        raise SystemExit(
            f"Multimedia file not found: "
            f"{multimedia_file}"
        )

    output_folder = Path(
        args.output_folder
    ).resolve()

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    species_lookup = load_species(
        occurrence_file
    )

    batches_processed = 0

    for batch_number, batch in enumerate(
        multimedia_batches(
            multimedia_file,
            species_lookup,
            output_folder,
            args.batch_size,
            args.limit
        ),
        start=1
    ):

        process_batch(
            args,
            batch,
            output_folder,
            batch_number
        )

        batches_processed += 1

    # No batches means every candidate image covered
    # by the run already exists, or there were no
    # downloadable image URLs.
    if batches_processed == 0:
        return


if __name__ == "__main__":
    main()