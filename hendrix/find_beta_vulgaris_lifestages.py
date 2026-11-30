import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw


STAGES = {
    8: "Sugar beet two-leaf stage",
    9: "Sugar beet four-leaf stage",
    10: "Sugar beet six-leaf stage",
    11: "Sugar beet eight-leaf stage",
    12: "Sugar beet max stage",
}
TILE_WIDTH = 340
TILE_HEIGHT = 270
EXAMPLES_PER_STAGE = 3


def parse_args():
    parser = argparse.ArgumentParser(
        description="Find CropAndWeed Beta vulgaris examples from different life stages."
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path("/home/gdx888/cnw2"),
    )
    parser.add_argument(
        "--bbox-dir",
        type=Path,
        default=Path("/home/gdx888/cnw/bboxes/Scientific"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/gdx888/plants/analysis_results"),
    )
    parser.add_argument(
        "--examples-csv",
        type=Path,
        default=None,
        help="Read existing Beta vulgaris example rows and crop their images.",
    )
    parser.add_argument(
        "--row-index",
        type=int,
        default=None,
        help="Optional zero-based data-row index within --examples-csv.",
    )
    return parser.parse_args()


def index_images(image_dir):
    image_paths = {}
    for path in image_dir.rglob("*"):
        if path.is_file() and path.suffix.casefold() in {
            ".jpg",
            ".jpeg",
            ".png",
        }:
            image_paths.setdefault(path.stem, path)
    return image_paths


def read_stage_annotations(bbox_dir, image_paths):
    annotations = {stage_id: [] for stage_id in STAGES}
    counts = {stage_id: 0 for stage_id in STAGES}

    for bbox_path in sorted(bbox_dir.rglob("*.csv")):
        image_path = image_paths.get(bbox_path.stem)
        if image_path is None:
            continue

        with bbox_path.open(newline="") as annotation_file:
            for bbox_number, row in enumerate(csv.reader(annotation_file)):
                if len(row) < 5:
                    continue
                try:
                    coordinates = tuple(int(value) for value in row[:4])
                    stage_id = int(row[4])
                except ValueError:
                    continue
                if stage_id not in STAGES:
                    continue

                counts[stage_id] += 1
                if len(annotations[stage_id]) < EXAMPLES_PER_STAGE:
                    annotations[stage_id].append(
                        {
                            "stage_id": stage_id,
                            "stage": STAGES[stage_id],
                            "image_path": image_path,
                            "bbox_number": bbox_number,
                            "bbox": coordinates,
                        }
                    )

    return annotations, counts


def save_examples(examples, counts, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "beta_vulgaris_lifestage_examples.csv"
    with csv_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=(
                "stage_id",
                "stage",
                "image_path",
                "bbox_number",
                "left",
                "top",
                "right",
                "bottom",
            ),
        )
        writer.writeheader()
        for stage_examples in examples.values():
            for example in stage_examples:
                left, top, right, bottom = example["bbox"]
                writer.writerow(
                    {
                        "stage_id": example["stage_id"],
                        "stage": example["stage"],
                        "image_path": example["image_path"],
                        "bbox_number": example["bbox_number"],
                        "left": left,
                        "top": top,
                        "right": right,
                        "bottom": bottom,
                    }
                )

    example_count = sum(len(stage_examples) for stage_examples in examples.values())
    columns = 3
    rows = max(1, (example_count + columns - 1) // columns)
    sheet = Image.new(
        "RGB",
        (columns * TILE_WIDTH, rows * TILE_HEIGHT),
        "white",
    )
    draw = ImageDraw.Draw(sheet)

    tile_index = 0
    for stage_id, stage_examples in examples.items():
        for example in stage_examples:
            column = tile_index % columns
            row = tile_index // columns
            x = column * TILE_WIDTH
            y = row * TILE_HEIGHT
            left, top, right, bottom = example["bbox"]
            with Image.open(example["image_path"]) as source_image:
                image_width, image_height = source_image.size
                crop_box = (
                    max(0, left),
                    max(0, top),
                    min(image_width, right),
                    min(image_height, bottom),
                )
                crop = source_image.convert("RGB").crop(crop_box)
                crop.thumbnail((TILE_WIDTH - 20, TILE_HEIGHT - 65))
                sheet.paste(crop, (x + 10, y + 10))

            draw.text(
                (x + 10, y + TILE_HEIGHT - 48),
                f"{STAGES[stage_id]} | {example['image_path'].name}",
                fill="black",
            )
            draw.text(
                (x + 10, y + TILE_HEIGHT - 28),
                f"bbox #{example['bbox_number']}",
                fill="black",
            )
            tile_index += 1

    sheet_path = output_dir / "beta_vulgaris_lifestage_contact_sheet.png"
    sheet.save(sheet_path)

    print("Beta vulgaris / Sugar beet life-stage annotations:")
    for stage_id, stage in STAGES.items():
        print(
            f"  {stage_id}: {stage}: {counts[stage_id]} annotations, "
            f"{len(examples[stage_id])} examples saved"
        )
    print(f"Examples CSV: {csv_path}")
    print(f"Contact sheet: {sheet_path}")


def crop_examples_from_csv(examples_csv, image_dir, output_dir, row_index=None):
    if not examples_csv.is_file():
        raise FileNotFoundError(f"Examples CSV not found: {examples_csv}")

    with examples_csv.open(newline="") as input_file:
        rows = list(csv.DictReader(input_file))
    if not rows:
        raise ValueError(f"Examples CSV has no data rows: {examples_csv}")

    required_columns = {
        "stage_id",
        "stage",
        "image_path",
        "bbox_number",
        "left",
        "top",
        "right",
        "bottom",
    }
    missing_columns = required_columns - set(rows[0])
    if missing_columns:
        raise ValueError(
            "Examples CSV is missing required columns: "
            f"{sorted(missing_columns)}"
        )
    if row_index is not None:
        if row_index < 0 or row_index >= len(rows):
            raise IndexError(
                f"Row index {row_index} is out of range for {len(rows)} rows."
            )
        rows = [rows[row_index]]

    image_paths = index_images(image_dir) if image_dir.is_dir() else {}
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = 3
    rows_per_sheet = max(1, (len(rows) + columns - 1) // columns)
    sheet = Image.new(
        "RGB",
        (columns * TILE_WIDTH, rows_per_sheet * TILE_HEIGHT),
        "white",
    )
    draw = ImageDraw.Draw(sheet)

    for tile_index, example in enumerate(rows):
        image_path = Path(example["image_path"])
        if not image_path.is_file():
            image_path = image_paths.get(image_path.stem)
        if image_path is None or not image_path.is_file():
            raise FileNotFoundError(
                "Could not locate image from CSV row: "
                f"{example['image_path']}"
            )

        left, top, right, bottom = (
            int(example[column])
            for column in ("left", "top", "right", "bottom")
        )
        column = tile_index % columns
        row = tile_index // columns
        x = column * TILE_WIDTH
        y = row * TILE_HEIGHT
        with Image.open(image_path) as source_image:
            image_width, image_height = source_image.size
            crop_box = (
                max(0, left),
                max(0, top),
                min(image_width, right),
                min(image_height, bottom),
            )
            crop = source_image.convert("RGB").crop(crop_box)
            crop.thumbnail((TILE_WIDTH - 20, TILE_HEIGHT - 65))
            sheet.paste(crop, (x + 10, y + 10))

        draw.text(
            (x + 10, y + TILE_HEIGHT - 48),
            f"{example['stage']} | {image_path.name}",
            fill="black",
        )
        draw.text(
            (x + 10, y + TILE_HEIGHT - 28),
            f"bbox #{example['bbox_number']}",
            fill="black",
        )

    sheet_path = output_dir / "beta_vulgaris_lifestage_contact_sheet.png"
    sheet.save(sheet_path)
    print(f"Read examples from: {examples_csv}")
    print(f"Cropped {len(rows)} example(s) into: {sheet_path}")


def main():
    args = parse_args()
    if args.examples_csv is not None:
        crop_examples_from_csv(
            args.examples_csv,
            args.image_dir,
            args.output_dir,
            args.row_index,
        )
        return

    if not args.image_dir.is_dir():
        raise FileNotFoundError(f"CropAndWeed image directory not found: {args.image_dir}")
    if not args.bbox_dir.is_dir():
        raise FileNotFoundError(f"CropAndWeed bbox directory not found: {args.bbox_dir}")

    images = index_images(args.image_dir)
    examples, counts = read_stage_annotations(args.bbox_dir, images)
    if not any(counts.values()):
        raise RuntimeError(
            "No stage-specific Sugar beet annotations found. Check the CropAndWeed "
            "image and bbox paths and confirm that bbox labels 8-12 are present."
        )
    save_examples(examples, counts, args.output_dir)


if __name__ == "__main__":
    main()