
import argparse
import os
import tempfile
from pathlib import Path
import sys 
sys.path.append(str(Path(__file__).resolve().parents[3]))

from config import EXTERNAL_GBIF, HENDRIX_USERS

import pandas as pd


# ============================================================
# Configuration
# ============================================================

LOCAL_DATA_DIR = Path(
    "/Users/sofiehavn/Desktop/hendrix/plants"
)
LOCAL_IMAGE_ROOT = LOCAL_DATA_DIR / "test_1000_v2"


SPLITS = ("train", "val", "test")


# ============================================================
# Arguments
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Safely move GBIF images into train/val/test."
    )

    parser.add_argument(
        "--environment",
        choices=["local", "hendrix"],
        required=True,
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Perform moves and write output CSVs.",
    )

    parser.add_argument(
        "--undo",
        action="store_true",
        help="Restore images listed in *_moved.csv to the original image root.",
    )

    parser.add_argument(
        "--domain",
        choices=["plants", "insects"],
        required=True,
        help="Select dataset domain.",
    )

    return parser.parse_args()


# ============================================================
# Environment paths
# ============================================================

def get_paths(environment, domain):
    if environment == "local":
        return LOCAL_DATA_DIR, LOCAL_IMAGE_ROOT

    else:         
        HENDRIX_DATA_DIR = Path("/home") / HENDRIX_USERS[domain] / domain
        HENDRIX_IMAGE_ROOT = (
             HENDRIX_DATA_DIR / "image_full_dataset"
            )


    return HENDRIX_DATA_DIR, HENDRIX_IMAGE_ROOT


# ============================================================
# Load split CSVs
# ============================================================

def load_manifest(data_dir):
    frames = []

    for split in SPLITS:
        path = data_dir / f"{split}.csv"

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing split CSV: {path}"
            )

        df = pd.read_csv(
            path,
            dtype={"gbifID": "string"},
        )

        required = {"gbifID", "image_path"}

        if not required.issubset(df.columns):
            raise ValueError(
                f"Missing columns in {path}: "
                f"{required - set(df.columns)}"
            )

        if df[["gbifID", "image_path"]].isna().any().any():
            raise ValueError(
                f"Missing gbifID or image_path in {path}"
            )

        df = df.copy()
        df["split"] = split
        frames.append(df)

    manifest = pd.concat(
        frames,
        ignore_index=True,
    )

    if manifest["gbifID"].duplicated().any():
        raise ValueError(
            "Duplicate gbifID across train/val/test."
        )

    if manifest["image_path"].duplicated().any():
        raise ValueError(
            "Same image_path assigned multiple times."
        )

    return manifest


def load_moved_manifest(data_dir):
    frames = []

    for split in SPLITS:
        path = data_dir / f"{split}_moved.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing moved CSV: {path}")

        df = pd.read_csv(path, dtype={"gbifID": "string"})
        if "image_path" not in df:
            raise ValueError(f"Missing image_path column in {path}")

        df = df.copy()
        df["split"] = split
        frames.append(df)

    manifest = pd.concat(frames, ignore_index=True)
    if manifest["image_path"].isna().any():
        raise ValueError("Missing image_path in moved CSVs.")
    if manifest["image_path"].duplicated().any():
        raise ValueError("Duplicate image_path across moved CSVs.")

    return manifest


# ============================================================
# Build move plan
# ============================================================

def build_moves(manifest, data_dir, image_root):
    root = image_root.resolve()

    destination_root = (
        data_dir / "split_images"
    ).resolve()

    if (
        root == destination_root
        or root in destination_root.parents
        or destination_root in root.parents
    ):
        raise ValueError(
            "Source and destination roots must not overlap."
        )

    moves = []

    for row in manifest.itertuples(index=False):
        original = Path(row.image_path)

        if not original.is_absolute():
            raise ValueError(
                f"Expected absolute image path: {original}"
            )

        source = Path(os.path.abspath(original))

        try:
            relative = source.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"Image outside image root: {source}"
            ) from exc

        destination = (
            destination_root
            / row.split
            / relative
        )

        moves.append((source, destination))

    if len({dst for _, dst in moves}) != len(moves):
        raise ValueError(
            "Multiple images have the same destination."
        )

    return moves


def build_reverse_moves(manifest, data_dir, image_root):
    image_root = image_root.resolve()
    split_root = (data_dir / "split_images").resolve()
    moves = []

    for row in manifest.itertuples(index=False):
        current_path = Path(row.image_path).resolve()
        split_directory = (split_root / row.split).resolve()

        try:
            relative = current_path.relative_to(split_directory)
            original_path = image_root / relative
        except ValueError:
            try:
                relative = current_path.relative_to(image_root)
            except ValueError as exc:
                raise ValueError(
                    f"Image path is outside both split and original roots: "
                    f"{current_path}"
                ) from exc
            original_path = current_path
            current_path = split_directory / relative

        moves.append((current_path, original_path))

    if len({destination for _, destination in moves}) != len(moves):
        raise ValueError("Multiple images resolve to the same original path.")

    return moves


# ============================================================
# File state helpers
# ============================================================

def path_present(path):
    return path.exists() or path.is_symlink()


def regular_file(path):
    return path.is_file() and not path.is_symlink()


def same_file(source, destination):
    source_stat = source.stat()
    destination_stat = destination.stat()

    return (
        source_stat.st_dev,
        source_stat.st_ino,
    ) == (
        destination_stat.st_dev,
        destination_stat.st_ino,
    )


def classify(source, destination):
    source_present = path_present(source)
    destination_present = path_present(destination)

    if source_present and not regular_file(source):
        raise RuntimeError(
            f"Source is not a regular file: {source}"
        )

    if destination_present and not regular_file(destination):
        raise RuntimeError(
            f"Destination is not a regular file: {destination}"
        )

    if source_present and destination_present:
        if same_file(source, destination):
            # Interrupted between hardlink and unlink.
            return "linked"

        raise RuntimeError(
            "Both paths exist with different files: "
            f"{source} -> {destination}"
        )

    if destination_present:
        return "completed"

    if source_present:
        return "pending"

    return "missing"


# ============================================================
# Scan all moves
# ============================================================

def scan(moves):
    states = {
        "pending": [],
        "completed": [],
        "linked": [],
        "missing": [],
    }

    for source, destination in moves:
        state = classify(source, destination)
        states[state].append((source, destination))

    return states


# ============================================================
# Move one image safely
# ============================================================

def move_one(source, destination):
    """
    Use hardlink + unlink instead of renameat2.

    This avoids overwriting existing destinations and
    supports recovery after interrupted moves.

    Requires hardlink support on the filesystem.
    """

    state = classify(source, destination)

    if state == "completed":
        return "completed"

    if state == "missing":
        return "missing"

    if state == "linked":
        # Both paths point to the same inode.
        # Safe to remove the old source name.
        os.unlink(source)
        return "recovered"

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if (
        source.stat().st_dev
        != destination.parent.stat().st_dev
    ):
        raise RuntimeError(
            f"Cross-filesystem move refused: {source}"
        )

    try:
        # Creates destination without overwriting it.
        os.link(source, destination)

    except FileExistsError:
        state = classify(source, destination)

        if state == "linked":
            os.unlink(source)
            return "recovered"

        if state == "completed":
            return "completed"

        raise

    except FileNotFoundError:
        # Skip only if the image is genuinely absent
        # from both source and destination.
        if (
            not path_present(source)
            and not path_present(destination)
            and source.parent.is_dir()
            and destination.parent.is_dir()
        ):
            return "missing"

        raise

    # If interrupted here, both paths point to
    # the same inode. A rerun can recover safely.
    os.unlink(source)

    return "moved"


# ============================================================
# Atomic CSV writer
# ============================================================

def write_csv_atomic(df, path):
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.stem}_",
        suffix=".tmp",
        dir=path.parent,
    )

    try:
        with os.fdopen(
            fd,
            "w",
            encoding="utf-8",
            newline="",
        ) as file:
            df.to_csv(file, index=False)
            file.flush()
            os.fsync(file.fileno())

        os.replace(temp_name, path)

    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


# ============================================================
# Save updated CSVs and missing images
# ============================================================

def save_outputs(manifest, moves, states, data_dir):
    missing_sources = {
        source for source, _ in states["missing"]
    }

    missing_rows = []

    verified_rows = {
        split: [] for split in SPLITS
    }

    for row, (source, destination) in zip(
        manifest.to_dict("records"),
        moves,
    ):
        if source in missing_sources:
            missing_rows.append({
                "split": row["split"],
                "gbifID": row["gbifID"],
                "source_path": str(source),
                "destination_path": str(destination),
                "reason": "missing_both",
            })

        else:
            updated = {
                key: value
                for key, value in row.items()
                if key != "split"
            }

            updated["image_path"] = str(destination)

            verified_rows[row["split"]].append(
                updated
            )

    # Save missing images.
    missing_df = pd.DataFrame(
        missing_rows,
        columns=[
            "split",
            "gbifID",
            "source_path",
            "destination_path",
            "reason",
        ],
    )

    write_csv_atomic(
        missing_df,
        data_dir / "missing_images.csv",
    )

    print(
        f"Saved missing_images.csv "
        f"({len(missing_df):,} images)",
        flush=True,
    )

    # Save updated split CSVs.
    for split in SPLITS:
        columns = [
            column
            for column in manifest.columns
            if column != "split"
        ]

        df = pd.DataFrame(
            verified_rows[split],
            columns=columns,
        )

        path = data_dir / f"{split}_moved.csv"

        write_csv_atomic(df, path)

        print(
            f"Saved {path} ({len(df):,} images)",
            flush=True,
        )


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    data_dir, image_root = get_paths(
        args.environment, args.domain
    )

    print(
        f"Environment: {args.environment}",
        flush=True,
    )
    print(
        f"Data directory: {data_dir}",
        flush=True,
    )
    print(
        f"Image root: {image_root}",
        flush=True,
    )
    print(
        f"Mode: {'EXECUTE' if args.execute else 'DRY RUN'}",
        flush=True,
    )

    if not image_root.is_dir():
        raise FileNotFoundError(
            f"Image root does not exist: {image_root}"
        )

    if args.undo:
        manifest = load_moved_manifest(data_dir)
        moves = build_reverse_moves(manifest, data_dir, image_root)
    else:
        manifest = load_manifest(data_dir)
        moves = build_moves(manifest, data_dir, image_root)

    states = scan(moves)

    print(
        f"\nTotal images: {len(moves):,}",
        flush=True,
    )
    print(
        f"Already in destination: {len(states['completed']):,}",
        flush=True,
    )
    print(
        f"Pending operations: {len(states['pending']):,}",
        flush=True,
    )
    print(
        "Interrupted moves to recover: "
        f"{len(states['linked']):,}",
        flush=True,
    )
    print(
        f"Missing images: {len(states['missing']):,}",
        flush=True,
    )

    for split in SPLITS:
        count = (manifest["split"] == split).sum()

        print(
            f"{split}: {count:,}",
            flush=True,
        )

    # Dry-run: no changes to files.
    if not args.execute:
        print(
            "\nDRY RUN completed. No files moved.",
            flush=True,
        )
        return

    counts = {
        "moved": 0,
        "recovered": 0,
        "completed": 0,
        "missing": 0,
    }

    work = (
        states["pending"]
        + states["linked"]
    )

    for index, (source, destination) in enumerate(
        work,
        start=1,
    ):
        result = move_one(
            source,
            destination,
        )

        counts[result] += 1

        if index % 1000 == 0:
            print(
                f"Processed {index:,} moves | "
                f"newly moved: {counts['moved']:,}",
                flush=True,
            )

    print(
        f"\nMoved this run: {counts['moved']:,}",
        flush=True,
    )
    print(
        "Recovered interrupted moves: "
        f"{counts['recovered']:,}",
        flush=True,
    )

    # Verify all images after moving.
    final_states = scan(moves)

    if (
        final_states["pending"]
        or final_states["linked"]
    ):
        raise RuntimeError(
            "Some images still need moving; rerun the job."
        )

    if (
        len(final_states["completed"])
        + len(final_states["missing"])
        != len(moves)
    ):
        raise RuntimeError(
            "Final verification failed."
        )

    print(
        "Verified moved images: "
        f"{len(final_states['completed']):,}",
        flush=True,
    )
    print(
        "Verified missing images: "
        f"{len(final_states['missing']):,}",
        flush=True,
    )

    if args.undo:
        print(
            "Restored images to the original image root. "
            "Moved CSV manifests were left unchanged.",
            flush=True,
        )
    else:
        save_outputs(
            manifest,
            moves,
            final_states,
            data_dir,
        )

    print(
        "\nImage move completed.",
        flush=True,
    )


if __name__ == "__main__":
    main()
