
import argparse
import ctypes
import errno
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd


# ============================================================
# Imports
# ============================================================

sys.path.append(
    str(Path(__file__).resolve().parents[4])
)

from src.config import EXTERNAL_GBIF


# ============================================================
# Configuration
# ============================================================

DOMAIN = "plants"

LOCAL_DATA_DIR = Path(
    "/Users/sofiehavn/Desktop/hendrix/plants"
)
LOCAL_IMAGE_ROOT = LOCAL_DATA_DIR / "test_1000_v2"

HENDRIX_DATA_DIR = Path("/home/gdx888/plants")
HENDRIX_IMAGE_ROOT = (
    HENDRIX_DATA_DIR / "image_full_dataset"
)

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
        help="Move images and generate updated CSVs.",
    )

    return parser.parse_args()


# ============================================================
# Environment paths
# ============================================================

def get_paths(environment):
    if environment == "local":
        return LOCAL_DATA_DIR, LOCAL_IMAGE_ROOT

    return HENDRIX_DATA_DIR, HENDRIX_IMAGE_ROOT


# ============================================================
# Load split CSVs
# ============================================================

def load_manifest(data_dir):
    frames = []

    for split in SPLITS:
        csv_path = data_dir / f"{split}.csv"

        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Missing split CSV: {csv_path}"
            )

        df = pd.read_csv(
            csv_path,
            dtype={"gbifID": "string"},
        )

        required = {"gbifID", "image_path"}
        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing columns in {csv_path}: {missing}"
            )

        if df[["gbifID", "image_path"]].isna().any().any():
            raise ValueError(
                f"Missing gbifID or image_path in {csv_path}"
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


# ============================================================
# Build move plan
# ============================================================

def build_moves(manifest, data_dir, image_root):
    image_root = image_root.resolve()
    destination_root = (
        data_dir / "split_images"
    ).resolve()

    if destination_root == image_root:
        raise ValueError(
            "Destination root cannot equal image root."
        )

    moves = []

    for row in manifest.itertuples(index=False):
        original_path = Path(row.image_path)

        if not original_path.is_absolute():
            raise ValueError(
                f"Expected absolute image path: {original_path}"
            )

        source = Path(os.path.abspath(original_path))

        try:
            relative_path = source.relative_to(image_root)
        except ValueError:
            raise ValueError(
                f"Image outside image root: {source}"
            )

        destination = (
            destination_root
            / row.split
            / relative_path
        )

        moves.append((source, destination))

    destinations = [dst for _, dst in moves]

    if len(destinations) != len(set(destinations)):
        raise ValueError(
            "Multiple images have the same destination."
        )

    return moves


# ============================================================
# Validate move plan
# ============================================================

def preflight(moves):
    pending = []
    completed = []
    missing = []
    errors = []

    for source, destination in moves:
        source_exists = (
            source.exists() or source.is_symlink()
        )
        destination_exists = (
            destination.exists() or destination.is_symlink()
        )

        if source_exists and destination_exists:
            errors.append(
                f"Both paths exist: {source} -> {destination}"
            )

        elif not source_exists and not destination_exists:
            missing.append((source, destination))

        elif source_exists:
            if not source.is_file() or source.is_symlink():
                errors.append(
                    f"Source is not a regular file: {source}"
                )
            else:
                pending.append((source, destination))

        else:
            if (
                not destination.is_file()
                or destination.is_symlink()
            ):
                errors.append(
                    f"Destination is not a regular file: {destination}"
                )
            else:
                completed.append((source, destination))

    if errors:
        preview = "\n".join(errors[:20])
        raise RuntimeError(
            f"{len(errors)} invalid file states:\n{preview}"
        )

    return pending, completed, missing


# ============================================================
# Atomic move without overwrite
# ============================================================

def move_no_replace(source, destination):
    """
    Linux: renameat2(RENAME_NOREPLACE)
    macOS: renamex_np(RENAME_EXCL)

    Prevents overwriting an existing destination.
    Requires source and destination on the same filesystem.
    """

    libc = ctypes.CDLL(None, use_errno=True)

    if sys.platform.startswith("linux"):
        renameat2 = libc.renameat2

        renameat2.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]

        renameat2.restype = ctypes.c_int

        result = renameat2(
            -100,
            os.fsencode(source),
            -100,
            os.fsencode(destination),
            1,
        )

    elif sys.platform == "darwin":
        renamex_np = libc.renamex_np

        renamex_np.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]

        renamex_np.restype = ctypes.c_int

        result = renamex_np(
            os.fsencode(source),
            os.fsencode(destination),
            0x00000004,
        )

    else:
        raise RuntimeError(
            f"Unsupported operating system: {sys.platform}"
        )

    if result != 0:
        error_code = ctypes.get_errno()

        raise OSError(
            error_code,
            os.strerror(error_code),
            str(source),
        )


# ============================================================
# Execute moves
# ============================================================

def execute_moves(pending):
    moved = 0
    missing = []

    for source, destination in pending:

        # The image may have disappeared after preflight.
        if (
            not source.exists()
            and not source.is_symlink()
            and not destination.exists()
            and not destination.is_symlink()
        ):
            missing.append((source, destination))
            continue

        if not source.is_file() or source.is_symlink():
            raise RuntimeError(
                f"Invalid source: {source}"
            )

        if destination.exists() or destination.is_symlink():
            raise FileExistsError(
                f"Destination already exists: {destination}"
            )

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
            move_no_replace(source, destination)

        except OSError as exc:
            if exc.errno == errno.ENOENT:
                # Ignore only a genuinely missing image,
                # not a missing directory or another error.
                if (
                    not source.exists()
                    and not source.is_symlink()
                    and not destination.exists()
                    and not destination.is_symlink()
                    and source.parent.is_dir()
                    and destination.parent.is_dir()
                ):
                    missing.append((source, destination))
                    continue

            if exc.errno == errno.EEXIST:
                raise FileExistsError(
                    f"Destination already exists: {destination}"
                ) from exc

            raise

        moved += 1

        if moved % 1000 == 0:
            print(
                f"Moved {moved:,} images",
                flush=True,
            )

    return moved, missing


# ============================================================
# Atomic CSV writer
# ============================================================

def write_csv_atomic(df, output_path):
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}_",
        suffix=".tmp",
        dir=output_path.parent,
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

        os.replace(temp_name, output_path)

    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


# ============================================================
# Save missing images
# ============================================================

def save_missing_images(data_dir, manifest, moves, missing):
    output_path = data_dir / "missing_images.csv"

    # Match paths to original manifest rows.
    missing_sources = {
        str(source) for source, _ in missing
    }

    rows = []

    for row, (source, destination) in zip(
        manifest.itertuples(index=False),
        moves,
    ):
        if str(source) not in missing_sources:
            continue

        rows.append({
            "split": row.split,
            "gbifID": row.gbifID,
            "source_path": str(source),
            "destination_path": str(destination),
            "reason": "missing_both",
        })

    df = pd.DataFrame(
        rows,
        columns=[
            "split",
            "gbifID",
            "source_path",
            "destination_path",
            "reason",
        ],
    )

    write_csv_atomic(df, output_path)

    print(
        f"Saved {len(df):,} missing images to {output_path}",
        flush=True,
    )


# ============================================================
# Save CSVs with updated image paths
# ============================================================

def save_updated_split_csvs(data_dir, image_root):
    """
    Generate train_moved.csv, val_moved.csv, test_moved.csv.

    Only include images verified at their destination.
    Original split CSVs remain unchanged.
    """

    image_root = image_root.resolve()
    destination_root = (
        data_dir / "split_images"
    ).resolve()

    for split in SPLITS:
        original_csv = data_dir / f"{split}.csv"
        updated_csv = data_dir / f"{split}_moved.csv"

        df = pd.read_csv(
            original_csv,
            dtype={"gbifID": "string"},
        )

        new_paths = []

        for old_path in df["image_path"]:
            original_path = Path(old_path)

            if not original_path.is_absolute():
                raise ValueError(
                    f"Expected absolute path: {original_path}"
                )

            source = Path(os.path.abspath(original_path))

            try:
                relative_path = source.relative_to(image_root)
            except ValueError:
                raise ValueError(
                    f"Image outside image root: {source}"
                )

            destination = (
                destination_root
                / split
                / relative_path
            )

            if (
                destination.is_file()
                and not destination.is_symlink()
            ):
                new_paths.append(str(destination))
            else:
                new_paths.append(None)

        df["image_path"] = new_paths

        # Remove images that could not be moved.
        df = df.dropna(
            subset=["image_path"]
        ).copy()

        write_csv_atomic(df, updated_csv)

        print(
            f"Saved {updated_csv} ({len(df):,} images)",
            flush=True,
        )


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    data_dir, image_root = get_paths(
        args.environment
    )

    print(f"Environment: {args.environment}", flush=True)
    print(f"Data directory: {data_dir}", flush=True)
    print(f"Image root: {image_root}", flush=True)
    print(
        f"Mode: {'EXECUTE' if args.execute else 'DRY RUN'}",
        flush=True,
    )

    if not image_root.is_dir():
        raise FileNotFoundError(
            f"Image root does not exist: {image_root}"
        )

    manifest = load_manifest(data_dir)

    moves = build_moves(
        manifest,
        data_dir,
        image_root,
    )

    pending, completed, missing = preflight(moves)

    print(f"\nTotal images:   {len(moves):,}", flush=True)
    print(f"Already moved:  {len(completed):,}", flush=True)
    print(f"Pending moves:  {len(pending):,}", flush=True)
    print(f"Missing images: {len(missing):,}", flush=True)

    for split in SPLITS:
        count = (manifest["split"] == split).sum()
        print(f"{split}: {count:,}", flush=True)

    if not args.execute:
        print(
            "\nDRY RUN completed. No files moved.",
            flush=True,
        )
        return

    print("\nStarting image moves...", flush=True)

    moved, missing_during_move = execute_moves(pending)

    print(f"\nMoved this run: {moved:,}", flush=True)
    print(
        f"Previously moved: {len(completed):,}",
        flush=True,
    )
    print(
        f"Missing during move: {len(missing_during_move):,}",
        flush=True,
    )

    # Recheck every image after the move.
    remaining, verified, final_missing = preflight(moves)

    if remaining:
        raise RuntimeError(
            f"{len(remaining)} images have not been moved."
        )

    if len(verified) + len(final_missing) != len(moves):
        raise RuntimeError(
            "Final verification failed."
        )

    print(
        f"Verified moved images: {len(verified):,}",
        flush=True,
    )
    print(
        f"Verified missing images: {len(final_missing):,}",
        flush=True,
    )

    save_missing_images(
        data_dir=data_dir,
        manifest=manifest,
        moves=moves,
        missing=final_missing,
    )

    save_updated_split_csvs(
        data_dir=data_dir,
        image_root=image_root,
    )

    print(
        "\nImage move completed.",
        flush=True,
    )


if __name__ == "__main__":
    main()
