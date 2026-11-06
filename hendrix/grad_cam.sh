#!/usr/bin/env bash
#SBATCH --job-name=grad_cam
#SBATCH --output=/home/%u/logs/grad_cam_%j.out
#SBATCH --error=/home/%u/logs/grad_cam_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
set -euo pipefail

usage() {
    echo "Usage: $0 --domain plants|insects --model vanilla|spicy --run-id RUN_ID [--dataset gbif|cnw|ip102|bjerge] [--image-index INDEX] [--output OUTPUT_PATH] SPECIES_NAME" >&2
}

DATASET="gbif"
DOMAIN=""
MODEL_KEY=""
MODEL_NAME=""
RUN_ID=""
SPECIES_NAME=""
OUTPUT_PATH=""
IMAGE_INDEX="0"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --domain)
            if [[ $# -lt 2 ]]; then
                usage
                exit 2
            fi
            DOMAIN="$2"
            shift 2
            ;;
        --model)
            if [[ $# -lt 2 ]]; then
                usage
                exit 2
            fi
            MODEL_KEY="$2"
            shift 2
            ;;
        --run-id)
            if [[ $# -lt 2 ]]; then
                usage
                exit 2
            fi
            RUN_ID="$2"
            shift 2
            ;;
        --dataset)
            if [[ $# -lt 2 ]]; then
                usage
                exit 2
            fi
            DATASET="$2"
            shift 2
            ;;
        --output)
            if [[ $# -lt 2 ]]; then
                usage
                exit 2
            fi
            OUTPUT_PATH="$2"
            shift 2
            ;;
        --image-index)
            if [[ $# -lt 2 ]]; then
                usage
                exit 2
            fi
            IMAGE_INDEX="$2"
            shift 2
            ;;
        --*)
            usage
            exit 2
            ;;
        *)
            if [[ -n "$SPECIES_NAME" ]]; then
                usage
                exit 2
            fi
            SPECIES_NAME="$1"
            shift
            ;;
    esac
done

if [[ -z "$SPECIES_NAME" ]]; then
    usage
    exit 2
fi
if [[ -z "$MODEL_KEY" || -z "$RUN_ID" || -z "$DOMAIN" ]]; then
    usage
    exit 2
fi
case "$DOMAIN" in
    plants)
        HENDRIX_USER="gdx888"
        ;;
    insects)
        HENDRIX_USER="wzp568"
        ;;
    *)
        echo "Unknown domain '$DOMAIN'. Choose plants or insects." >&2
        exit 2
        ;;
esac
case "$MODEL_KEY" in
    vanilla)
        MODEL_NAME="vanilla_single"
        ;;
    spicy)
        MODEL_NAME="simple_hierarchical"
        ;;
    *)
        echo "Unknown model '$MODEL_KEY'. Choose vanilla or spicy." >&2
        exit 2
        ;;
esac

PROJECT_DIR="/home/${HENDRIX_USER}/Speciale"
if [[ "$DOMAIN" == "plants" ]]; then
    VENV_PATH="${PROJECT_DIR}/.venv/bin/activate"
else
    VENV_PATH="/home/${HENDRIX_USER}/.venv/bin/activate"
fi
cd "$PROJECT_DIR"
module load python/3.10.18
source "$VENV_PATH"

GBIF_ROOT="${GBIF_ROOT:-/home/${HENDRIX_USER}/${DOMAIN}}"
CNW_ROOT="${CNW_ROOT:-/home/${HENDRIX_USER}/cnw2}"
CNW_BBOX_ROOT="${CNW_BBOX_ROOT:-/home/${HENDRIX_USER}/cnw/bboxes/Scientific}"
IP102_ROOT="${IP102_ROOT:-/home/${HENDRIX_USER}/ip102}"
BJERGE_ROOT="${BJERGE_ROOT:-/home/${HENDRIX_USER}/bjerge}"
MODEL_ROOT="${GRADCAM_MODEL_ROOT:-/home/${HENDRIX_USER}/${DOMAIN}}"
SPECIES_DIR="${SPECIES_NAME// /_}"
IMAGE_SEARCH_ROOT=""
IMAGE_DIR=""
DATA_ROOT=""
HIERARCHY_PATH=""

case "$DATASET" in
    gbif)
        DATA_ROOT="$GBIF_ROOT"
        IMAGE_DIR="$GBIF_ROOT/split_images/test/$SPECIES_DIR"
        HIERARCHY_PATH="$GBIF_ROOT/occurrences.csv"
        ;;
    cnw)
        DATA_ROOT="/home/gdx888/cnw2"
        IMAGE_DIR="/home/gdx888/cnw2"
        HIERARCHY_PATH="/home/gdx888/Speciale/data/cnw/cnw_hierarchy_label_crop_or_weed.csv"
        CNW_PREPARED_CSV="/home/gdx888/Speciale/data/cnw/prepared_data_cnw.csv"
        ;;
    ip102)
        DATA_ROOT="$IP102_ROOT"
        HIERARCHY_PATH="$IP102_ROOT/IP102_hierarchy_all_matches.csv"
        if [[ ! -f "$HIERARCHY_PATH" ]]; then
            echo "IP102 hierarchy file does not exist: $HIERARCHY_PATH" >&2
            exit 1
        fi
        LABEL_ID="$(awk -F, -v species="$SPECIES_NAME" 'NR > 1 && $3 == species { print $10; exit }' "$HIERARCHY_PATH")"
        if [[ -z "$LABEL_ID" ]]; then
            echo "Species not found in IP102 hierarchy: $SPECIES_NAME" >&2
            exit 1
        fi
        IMAGE_DIR="$IP102_ROOT/test/$LABEL_ID"
        ;;
    bjerge)
        DATA_ROOT="$BJERGE_ROOT"
        IMAGE_SEARCH_ROOT="$BJERGE_ROOT/testNI"
        IMAGE_DIR="$(find "$IMAGE_SEARCH_ROOT" -mindepth 1 -maxdepth 1 -type d \
            -name "* $SPECIES_NAME" -print -quit)"
        HIERARCHY_PATH="$BJERGE_ROOT/bjerge2023_hierarchy_label.csv"
        if [[ -z "$IMAGE_DIR" ]]; then
            echo "No Bjerge test folder found for species: $SPECIES_NAME" >&2
            exit 1
        fi
        ;;
    *)
        echo "Unknown dataset '$DATASET'. Choose gbif, cnw, ip102, or bjerge." >&2
        exit 2
        ;;
esac

if [[ ! -d "$IMAGE_DIR" ]]; then
    echo "Species image directory does not exist: $IMAGE_DIR" >&2
    exit 1
fi

CHECKPOINT_DIR="$MODEL_ROOT/checkpoints/$MODEL_NAME/$RUN_ID"
if [[ -n "${GRADCAM_CHECKPOINT:-}" ]]; then
    CHECKPOINT_PATH="$GRADCAM_CHECKPOINT"
    if [[ ! -f "$CHECKPOINT_PATH" ]]; then
        echo "Checkpoint does not exist: $CHECKPOINT_PATH" >&2
        exit 1
    fi
    printf 'Using explicit checkpoint: %s\n' "$CHECKPOINT_PATH"
else
    BEST_EPOCH=0
    CHECKPOINT_PATH=""
    for candidate in "$CHECKPOINT_DIR"/best_checkpoint_epoch_*.pt; do
        [[ -f "$candidate" ]] || continue
        candidate_epoch="${candidate##*_epoch_}"
        candidate_epoch="${candidate_epoch%.pt}"
        if (( candidate_epoch > BEST_EPOCH )); then
            BEST_EPOCH="$candidate_epoch"
            CHECKPOINT_PATH="$candidate"
        fi
    done

    if [[ -z "$CHECKPOINT_PATH" ]]; then
        echo "No best-epoch checkpoint found in $CHECKPOINT_DIR" >&2
        exit 1
    fi
    printf 'Using early-stopping checkpoint from epoch %s: %s\n' \
        "$BEST_EPOCH" "$CHECKPOINT_PATH"
fi

if [[ ! "$IMAGE_INDEX" =~ ^[0-9]+$ ]]; then
    echo "Image index must be a non-negative integer: $IMAGE_INDEX" >&2
    exit 2
fi
IMAGE_INDEX_NUMBER=$((10#$IMAGE_INDEX))

if [[ -n "$IMAGE_SEARCH_ROOT" ]]; then
    IMAGE_SEARCH_COMMAND=(find "$IMAGE_DIR" -type f)
else
    IMAGE_SEARCH_COMMAND=(find "$IMAGE_DIR" -maxdepth 1 -type f)
fi

# IMAGE_PATHS=()
# while IFS= read -r candidate_path; do
#     IMAGE_PATHS+=("$candidate_path")
# done < <(
#     "${IMAGE_SEARCH_COMMAND[@]}" \
#         \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.webp' \) \
#         -print | LC_ALL=C sort
# )
IMAGE_PATHS=()

if [[ "$DATASET" == "cnw" ]]; then

    mapfile -t IMAGE_PATHS < <(
        python - "$SPECIES_NAME" "$HIERARCHY_PATH" \
            "$CNW_PREPARED_CSV" "$IMAGE_DIR" <<'PY'
import csv
import os
import sys

species_name, hierarchy_path, prepared_path, image_dir = sys.argv[1:]

# Find artens hierarchy ID
with open(hierarchy_path, newline="") as f:
    reader = csv.DictReader(f)
    matches = [
        row for row in reader
        if row["species"].strip().casefold() == species_name.casefold()
    ]

if not matches:
    sys.exit(f"Species not found in hierarchy: {species_name}")

species_id = matches[0]["scientific_label_id"].strip()

# Find billeder med bounding boxes for arten
image_names = set()

with open(prepared_path, newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        if row["hierarchy_id"].strip() == species_id:
            image_names.add(os.path.basename(row["image_path"]))

# Find billederne i CNW-mappen
for name in sorted(image_names):
    path = os.path.join(image_dir, name)

    if os.path.isfile(path):
        print(path)
PY
    )

else

    while IFS= read -r candidate_path; do
        IMAGE_PATHS+=("$candidate_path")
    done < <(
        "${IMAGE_SEARCH_COMMAND[@]}" \
            \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.webp' \) \
            -print | LC_ALL=C sort
    )

fi

if (( IMAGE_INDEX_NUMBER >= ${#IMAGE_PATHS[@]} )); then
    echo "Image index $IMAGE_INDEX_NUMBER is out of range; found ${#IMAGE_PATHS[@]} supported image(s) in $IMAGE_DIR" >&2
    exit 1
fi
IMAGE_PATH="${IMAGE_PATHS[$IMAGE_INDEX_NUMBER]}"
if [[ -z "$IMAGE_PATH" ]]; then
    echo "No supported image files found in: $IMAGE_DIR" >&2
    exit 1
fi
printf 'Selected image %s of %s: %s\n' "$IMAGE_INDEX_NUMBER" "$((${#IMAGE_PATHS[@]} - 1))" "$IMAGE_PATH"

IMAGE_NAME="${IMAGE_PATH##*/}"
if [[ -z "$OUTPUT_PATH" ]]; then
    SPECIES_FILE_NAME="${SPECIES_NAME// /_}"
    OUTPUT_PATH="$MODEL_ROOT/analysis_results/plots/$DOMAIN/$MODEL_NAME/$RUN_ID/$DATASET/${SPECIES_FILE_NAME}_${IMAGE_NAME%.*}_gradcam.png"
fi

python -u "src/modeling/analysis/h_grad_CAM.py" \
    --image "$IMAGE_PATH" \
    --target-species "$SPECIES_NAME" \
    --checkpoint "$CHECKPOINT_PATH" \
    --model "$MODEL_NAME" \
    --dataset "$DATASET" \
    --bbox-dir "$CNW_BBOX_ROOT" \
    --hierarchy "$HIERARCHY_PATH" \
    --model-hierarchy "$MODEL_ROOT/occurrences.csv" \
    --output "$OUTPUT_PATH"