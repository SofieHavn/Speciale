#!/usr/bin/env bash
#SBATCH --job-name=grad_cam
#SBATCH --output=/home/wzp568/logs/grad_cam_%j.out
#SBATCH --error=/home/wzp568/logs/grad_cam_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
set -euo pipefail

cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate

usage() {
    echo "Usage: $0 [--dataset gbif|cnw|ip102|bjerge] [--output OUTPUT_PATH] SPECIES_NAME" >&2
}

DATASET="gbif"
SPECIES_NAME=""
OUTPUT_PATH=""
while [[ $# -gt 0 ]]; do
    case "$1" in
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

GBIF_ROOT="${GBIF_ROOT:-/home/wzp568/insects}"
CNW_ROOT="${CNW_ROOT:-/home/wzp568/cnw}"
IP102_ROOT="${IP102_ROOT:-/home/wzp568/ip102}"
BJERGE_ROOT="${BJERGE_ROOT:-/home/wzp568/bjerge}"
MODEL_ROOT="${GRADCAM_MODEL_ROOT:-/home/wzp568/insects}"
SPECIES_DIR="${SPECIES_NAME// /_}"
IMAGE_SEARCH_ROOT=""
IMAGE_DIR=""
DATA_ROOT=""
HIERARCHY_PATH=""

case "$DATASET" in
    gbif)
        DATA_ROOT="$GBIF_ROOT"
        IMAGE_DIR="$GBIF_ROOT/split_images/val/$SPECIES_DIR"
        HIERARCHY_PATH="$GBIF_ROOT/occurrences.csv"
        ;;
    cnw)
        DATA_ROOT="$CNW_ROOT"
        IMAGE_DIR="${CNW_IMAGE_ROOT:-$CNW_ROOT/split_images/val}/$SPECIES_DIR"
        HIERARCHY_PATH="$CNW_ROOT/cnw_hierarchy_label.csv"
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

CHECKPOINT_PATH="${GRADCAM_CHECKPOINT:-$MODEL_ROOT/checkpoints/vanilla_single/checkpoint_epoch_25.pt}"
if [[ ! -f "$CHECKPOINT_PATH" ]]; then
    echo "Checkpoint does not exist: $CHECKPOINT_PATH" >&2
    exit 1
fi

if [[ -n "$IMAGE_SEARCH_ROOT" ]]; then
    IMAGE_PATH="$(find "$IMAGE_DIR" -type f \
        \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.webp' \) \
        -print | shuf -n 1)"
else
    IMAGE_PATH="$(find "$IMAGE_DIR" -maxdepth 1 -type f \
        \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.webp' \) \
        -print | shuf -n 1)"
fi
if [[ -z "$IMAGE_PATH" ]]; then
    echo "No supported image files found in: $IMAGE_DIR" >&2
    exit 1
fi

IMAGE_NAME="${IMAGE_PATH##*/}"
if [[ -z "$OUTPUT_PATH" ]]; then
    OUTPUT_PATH="$MODEL_ROOT/analysis_results/${IMAGE_NAME%.*}_gradcam.png"
fi

python -u "src/modeling/analysis/h_grad_CAM.py" \
    --image "$IMAGE_PATH" \
    --target-species "$SPECIES_NAME" \
    --checkpoint "$CHECKPOINT_PATH" \
    --hierarchy "$HIERARCHY_PATH" \
    --model-hierarchy "$MODEL_ROOT/occurrences.csv" \
    --output "$OUTPUT_PATH"