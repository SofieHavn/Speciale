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

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 SPECIES_NAME [OUTPUT_PATH]" >&2
    exit 2
fi

SPECIES_NAME="$1"
SPECIES_DIR="${SPECIES_NAME// /_}"
IMAGE_DIR="/home/wzp568/insects/split_images/val/${SPECIES_DIR}"
if [[ ! -d "$IMAGE_DIR" ]]; then
    echo "Species image directory does not exist: $IMAGE_DIR" >&2
    exit 1
fi

IMAGE_PATH="$(find "$IMAGE_DIR" -maxdepth 1 -type f \
    \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.webp' \) \
    -print | shuf -n 1)"
if [[ -z "$IMAGE_PATH" ]]; then
    echo "No supported image files found in: $IMAGE_DIR" >&2
    exit 1
fi

IMAGE_NAME="${IMAGE_PATH##*/}"
OUTPUT_PATH="/home/wzp568/insects/analysis_results/${IMAGE_NAME%.*}_gradcam.png"
if [[ $# -eq 2 ]]; then
    OUTPUT_PATH="$2"
fi

python -u "src/modeling/analysis/h_grad_CAM.py" \
    --image "$IMAGE_PATH" \
    --target-species "$SPECIES_NAME" \
    --output "$OUTPUT_PATH"