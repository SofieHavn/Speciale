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

IMAGE_PATH="$1"
IMAGE_NAME="${IMAGE_PATH##*/}"
OUTPUT_PATH="/home/wzp568/insects/analysis_results/${IMAGE_NAME%.*}_gradcam.png"
if [[ $# -eq 2 ]]; then
    OUTPUT_PATH="$2"
fi

python -u "src/modeling/analysis/h_grad_CAM.py" \
    --image "$IMAGE_PATH" \
    --output "$OUTPUT_PATH"