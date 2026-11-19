#!/bin/bash
#SBATCH --job-name=representative_images
#SBATCH --output=/home/wzp568/logs/representative_images_%j.out
#SBATCH --error=/home/wzp568/logs/representative_images_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G

set -euo pipefail

cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate

export MPLBACKEND=Agg
export XDG_CACHE_HOME=/tmp/wzp568_cache
mkdir -p "$XDG_CACHE_HOME"

# datasets=(
#     "bjerge insects"
#     "ip102 insects"
#     "gbif insects"
# )

datasets=(
    "cnw plants"
    "gbif plants"
)

for dataset_config in "${datasets[@]}"; do
    read -r dataset domain <<< "$dataset_config"
    echo "Generating representative figure for ${dataset} (${domain})"
    python -u src/dataset_creation/scripts/data_description/representative_images.py \
        --dataset "$dataset" \
        --domain "$domain" \
        --seed 42
done
