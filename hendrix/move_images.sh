#!/bin/bash
#SBATCH --job-name=gbif_move
#SBATCH --output=/home/wzp568/logs/move_%j.out
#SBATCH --error=/home/wzp568/logs/move_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate

echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Python: $(which python)"
python --version

# Check that split files exist
for split in train val test; do
    if [ ! -s "/home/wzp568/insects/${split}.csv" ]; then
        echo "ERROR: ${split}.csv is missing or empty."
        exit 1
    fi
done

echo "Starting image move..."

python -u src/dataset_creation/scripts/data_processing/move_images.py \
    --environment hendrix \
    --execute

echo "Image move completed."