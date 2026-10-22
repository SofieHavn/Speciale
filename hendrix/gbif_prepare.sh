#!/bin/bash
#SBATCH --job-name=gbif_prepare
#SBATCH --output=/home/wzp568/logs/gbif_prepare_%j.out
#SBATCH --error=/home/wzp568/logs/gbif_prepare_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

# Go to project directory
cd /home/wzp568/Speciale

# Load Python
module load python/3.10.18

# Activate virtual environment
source /home/wzp568/.venv/bin/activate

# Print job information
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Python: $(which python)"
python --version

# Run GBIF preparation
python -u src/dataset_creation/scripts/data_processing/gbif_prepare.py \
    --environment hendrix

echo "GBIF preparation completed."
