#!/bin/bash
#SBATCH --job-name=gbif_split
#SBATCH --output=split_%j.out
#SBATCH --error=split_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

# Project directory
cd /home/gdx888/Speciale

# Load Python
module load python/3.10.18

# Activate virtual environment
source .venv/bin/activate

# Job information
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Python: $(which python)"
python --version

# Check that preparation has completed
if [ ! -s /home/gdx888/plants/prepared_data.csv ]; then
    echo "ERROR: prepared_data.csv is missing or empty."
    exit 1
fi

# Run stratified train/val/test split
python -u src/dataset_creation/scripts/data_processing/data_split.py \
    --environment hendrix

echo "Data split completed."
