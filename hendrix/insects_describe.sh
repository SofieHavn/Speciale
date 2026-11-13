#!/bin/bash
#SBATCH --job-name=describe
#SBATCH --output=/home/wzp568/logs/describe_%j.out
#SBATCH --error=/home/wzp568/logs/describe_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail
cd /home/wzp568/Speciale

# Run from project root
cd "$SLURM_SUBMIT_DIR"
module load python/3.10.18
source /home/wzp568/.venv/bin/activate

echo "Starting GBIF description"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

python -u src/dataset_creation/scripts/data_description/gbif_describer.py --environment hendrix

echo "GBIF description completed"

echo "Starting Bjerge description"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

python -u src/dataset_creation/scripts/data_description/bjerge_description.py --environment hendrix

echo "Bjerge description completed"

echo "Starting IP102 description"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

python -u src/dataset_creation/scripts/data_description/ip102_description.py --environment hendrix

echo "IP102 description completed"

