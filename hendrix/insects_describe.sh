#!/bin/bash
#SBATCH --job-name=describe
#SBATCH --output=/home/wzp568/logs/describe_%j.out
#SBATCH --error=/home/wzp568/logs/describe_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail
cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate

echo "Starting Bjerge description"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

python -u src/dataset_creation/scripts/data_description/bjerge_description.py --environment hendrix

echo "\n Filtered"
python -u src/dataset_creation/scripts/data_description/bjerge_description.py --environment hendrix --filter-unseen


echo "Bjerge description completed"

echo "Starting IP102 description"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

python -u src/dataset_creation/scripts/data_description/ip102_description.py --environment hendrix

echo "\n Filtered"
python -u src/dataset_creation/scripts/data_description/ip102_description.py --environment hendrix --filter-unseen

echo "IP102 description completed"


echo "Starting GBIF description"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

python -u src/dataset_creation/scripts/data_description/gbif_describer.py --environment hendrix --domain insects

echo "GBIF description completed"