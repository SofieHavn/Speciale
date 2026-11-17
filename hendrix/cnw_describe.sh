#!/bin/bash
#SBATCH --job-name=describe_cnw
#SBATCH --output=describe_cnw_%j.out
#SBATCH --error=describe_cnw_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail
cd /home/gdx888/Speciale

module load python/3.10.18
source .venv/bin/activate

echo "Starting CropAndWeed description"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

python -u src/dataset_creation/scripts/data_description/cnw_description.py --environment hendrix

echo "Filtered"
python -u src/dataset_creation/scripts/data_description/cnw_description.py --environment hendrix --filter-unseen

echo "CropAndWeed description completed"


echo "Starting GBIF description"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

python -u src/dataset_creation/scripts/data_description/gbif_describer.py --environment hendrix --domain plants

echo "GBIF description completed"


