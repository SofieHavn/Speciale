
#!/bin/bash
#SBATCH --job-name=describe_cnw
#SBATCH --output=logs/describe_cnw_%j.out
#SBATCH --error=logs/describe_cnw_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

# Run from project root
cd "$SLURM_SUBMIT_DIR"

# Activate environment
source .venv/bin/activate

echo "Starting CropAndWeed description"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

python -u cnw_description.py

echo "CropAndWeed description completed"
