#!/bin/bash
#SBATCH --job-name=test_tables
#SBATCH --output=test_tables_%j.out
#SBATCH --error=test_tables_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail
cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate

echo "Starting table generation"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

echo "Insects GBIF level accuracy and macro F1"
python -u /home/wzp568/Speciale/src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results/consistency_aware/ca_a0.25_b0.75/raw \
  --level-accuracy-macro-f1 \
  --domain insects

