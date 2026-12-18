#!/bin/bash
#SBATCH --job-name=macro_f1_test_tables
#SBATCH --output=macro_f1_test_tables_%j.out
#SBATCH --error=macro_f1_test_tables_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail
cd /home/gdx888/Speciale

module load python/3.10.18
source .venv/bin/activate

echo "Starting table generation"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

echo "Insects GBIF level accuracy and macro F1"
python -u /home/gdx888/Speciale/src/modeling/plotting/tables.py \
  --results_dir /home/gdx888/plants/analysis_results/consistency_aware/ca_a0.25_b0.75/raw \
  --level-accuracy-macro-f1 \
  --domain plants