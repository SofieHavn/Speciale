#!/bin/bash
#SBATCH --job-name=generate_ca_mode_table
#SBATCH --output=/home/wzp568/logs/generate_ca_mode_table_%j.out
#SBATCH --error=/home/wzp568/logs/generate_ca_mode_table_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail
cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate

# Change --dataset and --save_name to compare and save another dataset.
python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --save_name val_ca_prediction_mode_comparison \
  --domain insects \
  --dataset val \
  --ca-mode-comparison-run-id ca_100_epochs
