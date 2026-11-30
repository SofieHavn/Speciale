#!/bin/bash
#SBATCH --job-name=generate_loss_plots
#SBATCH --output=/home/wzp568/logs/generate_loss_plots_%j.out
#SBATCH --error=/home/wzp568/logs/generate_loss_plots_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail
cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate
export MPLBACKEND=Agg

python -u src/modeling/plotting/training_loss.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --domain insects \
  --runs \
    vanilla_single/100_epochs \
    vanilla_single_small/small_100_epochs \
    simple_hierarchical/spicy_100_epochs \
    consistency_aware/ca_a0.25_b0.75/raw \
    consistency_aware/ca_macrof1_a0.25_b0.75/raw
