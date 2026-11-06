#!/bin/bash
#SBATCH --job-name=plot_results
#SBATCH --output=/home/wzp568/logs/plot_results_%j.out
#SBATCH --error=/home/wzp568/logs/plot_results_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:a100:1


set -euo pipefail

cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate


export XDG_CACHE_HOME=/tmp/wzp568_cache
mkdir -p /tmp/wzp568_cache
export MPLBACKEND=Agg

python -u src/modeling/runners/plot_results_runner.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots \
  --run-ids 100_epochs spicy_100_epochs \
  --domain insects \
  --dataset_key val \
  --gbif_reference_csv /home/wzp568/insects/train_moved.csv \
  --confusion_species "Agrotis segetum"

python -u src/modeling/runners/plot_results_runner.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots \
  --run-ids 100_epochs spicy_100_epochs \
  --domain insects \
  --dataset_key ip102_test \
  --gbif_reference_csv /home/wzp568/insects/train_moved.csv \
  --confusion_species "Agrotis segetum"

python -u src/modeling/runners/plot_results_runner.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots \
  --run-ids 100_epochs spicy_100_epochs \
  --domain insects \
  --dataset_key bjerge_test \
  --gbif_reference_csv /home/wzp568/insects/train_moved.csv \
  --confusion_species "Bombus terrestris"
