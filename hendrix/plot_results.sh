#!/bin/bash
#SBATCH --job-name=plot_results
#SBATCH --output=plot_results_%j.out
#SBATCH --error=plot_results_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:a100:1


set -euo pipefail

cd /home/gdx888/Speciale

module load python/3.10.18
source .venv/bin/activate


export XDG_CACHE_HOME=/tmp/gdx888_cache
mkdir -p /tmp/gdx888_cache
export MPLBACKEND=Agg

python -u src/modeling/runners/plot_results_runner.py \
  --results_dir /home/gdx888/plants/analysis_results \
  --output_dir /home/gdx888/plants/analysis_results/plots \
  --run-ids vanilla_100_epochs spicy_100_epochs \
  --domain plants \
  --dataset_key val \
  --gbif_reference_csv /home/gdx888/plants/train_moved.csv

python -u src/modeling/runners/plot_results_runner.py \
  --results_dir /home/gdx888/plants/analysis_results \
  --output_dir /home/gdx888/plants/analysis_results/plots \
  --run-ids vanilla_100_epochs spicy_100_epochs \
  --domain plants \
  --dataset_key cnw_test \
  --gbif_reference_csv /home/gdx888/plants/train_moved.csv

