#!/bin/bash
#SBATCH --job-name=temp_distribution
#SBATCH --output=temp_distribution_%j.out
#SBATCH --error=temp_distribution_%j.err
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:titanrtx:1

set -euo pipefail

cd /home/gdx888/Speciale
module load python/3.10.18
source .venv/bin/activate

python src/modeling/runners/ca_runner.py \
  --environment hendrix \
  --domain plants \
  --run-id ca_a0.25_b0.75 \
  --skip-training \
  --test \
  --analyze

# # Generate the GBIF test-set distribution plot from the saved analysis CSV.
# python src/modeling/runners/plot_results_runner.py \
#   --results_dir /home/gdx888/plants/analysis_results \
#   --run-id ca_a0.5_b0.5 \
#   --domain plants \
#   --dataset_key gbif_test \
#   --disable-test-time-ensemble False