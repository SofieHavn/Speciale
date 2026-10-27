#!/bin/bash
#SBATCH --job-name=plot_results
#SBATCH --output=/home/gdx888/logs/plot_results_%j.out
#SBATCH --error=/home/gdx888/logs/plot_results_%j.err
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

cd /home/gdx888/Speciale

module load python/3.10.18
source /home/gdx888/.venv/bin/activate

export MPLBACKEND=Agg

python -u src/modeling/runners/plot_results_runner.py \
  --results_dir /home/gdx888/plants/analysis_results \
  --domain plants
