#!/bin/bash
#SBATCH --job-name=openplant_confusion_v3
#SBATCH --output=openplant_confusion_v3_%j.out
#SBATCH --error=openplant_confusion_v3_%j.err
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

cd /home/gdx888/Speciale

module load python/3.10.18
source .venv/bin/activate

export XDG_CACHE_HOME=/tmp/gdx888_cache
mkdir -p "$XDG_CACHE_HOME"
export MPLBACKEND=Agg

results_root=/home/gdx888/plants/analysis_results

model_name=vanilla_single
run_id=vanilla_100_epochs
dataset_key=gbif_test

analysis_dir="$results_root/$model_name/$run_id"

output_dir="$results_root/plot_results/plants/$model_name/$run_id"

mkdir -p "$output_dir"

python -u src/modeling/plotting/plot_openplant_confusion.py \
  --predictions "$analysis_dir/${dataset_key}_species_all_predictions.csv" \
  --output-dir "$output_dir" \
  --dataset-key "$dataset_key"