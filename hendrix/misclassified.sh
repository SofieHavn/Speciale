#!/bin/bash
#SBATCH --job-name=cnw_misclassified
#SBATCH --output=cnw_misclassified_%j.out
#SBATCH --error=cnw_misclassified_%j.err
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

cd /home/gdx888/Speciale
module load python/3.10.18
source .venv/bin/activate

export XDG_CACHE_HOME=/tmp/gdx888_cache
mkdir -p /tmp/gdx888_cache
export MPLBACKEND=Agg

results_root=/home/gdx888/plants/analysis_results
model_name=vanilla_single
run_id=vanilla_100_epochs
analysis_dir="$results_root/$model_name/$run_id"
dataset_key=gbif_test

required_files=(
  "${dataset_key}_species_all_predictions.csv"
  "${dataset_key}_species_misclassifications.csv"
  "${dataset_key}_species_correct_examples.csv"
  "${dataset_key}_species_hard_classes.csv"
  "${dataset_key}_species_performance.csv"
)

missing_analysis=false
for filename in "${required_files[@]}"; do
  if [[ ! -f "$analysis_dir/$filename" ]]; then
    echo "Missing: $analysis_dir/$filename" >&2
    missing_analysis=true
  fi
done

if [[ "$missing_analysis" == true ]]; then
  echo "Run model analysis first; this CPU-only example does not run GPU inference." >&2
  exit 1
fi

python -u src/modeling/runners/plot_results_runner.py \
  --results_dir "$results_root" \
  --run-id "$run_id" \
  --domain plants \
  --dataset_key "$dataset_key"