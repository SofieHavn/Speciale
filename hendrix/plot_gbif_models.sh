#!/bin/bash
#SBATCH --job-name=gbif_model_plots
#SBATCH --output=gbif_model_plots_%j.out
#SBATCH --error=gbif_model_plots_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G

set -euo pipefail

cd /home/gdx888/Speciale
module load python/3.10.18
source .venv/bin/activate

results_root=/home/gdx888/plants/analysis_results
required_files=(
  gbif_test_species_all_predictions.csv
  gbif_test_species_misclassifications.csv
  gbif_test_species_correct_examples.csv
  gbif_test_species_hard_classes.csv
  gbif_test_species_performance.csv
)
model_runs=(
  consistency_aware/ca_a0.5_b0.5/ensemble
  vanilla_single/vanilla_100_epochs
  simple_hierarchical/spicy_100_epochs
)

for model_run in "${model_runs[@]}"; do
  for filename in "${required_files[@]}"; do
    csv_path="$results_root/$model_run/$filename"
    if [[ ! -f "$csv_path" ]]; then
      echo "Missing analysis CSV: $csv_path" >&2
      echo "Submit hendrix/analyze_gbif_models.sh to generate missing GBIF test analysis." >&2
      exit 1
    fi
  done
done

python -u src/modeling/runners/plot_results_runner.py \
  --results_dir "$results_root" \
  --run-id ca_a0.5_b0.5 vanilla_100_epochs spicy_100_epochs \
  --domain plants \
  --dataset_key gbif_test \
  --disable-test-time-ensemble False