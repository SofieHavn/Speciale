#!/bin/bash
#SBATCH --job-name=misclassified
#SBATCH --output=misclassified_%j.out
#SBATCH --error=misclassified_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --cpus-per-task=2


set -euo pipefail

cd /home/gdx888/Speciale
module load python/3.10.18

source .venv/bin/activate

analysis_dir=/home/gdx888/plants/analysis_results/consistency_aware/ca_a0.5_b0.5/ensemble
required_analysis_files=(
  gbif_test_species_all_predictions.csv
  gbif_test_species_misclassifications.csv
  gbif_test_species_correct_examples.csv
  gbif_test_species_hard_classes.csv
  gbif_test_species_performance.csv
)
analysis_complete=true
for filename in "${required_analysis_files[@]}"; do
  if [[ ! -f "$analysis_dir/$filename" ]]; then
    analysis_complete=false
    break
  fi
done

if [[ "$analysis_complete" == true ]]; then
  echo "Found existing GBIF test analysis CSVs; skipping model analysis."
else
  echo "GBIF test analysis CSVs are missing; running analysis with the existing checkpoint."
  python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain plants \
    --run-id ca_a0.5_b0.5 \
    --skip-training \
    --test \
    --analyze
fi

python -u src/modeling/runners/plot_results_runner.py \
  --results_dir /home/gdx888/plants/analysis_results \
  --run-id ca_a0.5_b0.5 \
  --domain plants \
  --dataset_key gbif_test \
  --disable-test-time-ensemble False