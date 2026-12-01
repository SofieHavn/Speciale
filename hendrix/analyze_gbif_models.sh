#!/bin/bash
#SBATCH --job-name=gbif_model_analysis
#SBATCH --output=gbif_model_analysis_%j.out
#SBATCH --error=gbif_model_analysis_%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:titanrtx:1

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

analyze_if_missing() {
  local model_type="$1"
  local model_name="$2"
  local run_id="$3"
  local analysis_dir="$results_root/$model_name/$run_id"
  local filename
  local analysis_complete=true

  if [[ "$model_type" == ca ]]; then
    analysis_dir="$analysis_dir/ensemble"
  fi

  for filename in "${required_files[@]}"; do
    if [[ ! -f "$analysis_dir/$filename" ]]; then
      analysis_complete=false
      break
    fi
  done

  if [[ "$analysis_complete" == true ]]; then
    echo "Analysis exists; skipping $model_name/$run_id."
    return
  fi

  echo "Analysis missing; evaluating checkpoint $model_name/$run_id on GBIF test."
  if [[ "$model_type" == ca ]]; then
    python -u src/modeling/runners/ca_runner.py \
      --environment hendrix \
      --domain plants \
      --num_workers 4 \
      --run-id "$run_id" \
      --skip-training \
      --test \
      --analyze
  else
    python -u src/modeling/runners/vanilla_single_runner.py \
      --environment hendrix \
      --domain plants \
      --model "$model_type" \
      --num_workers 4 \
      --run-id "$run_id" \
      --skip-training \
      --test \
      --analyze
  fi
}

analyze_if_missing ca consistency_aware ca_a0.5_b0.5
analyze_if_missing vanilla vanilla_single vanilla_100_epochs
analyze_if_missing spicy simple_hierarchical spicy_100_epochs
analyze_if_missing ca consistency_aware ca_a0.25_b0.75
analyze_if_missing ca consistency_aware ca_macrof1_a0.25_b0.75
