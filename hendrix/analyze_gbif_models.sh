#!/bin/bash
#SBATCH --job-name=gbif_model_analysis
#SBATCH --output=/home/wzp568/logs/gbif_model_analysis_%j.out
#SBATCH --error=/home/wzp568/logs/gbif_model_analysis_%j.err
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:titanrtx:1

set -euo pipefail

cd /home/wzp568/Speciale
module load python/3.10.18
source /home/wzp568/.venv/bin/activate

results_root=/home/wzp568/insects/analysis_results
required_files=(
  gbif_test_species_all_predictions.csv
  gbif_test_species_misclassifications.csv
  gbif_test_species_correct_examples.csv
  gbif_test_species_hard_classes.csv
  gbif_test_species_performance.csv
  ip102_pad_test_genus_all_predictions.csv
)

analyze_if_missing() {
  local model_type="$1"
  local model_name="$2"
  local run_id="$3"
  local prediction_mode="${4:-ensemble}"
  local analysis_dir="$results_root/$model_name/$run_id"
  local analysis_label="$model_name/$run_id"
  local filename
  local analysis_complete=true

  if [[ "$model_type" == ca ]]; then
    case "$prediction_mode" in
      raw|ensemble) ;;
      *)
        echo "Invalid CA prediction mode '$prediction_mode'; use raw or ensemble." >&2
        return 2
        ;;
    esac
    analysis_dir="$analysis_dir/$prediction_mode"
    analysis_label="$analysis_label ($prediction_mode)"
  fi

  for filename in "${required_files[@]}"; do
    if [[ ! -f "$analysis_dir/$filename" ]]; then
      analysis_complete=false
      break
    fi
  done

  if [[ "$analysis_complete" == true ]]; then
    echo "Analysis exists; skipping $analysis_label."
    return
  fi

  echo "Analysis missing; evaluating checkpoint $analysis_label on GBIF test."
  if [[ "$model_type" == ca ]]; then
    local -a prediction_args=()
    if [[ "$prediction_mode" == raw ]]; then
      prediction_args+=(--disable-test-time-ensemble)
    fi
    python -u src/modeling/runners/ca_runner.py \
      --environment hendrix \
      --domain insects \
      --num_workers 4 \
      --run-id "$run_id" \
      --skip-training \
      --test \
      --analyze \
      "${prediction_args[@]}"
  else
    python -u src/modeling/runners/vanilla_single_runner.py \
      --environment hendrix \
      --domain insects \
      --model "$model_type" \
      --num_workers 4 \
      --run-id "$run_id" \
      --skip-training \
      --test \
      --analyze
  fi
}

analyze_if_missing ca consistency_aware ca_a0.25_b0.75 raw
analyze_if_missing ca consistency_aware ca_a0.25_b0.75 ensemble
analyze_if_missing ca consistency_aware ca_macrof1_a0.25_b0.75 raw
analyze_if_missing ca consistency_aware ca_a0.5_b0.5 raw
analyze_if_missing vanilla vanilla_single 100_epochs
analyze_if_missing spicy simple_hierarchical spicy_100_epochs