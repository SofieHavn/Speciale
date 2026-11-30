#!/bin/bash
#SBATCH --job-name=misclassified
#SBATCH --output=misclassified_%j.out
#SBATCH --error=misclassified_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

set -euo pipefail

model_type="${1:-ca}"
run_id="${2:-ca_a0.5_b0.5}"
prediction_mode="${3:-ensemble}"

case "$model_type" in
  ca)
    model_name=consistency_aware
    runner=src/modeling/runners/ca_runner.py
    model_args=()
    ;;
  vanilla)
    model_name=vanilla_single
    runner=src/modeling/runners/vanilla_single_runner.py
    model_args=(--model vanilla)
    ;;
  vanilla_small)
    model_name=vanilla_single_small
    runner=src/modeling/runners/vanilla_single_runner.py
    model_args=(--model vanilla_small)
    ;;
  spicy)
    model_name=simple_hierarchical
    runner=src/modeling/runners/vanilla_single_runner.py
    model_args=(--model spicy)
    ;;
  *)
    echo "Unsupported model '$model_type'. Choose ca, vanilla, vanilla_small, or spicy." >&2
    exit 2
    ;;
esac

if [[ "$model_type" == ca ]]; then
  case "$prediction_mode" in
    ensemble|raw) ;;
    *) echo "CA mode must be ensemble or raw: $prediction_mode" >&2; exit 2 ;;
  esac
else
  if [[ "$#" -gt 2 ]]; then
    echo 'The third argument (ensemble|raw) is only used for CA.' >&2
    exit 2
  fi
  prediction_mode=default
fi

cd /home/gdx888/Speciale
module load python/3.10.18
source .venv/bin/activate

results_root=/home/gdx888/plants/analysis_results
run_dir="$results_root/$model_name/$run_id"
analysis_dir="$run_dir"
if [[ "$model_type" == ca ]]; then
  analysis_dir="$run_dir/$prediction_mode"
fi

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
  echo "Found existing GBIF test analysis CSVs for $model_name/$run_id ($prediction_mode); skipping model analysis."
else
  echo "GBIF test analysis CSVs are missing; analyzing existing checkpoint for $model_name/$run_id ($prediction_mode)."
  analysis_args=(
    --environment hendrix
    --domain plants
    --run-id "$run_id"
    --skip-training
    --test
    --analyze
  )
  if [[ "$model_type" == ca ]]; then
    if [[ "$prediction_mode" == raw ]]; then
      analysis_args+=(--disable-test-time-ensemble)
    fi
  else
    analysis_args+=("${model_args[@]}")
  fi
  python -u "$runner" "${analysis_args[@]}"
fi

plot_args=(
  --results_dir "$results_root"
  --run-id "$run_id"
  --domain plants
  --dataset_key gbif_test
)
if [[ "$model_type" == ca ]]; then
  if [[ "$prediction_mode" == raw ]]; then
    plot_args+=(--disable-test-time-ensemble True)
  else
    plot_args+=(--disable-test-time-ensemble False)
  fi
fi
python -u src/modeling/runners/plot_results_runner.py "${plot_args[@]}"