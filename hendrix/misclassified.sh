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
cnw_datasets=(cnw_pad cnw_resize cnw_discard)
missing_analysis=false

run_model() {
  local model_type="$1"
  local run_id="$2"
  local model_name
  local runner
  local -a model_args=()

  case "$model_type" in
    ca)
      model_name=consistency_aware
      runner=src/modeling/runners/ca_runner.py
      prediction_mode=ensemble
      ;;
    vanilla)
      model_name=vanilla_single
      runner=src/modeling/runners/vanilla_single_runner.py
      model_args=(--model vanilla)
      prediction_mode=default
      ;;
    vanilla_small)
      model_name=vanilla_single_small
      runner=src/modeling/runners/vanilla_single_runner.py
      model_args=(--model vanilla_small)
      prediction_mode=default
      ;;
    spicy)
      model_name=simple_hierarchical
      runner=src/modeling/runners/vanilla_single_runner.py
      model_args=(--model spicy)
      prediction_mode=default
      ;;
    *)
      echo "Unsupported model '$model_type'." >&2
      return 2
      ;;
  esac

  local run_dir="$results_root/$model_name/$run_id"
  local analysis_dir="$run_dir"
  if [[ "$model_type" == ca ]]; then
    analysis_dir="$run_dir/ensemble"
  fi

  local analysis_complete=true
  local dataset_key filename
  for dataset_key in "${cnw_datasets[@]}"; do
    for filename in \
      "${dataset_key}_test_species_all_predictions.csv" \
      "${dataset_key}_test_species_misclassifications.csv" \
      "${dataset_key}_test_species_correct_examples.csv" \
      "${dataset_key}_test_species_hard_classes.csv" \
      "${dataset_key}_test_species_performance.csv"
    do
      if [[ ! -f "$analysis_dir/$filename" ]]; then
        analysis_complete=false
        break 2
      fi
    done
  done

  if [[ "$analysis_complete" == true ]]; then
    echo "Found existing CNW analysis CSVs for $model_name/$run_id; skipping model analysis."
  else
    echo "ERROR: Missing CNW analysis CSVs for $model_name/$run_id; no model inference will run in this CPU-only job." >&2

    for dataset_key in "${cnw_datasets[@]}"; do
      for filename in \
        "${dataset_key}_test_species_all_predictions.csv" \
        "${dataset_key}_test_species_misclassifications.csv" \
        "${dataset_key}_test_species_correct_examples.csv" \
        "${dataset_key}_test_species_hard_classes.csv" \
        "${dataset_key}_test_species_performance.csv"
      do
        if [[ ! -f "$analysis_dir/$filename" ]]; then
          echo "  Missing: $analysis_dir/$filename" >&2
        fi
      done
    done

    echo "  Run with a GPU job:" >&2
    if [[ "$model_type" == ca ]]; then
      echo "    python -u $runner --environment hendrix --domain plants --run-id $run_id --skip-training --test --analyze" >&2
    else
      echo "    python -u $runner --environment hendrix --domain plants --model ${model_args[1]:-}" >&2
      echo "      --run-id $run_id --skip-training --test --analyze" >&2
    fi

    missing_analysis=true
    return
  fi

  for dataset_key in "${cnw_datasets[@]}"; do
    local -a plot_args=(
      --results_dir "$results_root"
      --run-id "$run_id"
      --domain plants
      --dataset_key "${dataset_key}_test"
    )
    if [[ "$model_type" == ca ]]; then
      plot_args+=(--disable-test-time-ensemble False)
    fi
    python -u src/modeling/runners/plot_results_runner.py "${plot_args[@]}"
  done
}

run_model ca ca_a0.5_b0.5
run_model vanilla vanilla_100_epochs
run_model vanilla_small small_100_epochs
run_model spicy spicy_100_epochs

if [[ "$missing_analysis" == true ]]; then
  exit 1
fi