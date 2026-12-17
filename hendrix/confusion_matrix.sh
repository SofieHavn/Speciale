#!/bin/bash
#SBATCH --job-name=openplant_confusion_v3
#SBATCH --output=openplant_confusion_v3_%j.out
#SBATCH --error=openplant_confusion_v3_%j.err
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

# Set TOP5_ONLY=1 to restrict the matrix to the highlighted pairs' true
# species and species confused with them in either direction.
# Non-GBIF plots use the same run's gbif_test predictions for reference-image
# fallback. Override their location with GBIF_PREDICTIONS if needed.
set -euo pipefail

domain="${1:-}"
if [[ "$domain" == "insects" || "$domain" == "plants" ]]; then
  shift
else
  domain=insects
fi

case "$domain" in
  insects)
    project_dir=/home/wzp568/Speciale
    venv=/home/wzp568/.venv
    data_dir=/home/wzp568/insects
    default_runs=(
      #vanilla_single/100_epochs
      #vanilla_single_small/small_100_epochs
      #simple_hierarchical/spicy_100_epochs
      consistency_aware/ca_a0.25_b0.75/raw
    )
    ;;
  plants)
    project_dir=/home/gdx888/Speciale
    venv=/home/gdx888/Speciale/.venv
    data_dir=/home/gdx888/plants
    default_runs=(
      #vanilla_single/vanilla_100_epochs
      #vanilla_single_small/small_100_epochs
      #simple_hierarchical/spicy_100_epochs
      consistency_aware/ca_a0.25_b0.75/raw
    )
    ;;
esac

runs=("$@")

if [[ ${#runs[@]} -eq 0 ]]; then
  runs=("${default_runs[@]}")
fi

for i in "${!runs[@]}"; do
  case "${runs[$i]}" in
    consistency-aware/*|consistency_aware/*)
      if [[ "${runs[$i]}" != */raw && "${runs[$i]}" != */ensemble ]]; then
        runs[$i]+=/raw
      fi
      ;;
  esac
done

cd "$project_dir"

module load python/3.10.18
source "$venv/bin/activate"

export XDG_CACHE_HOME=/tmp/wzp568_cache
mkdir -p "$XDG_CACHE_HOME"
export MPLBACKEND=Agg

results_root="${RESULTS_DIR:-$data_dir/analysis_results}"
dataset_key="${DATASET_KEY:-gbif_test}"
top5_only="${TOP5_ONLY:-0}"
plot_options=()
index_options=()
suffix=""
case "$top5_only" in
  0) ;;
  1)
    plot_options+=(--top5-only)
    index_options+=(--matrix-index)
    suffix="_top5"
    ;;
  *)
    echo "TOP5_ONLY must be 0 or 1" >&2
    exit 1
    ;;
esac

for run in "${runs[@]}"; do

  analysis_dir="$results_root/$run"
  output_dir="$results_root/plot_results/$domain/$run"
  predictions="$analysis_dir/${dataset_key}_species_all_predictions.csv"

  echo "========================================"
  echo "Running: $run"
  echo "Dataset: $dataset_key"
  echo "Predictions: $predictions"
  echo "Output: $output_dir"
  echo "========================================"

  if [[ ! -f "$predictions" ]]; then
    echo "WARNING: Predictions not found: $predictions" >&2
    continue
  fi

  fallback_options=()
  if [[ "$dataset_key" != "gbif_test" ]]; then
    gbif_predictions="${GBIF_PREDICTIONS:-$analysis_dir/gbif_test_species_all_predictions.csv}"
    if [[ ! -f "$gbif_predictions" ]]; then
      echo "ERROR: GBIF fallback predictions not found: $gbif_predictions" >&2
      exit 1
    fi
    fallback_options+=(--gbif-predictions "$gbif_predictions")
  fi

  mkdir -p "$output_dir"

  python -u src/modeling/plotting/plot_openplant_confusion.py \
    --predictions "$predictions" \
    --output-dir "$output_dir" \
    --dataset-key "$dataset_key" \
    "${fallback_options[@]}" \
    "${plot_options[@]}"

  index_prefix="$output_dir/${dataset_key}_species_openplant_confusion_v3${suffix}_class_index"
  python -u src/modeling/plotting/species_index_table.py \
    --class-index "${index_prefix}.csv" \
    --output "${index_prefix}.tex" \
    "${index_options[@]}"

done

echo "Finished processing runs."