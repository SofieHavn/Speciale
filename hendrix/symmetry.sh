#!/bin/bash
#SBATCH --job-name=species_symmetry
#SBATCH --output=species_symmetry_%j.out
#SBATCH --error=species_symmetry_%j.err
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

# Usage: sbatch hendrix/symmetry.sh [insects|plants] [run ...]
# Uses the predictions CSVs consumed by confusion_matrix.sh, not its plot.
# Optional environment variables: RESULTS_DIR, DATASET_KEY, MIN_PAIR_ERRORS,
# and MIN_SPECIES_ERRORS.
# Pair and species CSVs are ordered by symmetry, lowest first.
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
      consistency_aware/ca_a0.25_b0.75/raw
    )
    ;;
  plants)
    project_dir=/home/gdx888/Speciale
    venv=/home/gdx888/Speciale/.venv
    data_dir=/home/gdx888/plants
    default_runs=(
      vanilla_single/vanilla_100_epochs
      vanilla_single_small/small_100_epochs
      simple_hierarchical/spicy_100_epochs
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
export MPLBACKEND=Agg

results_root="${RESULTS_DIR:-$data_dir/analysis_results}"
dataset_key="${DATASET_KEY:-gbif_test}"

for run in "${runs[@]}"; do
  predictions="$results_root/$run/${dataset_key}_species_all_predictions.csv"
  output_dir="$results_root/plot_results/$domain/$run"
  if [[ ! -f "$predictions" ]]; then
    echo "Predictions not found: $predictions" >&2
    exit 1
  fi

  echo "Computing symmetry for $run ($dataset_key)"
  python -u src/modeling/metrics/symmetry.py \
    --predictions "$predictions" \
    --output-dir "$output_dir" \
    --dataset-key "$dataset_key" \
    --min-pair-errors "${MIN_PAIR_ERRORS:-5}" \
    --min-species-errors "${MIN_SPECIES_ERRORS:-5}"

  pairs="$output_dir/${dataset_key}_species_symmetry_pairs.csv"
  if [[ $(wc -l < "$pairs") -le 1 ]]; then
    echo "No qualifying species pairs for $run; skipping distribution. Existing distribution files, if any, are unchanged." >&2
    continue
  fi
  distribution="$output_dir/${dataset_key}_species_symmetry_distribution.csv"
  python -u src/modeling/metrics/symmetry_distribution.py "$pairs" \
    --output "$distribution" \
    --plot "$output_dir/${dataset_key}_species_symmetry_distribution.png"
  echo "Pairwise symmetry distribution CSV ($run):"
  cat "$distribution"
done
