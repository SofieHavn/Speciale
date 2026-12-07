#!/bin/bash
#SBATCH --job-name=support_correlation
#SBATCH --output=support_correlation_%j.out
#SBATCH --error=support_correlation_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --export=ALL

set -euo pipefail

domain="${1:-}"
if [[ "$domain" == "insects" || "$domain" == "plants" ]]; then
  shift
  case "$domain" in
    insects)
      project_dir=/home/wzp568/Speciale
      venv=/home/wzp568/.venv
      data_dir=/home/wzp568/insects
      default_runs=(
        vanilla_single/100_epochs
        vanilla_single_small/small_100_epochs
        simple_hierarchical/spicy_100_epochs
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
  label_species=()
else
  domain=insects
  project_dir=/home/wzp568/Speciale
  venv=/home/wzp568/.venv
  data_dir=/home/wzp568/insects
  default_runs=(
    vanilla_single/100_epochs
    vanilla_single_small/small_100_epochs
    simple_hierarchical/spicy_100_epochs
    consistency_aware/ca_a0.25_b0.75/raw
  )
  runs=()
  label_species=("$@")
fi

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

DATASET_KEY="${DATASET_KEY:-gbif_test}"
output_suffix=support_correlation
if [[ -n "${TRAIN_CSV:-}" ]]; then
  output_suffix=train_support_correlation
fi
plot_args=(
  --results_dir "${RESULTS_DIR:-$data_dir/analysis_results}"
  --output "${OUTPUT:-$data_dir/analysis_results/plots/$domain/support_correlation/${DATASET_KEY}_${output_suffix}.png}"
  --domain "$domain"
  --dataset_key "$DATASET_KEY"
  --runs "${runs[@]}"
)
if [[ -n "${TRAIN_CSV:-}" ]]; then
  plot_args+=(--train_csv "$TRAIN_CSV")
fi
if [[ -n "${LABEL_SPECIES_FILE:-}" ]]; then
  if [[ ! -f "$LABEL_SPECIES_FILE" ]]; then
    echo "LABEL_SPECIES_FILE not found: $LABEL_SPECIES_FILE" >&2
    exit 2
  fi
  echo "Using selected species from $LABEL_SPECIES_FILE"
  plot_args+=(--label-species-file "$LABEL_SPECIES_FILE")
else
  echo "LABEL_SPECIES_FILE not set; using default lowest/highest-support species."
fi
if [[ -n "${LABEL_ACCURACY_N:-}" ]]; then
  plot_args+=(--label-accuracy-n "$LABEL_ACCURACY_N")
fi
if [[ ${#label_species[@]} -gt 0 ]]; then
  plot_args+=(--label-species "${label_species[@]}")
fi

python -u src/modeling/plotting/support_correlation.py "${plot_args[@]}"
