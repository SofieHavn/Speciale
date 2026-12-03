#!/bin/bash

#SBATCH --job-name=performance_heatmap
#SBATCH --output=performance_heatmap_%j.out
#SBATCH --error=performance_heatmap_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

domain="${1:-}"

case "$domain" in

  insects)

    project_dir=/home/wzp568/Speciale
    venv=/home/wzp568/.venv
    data_dir=/home/wzp568/insects

    default_runs=(
      vanilla_single/100_epochs
      simple_hierarchical/spicy_100_epochs
      consistency_aware/ca_a0.25_b0.75/raw
      vanilla_single_small/small_100_epochs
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

  *)

    echo "Usage: [TOP_N=30 | SPECIES_FILE=list.txt] sbatch hendrix/performance_heatmap.sh insects|plants [--no-support] [model/run ...]" >&2

    exit 2

    ;;

esac

shift

if [[ -n "${SPECIES_FILE:-}" && -n "${TOP_N:-}" ]]; then

  echo "Set either SPECIES_FILE or TOP_N, not both." >&2

  exit 2

fi

no_support=false
runs=()

for arg in "$@"; do

  case "$arg" in

    --no-support|--no_support)

      no_support=true

      ;;

    *)

      runs+=("$arg")

      ;;

  esac

done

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

dataset_key="${DATASET_KEY:-gbif_test}"

plot_args=(

  --results_dir "${RESULTS_DIR:-$data_dir/analysis_results}"

  --dataset_key "$dataset_key"

  --domain "$domain"

  --train_csv "${TRAIN_CSV:-$data_dir/train_moved.csv}"

)

if [[ -n "${OUTPUT_DIR:-}" ]]; then

  plot_args+=(--output_dir "$OUTPUT_DIR")

fi

if [[ "$no_support" == true ]]; then

  plot_args+=(--no-support)

fi

if [[ -n "${SPECIES_FILE:-}" ]]; then

  plot_args+=(--species_file "$SPECIES_FILE")

  # IP102 reconstruction for insects.

  if [[ "$domain" == insects && "$dataset_key" == ip102_* ]]; then

    plot_args+=(

      --ip102_manifest "${IP102_MANIFEST:-$project_dir/../ip102/IP102_prepared_test.csv}"

      --ip102_hierarchy "${IP102_HIERARCHY:-$project_dir/../ip102/IP102_hierarchy_all_matches.csv}"

      --prediction_tree "${PREDICTION_TREE:-$data_dir/prediction_tree.json}"

    )

  # CNW reconstruction for plants.

  elif [[ "$domain" == plants && "$dataset_key" == cnw_* ]]; then

    plot_args+=(

      --cnw_manifest "${CNW_MANIFEST:-$data_dir/prepared_data_cnw.csv}"

      --cnw_hierarchy "${CNW_HIERARCHY:-$project_dir/data/cnw/cnw_hierarchy_label_crop_or_weed.csv}"

      --prediction_tree "${PREDICTION_TREE:-$data_dir/prediction_tree.json}"

    )

  fi

elif [[ -n "${TOP_N:-}" ]]; then

  plot_args+=(--top_n "$TOP_N")

fi

echo "Domain: $domain"
echo "Dataset: $dataset_key"
echo "Species file: ${SPECIES_FILE:-Not specified}"
echo "Model runs: ${runs[*]}"

printf 'Python arguments: '
printf '%q ' "${plot_args[@]}"
printf '\n'

python -u src/modeling/plotting/performance_heatmap.py \
  "${plot_args[@]}" \
  --runs "${runs[@]}"