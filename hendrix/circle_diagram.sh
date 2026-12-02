#!/bin/bash
#SBATCH --job-name=circle_diagram
#SBATCH --output=circle_diagram_%j.out
#SBATCH --error=circle_diagram_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

domain="${1:-insects}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$domain" in
  insects)
    project_dir=/home/wzp568/Speciale
    venv=/home/wzp568/.venv
    default_results=/home/wzp568/insects/analysis_results/consistency_aware/ca_a0.25_b0.75/raw
    default_output=/home/wzp568/insects/analysis_results/plots/insects/species_distributions
    ;;
  plants)
    project_dir=/home/gdx888/Speciale
    venv=/home/gdx888/Speciale/.venv
    default_results=/home/gdx888/plants/analysis_results/consistency_aware/ca_a0.25_b0.75/raw
    default_output=/home/gdx888/plants/analysis_results/plots/plants/species_distributions
    if [[ $# -eq 0 ]]; then
      echo "Provide at least one plant species name." >&2
      exit 2
    fi
    ;;
  *)
    echo "Usage: sbatch hendrix/circle_diagram.sh [insects|plants] [\"Species name\" ...]" >&2
    exit 2
    ;;
esac

cd "$project_dir"

module load python/3.10.18
source "$venv/bin/activate"
export MPLBACKEND=Agg

plot_args=(
  --results_dir "${RESULTS_DIR:-$default_results}"
  --output_dir "${OUTPUT_DIR:-$default_output}"
  --dataset_key "${DATASET_KEY:-gbif_test}"
  --domain "$domain"
)
if [[ $# -gt 0 ]]; then
  plot_args+=(--species "$@")
fi

python -u src/modeling/plotting/circle_diagram.py "${plot_args[@]}"

