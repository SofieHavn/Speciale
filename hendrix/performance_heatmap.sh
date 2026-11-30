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
    default_results=/home/wzp568/insects/analysis_results/vanilla_single/100_epochs
    ;;
  plants)
    project_dir=/home/gdx888/Speciale
    venv=/home/gdx888/Speciale/.venv
    data_dir=/home/gdx888/plants
    default_results=/home/gdx888/plants/analysis_results/vanilla_single/vanilla_100_epochs
    ;;
  *)
    echo "Usage: [TOP_N=30 | SPECIES_FILE=list.txt] sbatch hendrix/performance_heatmap.sh insects|plants" >&2
    exit 2
    ;;
esac

if [[ -n "${SPECIES_FILE:-}" && -n "${TOP_N:-}" ]]; then
  echo "Set either SPECIES_FILE or TOP_N, not both." >&2
  exit 2
fi

cd "$project_dir"

module load python/3.10.18
source "$venv/bin/activate"
export MPLBACKEND=Agg

results_dir="${RESULTS_DIR:-$default_results}"
plot_args=(
  --results_dir "$results_dir"
  --output_dir "${OUTPUT_DIR:-$data_dir/analysis_results/plots/$domain/performance_heatmaps}"
  --dataset_key "${DATASET_KEY:-gbif_test}"
  --domain "$domain"
  --train_csv "${TRAIN_CSV:-$data_dir/train_moved.csv}"
)
if [[ -n "${SPECIES_FILE:-}" ]]; then
  plot_args+=(--species_file "$SPECIES_FILE")
elif [[ -n "${TOP_N:-}" ]]; then
  plot_args+=(--top_n "$TOP_N")
fi

python -u src/modeling/plotting/performance_heatmap.py "${plot_args[@]}"
