#!/bin/bash
#SBATCH --job-name=support_correlation
#SBATCH --output=/home/wzp568/logs/support_correlation_%j.out
#SBATCH --error=/home/wzp568/logs/support_correlation_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail
cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate
export MPLBACKEND=Agg

DATASET_KEY="${DATASET_KEY:-gbif_test}"
plot_args=(
  --results_dir /home/wzp568/insects/analysis_results
  --output "/home/wzp568/insects/analysis_results/plots/insects/support_correlation/${DATASET_KEY}_support_correlation.png"
  --domain insects
  --dataset_key "$DATASET_KEY"
  --runs
    vanilla_single/100_epochs
    vanilla_single_small/small_100_epochs
    simple_hierarchical/spicy_100_epochs
    consistency_aware/ca_a0.25_b0.75/raw
)
if [[ -n "${LABEL_SPECIES_FILE:-}" ]]; then
  plot_args+=(--label-species-file "$LABEL_SPECIES_FILE")
fi
if [[ -n "${LABEL_ACCURACY_N:-}" ]]; then
  plot_args+=(--label-accuracy-n "$LABEL_ACCURACY_N")
fi
if [[ $# -gt 0 ]]; then
  plot_args+=(--label-species "$@")
fi

python -u src/modeling/plotting/support_correlation.py "${plot_args[@]}"
