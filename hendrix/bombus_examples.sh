#!/bin/bash
#SBATCH --job-name=bombus_examples
#SBATCH --output=bombus_examples_%j.out
#SBATCH --error=bombus_examples_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail
cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate
export MPLBACKEND=Agg

# Pass seeds as positional arguments; defaults are 42, 43, and 44.
seed_args=()
if (( $# > 0 )); then
    seed_args=(--seeds "$@")
fi

python -u src/modeling/plotting/bombus_examples.py \
    --gbif-manifest "${GBIF_MANIFEST:-/home/wzp568/insects/test_moved.csv}" \
    --gbif-hierarchy "${GBIF_HIERARCHY:-/home/wzp568/insects/occurrences.csv}" \
    --bjerge-manifest "${BJERGE_MANIFEST:-/home/wzp568/bjerge/prepared_data_bjerge_ni_test.csv}" \
    --output-dir "${OUTPUT_DIR:-/home/wzp568/insects/analysis_results/plots/insects/bombus_examples}" \
    "${seed_args[@]}"
