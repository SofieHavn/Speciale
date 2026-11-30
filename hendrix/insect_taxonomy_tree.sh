#!/bin/bash
#SBATCH --job-name=insect_taxonomy
#SBATCH --output=/home/wzp568/logs/insect_taxonomy_%j.out
#SBATCH --error=/home/wzp568/logs/insect_taxonomy_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G

set -euo pipefail
cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate
export MPLBACKEND=Agg

case "${1:-}" in
    select)
        output="${OUTPUT_FILE:-data/10insects_taxonomy.txt}"
        ;;
    plot)
        output="${OUTPUT_FILE:-/home/wzp568/insects/analysis_results/plots/insects/insects_taxonomy_tree.png}"
        ;;
    *)
        echo "Usage: sbatch hendrix/insect_taxonomy_tree.sh select|plot" >&2
        exit 2
        ;;
esac

python -u src/modeling/plotting/taxonomy_tree.py "$1" \
    --taxonomy "${TAXONOMY_FILE:-data/insects_taxonomy.txt}" \
    --hierarchy "${HIERARCHY_CSV:-/home/wzp568/insects/occurrences.csv}" \
    --output "$output" \
    --seed "${SEED:-42}" \
    --n "${N:-10}"
