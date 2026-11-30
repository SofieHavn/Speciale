#!/bin/bash
#SBATCH --job-name=plant_taxonomy
#SBATCH --output=/home/gdx888/logs/plant_taxonomy_%j.out
#SBATCH --error=/home/gdx888/logs/plant_taxonomy_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G

set -euo pipefail
cd /home/gdx888/Speciale

module load python/3.10.18
source .venv/bin/activate
export MPLBACKEND=Agg

case "${1:-}" in
    select)
        output="${OUTPUT_FILE:-data/10plants_taxonomy.txt}"
        ;;
    plot)
        output="${OUTPUT_FILE:-/home/gdx888/plants/analysis_results/plots/plants/plants_taxonomy_tree.png}"
        ;;
    *)
        echo "Usage: sbatch hendrix/plant_taxonomy_tree.sh select|plot" >&2
        exit 2
        ;;
esac

python -u src/modeling/plotting/taxonomy_tree.py "$1" \
    --domain plants \
    --taxonomy "${TAXONOMY_FILE:-data/plants_taxonomy.txt}" \
    --hierarchy "${HIERARCHY_CSV:-/home/gdx888/plants/occurrences.csv}" \
    --output "$output" \
    --seed "${SEED:-42}" \
    --n "${N:-10}"
