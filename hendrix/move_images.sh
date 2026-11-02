#!/bin/bash
#SBATCH --job-name=gbif_move
#SBATCH --output=/home/%u/logs/move_%j.out
#SBATCH --error=/home/%u/logs/move_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 plants|insects" >&2
    exit 2
fi

DOMAIN="$1"
case "$DOMAIN" in
    plants)
        HENDRIX_USER="gdx888"
        ;;
    insects)
        HENDRIX_USER="wzp568"
        ;;
    *)
        echo "Unknown domain '$DOMAIN'. Choose plants or insects." >&2
        exit 2
        ;;
esac

cd "/home/${HENDRIX_USER}/Speciale"

module load python/3.10.18
if [[ "$DOMAIN" == "plants" ]]; then
    source "/home/gdx888/Speciale/.venv/bin/activate"
else
    source "/home/wzp568/.venv/bin/activate"
fi

echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Python: $(which python)"
python --version

# Check that split files exist.
for split in train val test; do
    if [[ ! -s "/home/${HENDRIX_USER}/${DOMAIN}/${split}.csv" ]]; then
        echo "ERROR: ${split}.csv is missing or empty." >&2
        exit 1
    fi
done

echo "Starting image move..."

python -u src/dataset_creation/scripts/data_processing/move_images.py \
    --environment hendrix \
    --domain "$DOMAIN" \
    --execute

echo "Image move completed."