#!/bin/bash
#SBATCH --job-name=gbif_split
#SBATCH --output=split_%j.out
#SBATCH --error=split_%j.err
#SBATCH --time=01:00:00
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

PROJECT_DIR="/home/${HENDRIX_USER}/Speciale"
DATA_DIR="/home/${HENDRIX_USER}/${DOMAIN}"
PREPARED_DATA="${DATA_DIR}/prepared_data.csv"

cd "$PROJECT_DIR"

module load python/3.10.18
source /home/wzp568/.venv/bin/activate

echo "Job ID: ${SLURM_JOB_ID}"
echo "Domain: ${DOMAIN}"
echo "Node: $(hostname)"
echo "Python: $(which python)"
python --version

# Check that preparation has completed
if [[ ! -s "$PREPARED_DATA" ]]; then
    echo "ERROR: ${PREPARED_DATA} is missing or empty."
    exit 1
fi

echo "Starting GBIF data split for ${DOMAIN}..."

python -u src/dataset_creation/scripts/data_processing/data_split.py \
    --environment hendrix \
    --domain "$DOMAIN"

echo "GBIF data split completed for ${DOMAIN}."
