#!/bin/bash
#SBATCH --job-name=insect_species_bars
#SBATCH --output=insect_species_bars_%j.out
#SBATCH --error=insect_species_bars_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G

set -euo pipefail
cd /home/wzp568/Speciale
module load python/3.10.18
source /home/wzp568/.venv/bin/activate
export MPLBACKEND=Agg
python -u src/dataset_creation/scripts/data_description/species_bar_plots.py \
    --domain insects "$@"
