#!/bin/bash
#SBATCH --job-name=plant_species_bars
#SBATCH --output=plant_species_bars_%j.out
#SBATCH --error=plant_species_bars_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G

set -euo pipefail
cd /home/gdx888/Speciale
module load python/3.10.18
source /home/gdx888/Speciale/.venv/bin/activate
export MPLBACKEND=Agg
python -u src/dataset_creation/scripts/data_description/species_bar_plots.py \
    --domain plants "$@"
