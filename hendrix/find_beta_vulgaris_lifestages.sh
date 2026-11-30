#!/bin/bash
#SBATCH --job-name=beta_vulgaris_stages
#SBATCH --output=beta_vulgaris_stages_%j.out
#SBATCH --error=beta_vulgaris_stages_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail


cd /home/gdx888/Speciale
module load python/3.10.18

source .venv/bin/activate

python -u hendrix/find_beta_vulgaris_lifestages.py \
	--examples-csv /home/gdx888/plants/analysis_results/beta_vulgaris_lifestage_examples.csv