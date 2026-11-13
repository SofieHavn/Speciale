#!/bin/bash
#SBATCH --job-name=generate_table
#SBATCH --output=generate_table_%j.out
#SBATCH --error=generate_table_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail
cd /home/gdx888/Speciale

module load python/3.10.18
source .venv/bin/activate

echo "Starting table generation"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

python -u src/modeling/plotting/tables.py \
  --results_dir /home/gdx888/plants/analysis_results \
  --output_dir /home/gdx888/plants/analysis_results/plots/plants \
  --domain plants \
  --dataset gbif_test \
  --gbif-model-run-ids vanilla_100_epochs small_100_epochs spicy_100_epochs ca_100_epochs

python -u src/modeling/plotting/tables.py \
  --results_dir /home/gdx888/plants/analysis_results \
  --output_dir /home/gdx888/plants/analysis_results/plots/plants \
  --domain plants \
  --dataset cnw \
  --gbif-model-run-ids vanilla_100_epochs small_100_epochs spicy_100_epochs ca_100_epochs

python -u src/modeling/plotting/tables.py \
  --results_dir /home/gdx888/plants/analysis_results \
  --output_dir /home/gdx888/plants/analysis_results/plots/plants \
  --domain plants \
  --dataset cnw_discard \
  --gbif-model-run-ids vanilla_100_epochs small_100_epochs spicy_100_epochs ca_100_epochs


python -u src/modeling/plotting/tables.py \
  --results_dir /home/gdx888/plants/analysis_results \
  --output_dir /home/gdx888/plants/analysis_results/plots/plants \
  --domain plants \
  --dataset cnw_resize \
  --gbif-model-run-ids vanilla_100_epochs small_100_epochs spicy_100_epochs ca_100_epochs


