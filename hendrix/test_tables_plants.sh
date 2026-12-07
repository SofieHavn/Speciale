#!/bin/bash
#SBATCH --job-name=test_tables
#SBATCH --output=test_tables_%j.out
#SBATCH --error=test_tables_%j.err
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

echo "CNW"
python -u src/modeling/plotting/tables.py \
  --results_dir /home/gdx888/plants/analysis_results \
  --output_dir /home/gdx888/plants/analysis_results/plots/plants \
  --domain plants \
  --dataset cnw_pad_test cnw_resize_test cnw_discard_test \
  --gbif-model-run-ids vanilla_100_epochs small_100_epochs spicy_100_epochs ca_a0.25_b0.75 \
  --gbif-models vanilla_single vanilla_single_small simple_hierarchical consistency_aware \
  --disable-test-time-ensemble True \
  --save_name cnw_evaluation_all_models

echo "subsets"
python -u src/modeling/plotting/tables.py \
  --results_dir /home/gdx888/plants/analysis_results \
  --output_dir /home/gdx888/plants/analysis_results/plots/plants \
  --domain plants \
  --dataset gbif_test cnw_species_subset \
  --gbif-model-run-ids ca_a0.25_b0.75 \
  --gbif-models consistency_aware \
  --disable-test-time-ensemble True \
  --save_name cnw_subset_gbif_test

