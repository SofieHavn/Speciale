#!/bin/bash
#SBATCH --job-name=test_tables_insects
#SBATCH --output=test_tables_insects_%j.out
#SBATCH --error=test_tables_insects_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail
cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate

echo "Starting table generation"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"

echo "IP102"
python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --domain insects \
  --dataset ip102_pad_test ip102_resize_test ip102_discard_test \
  --gbif-model-run-ids 100_epochs small_100_epochs spicy_100_epochs ca_a0.25_b0.75 \
  --gbif-models vanilla_single vanilla_single_small simple_hierarchical consistency_aware \
  --disable-test-time-ensemble True \
  --save_name ip102_evaluation_all_models

echo "Bjerge"
python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --domain insects \
  --dataset bjerge_pad_test bjerge_resize_test \
  --gbif-model-run-ids 100_epochs small_100_epochs spicy_100_epochs ca_a0.25_b0.75 \
  --gbif-models vanilla_single vanilla_single_small simple_hierarchical consistency_aware \
  --disable-test-time-ensemble True \
  --save_name bjerge_evaluation_all_models

echo "subsets"
python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --domain insects \
  --dataset gbif_test ip102_species_subset \
  --gbif-model-run-ids ca_a0.25_b0.75 \
  --gbif-models consistency_aware \
  --disable-test-time-ensemble True \
  --save_name ip102_subset_gbif_test

python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --domain insects \
  --dataset gbif_test bjerge_species_subset \
  --gbif-model-run-ids ca_a0.25_b0.75 \
  --gbif-models consistency_aware \
  --disable-test-time-ensemble True \
  --save_name bjerge_subset_gbif_test

