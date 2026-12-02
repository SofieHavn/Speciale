#!/bin/bash
#SBATCH --job-name=test_tables
#SBATCH --output=/home/wzp568/logs/test_tables_%j.out
#SBATCH --error=/home/wzp568/logs/test_tables_%j.err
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

# Comparing models on GBIF dataset
  echo "GBIF Test"
  python -u src/modeling/plotting/tables.py \
    --results_dir /home/wzp568/insects/analysis_results \
    --output_dir /home/wzp568/insects/analysis_results/plots/insects \
    --domain insects \
    --dataset gbif_test \
    --gbif-model-run-ids 100_epochs small_100_epochs spicy_100_epochs ca_a0.25_b0.75 \
    --gbif-models vanilla_single vanilla_single_small simple_hierarchical consistency_aware \
    --disable-test-time-ensemble True \
    --save_name test_model_comparison_archs

echo "IP102 all"
python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --domain insects \
  --dataset ip102_pad ip102_resize ip102_discard \
  --gbif-model-run-ids 100_epochs small_100_epochs spicy_100_epochs ca_a0.25_b0.75 ca_macrof1_a0.25_b0.75 \
  --gbif-models vanilla_single vanilla_single_small simple_hierarchical consistency_aware consistency_aware \
  --disable-test-time-ensemble True \
  --save_name ip102_test_model_comparison

echo "IP102 only ca"
python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --domain insects \
  --dataset ip102 \
  --gbif-model-run-ids ca_a0.25_b0.75 \
  --gbif-models consistency_aware \
  --disable-test-time-ensemble True \
  --save_name ip102_test_model_comparison_ca

echo "Bjerge all"
python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --domain insects \
  --dataset bjerge_pad bjerge_resize bjerge_discard \
  --gbif-model-run-ids 100_epochs small_100_epochs spicy_100_epochs ca_a0.25_b0.75 ca_macrof1_a0.25_b0.75 \
  --gbif-models vanilla_single vanilla_single_small simple_hierarchical consistency_aware consistency_aware \
  --disable-test-time-ensemble True \
  --save_name bjerge_test_model_comparison

echo "Bjerge only ca"
python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --domain insects \
  --dataset bjerge \
  --gbif-model-run-ids ca_a0.25_b0.75 \
  --gbif-models consistency_aware \
  --disable-test-time-ensemble True \
  --save_name bjerge_test_model_comparison_ca
