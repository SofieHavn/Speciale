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

# echo "Insects GBIF level accuracy and macro F1"
# python -u /home/wzp568/Speciale/src/modeling/plotting/tables.py \
#   --results_dir /home/wzp568/insects/analysis_results/consistency_aware/ca_a0.25_b0.75/raw \
#   --level-accuracy-macro-f1 \
#   --domain insects

#  echo "Early stopping"
#   python -u src/modeling/plotting/tables.py \
#     --results_dir /home/gdx888/plants/analysis_results \
#     --output_dir /home/gdx888/plants/analysis_results/plots/plants \
#     --domain plants \
#     --dataset gbif_val \
#     --gbif-model-run-ids ca_a0.5_b0.5 ca_macrof1_a0.5_b0.5 ca_a0.75_b0.25 ca_macrof1_a0.75_b0.25 ca_a0.25_b0.75 ca_macrof1_a0.25_b0.75 ca_a1.0_b0.0 ca_macrof1_a1.0_b0.0 ca_a0.0_b1.0 ca_macrof1_a0.0_b1.0 \
#     --gbif-models vanilla_single vanilla_single_small simple_hierarchical consistency_aware \
#     --disable-test-time-ensemble True \
#     --save_name val_ca_early_stopping_raw


# # Comparing models on GBIF dataset
#   echo "GBIF Test"
#   python -u src/modeling/plotting/tables.py \
#     --results_dir /home/gdx888/plants/analysis_results \
#     --output_dir /home/gdx888/plants/analysis_results/plots/plants \
#     --domain plants \
#     --dataset gbif_test \
#     --gbif-model-run-ids vanilla_100_epochs small_100_epochs spicy_100_epochs ca_a0.25_b0.75 \
#     --gbif-models vanilla_single vanilla_single_small simple_hierarchical consistency_aware \
#     --disable-test-time-ensemble True \
#     --save_name test_model_comparison_archs

echo "CNW all"
python -u src/modeling/plotting/tables.py \
  --results_dir /home/gdx888/plants/analysis_results \
  --output_dir /home/gdx888/plants/analysis_results/plots/plants \
  --domain plants \
  --dataset cnw_pad cnw_resize cnw_discard \
  --gbif-model-run-ids vanilla_100_epochs small_100_epochs spicy_100_epochs ca_a0.25_b0.75 ca_macrof1_a0.25_b0.75 \
  --gbif-models vanilla_single vanilla_single_small simple_hierarchical consistency_aware consistency_aware \
  --disable-test-time-ensemble True \
  --save_name cnw_test_model_comparison

echo "CNW only ca"
python -u src/modeling/plotting/tables.py \
  --results_dir /home/gdx888/plants/analysis_results \
  --output_dir /home/gdx888/plants/analysis_results/plots/plants \
  --domain plants \
  --dataset cnw_pad cnw_resize cnw_discard \
  --gbif-model-run-ids ca_a0.25_b0.75 \
  --gbif-models consistency_aware \
  --disable-test-time-ensemble True \
  --save_name cnw_test_model_comparison_ca

