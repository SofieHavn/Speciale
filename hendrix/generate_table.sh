#!/bin/bash
#SBATCH --job-name=generate_table
#SBATCH --output=/home/wzp568/logs/generate_table_%j.out
#SBATCH --error=/home/wzp568/logs/generate_table_%j.err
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
echo "Comparing models on GBIF dataset"
python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --domain insects \
  --dataset val \
  --gbif-model-run-ids 100_epochs spicy_100_epochs ca_100_epochs \
  --gbif-models vanilla_single simple_hierarchical consistency_aware \
  --disable-test-time-ensemble False \
  --save_name val_model_comparison_archs

# Vanilla single: Mimicking low resolution
echo "Comparing vanilla single models with low resolution"
python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --domain insects \
  --dataset val \
  --gbif-model-run-ids 100_epochs small_100_epochs \
  --gbif-models vanilla_single vanilla_single_small \
  --disable-test-time-ensemble False \
  --save_name low_res_model_comparison

echo "Removing the temperature function"
# Removing the temperature function
python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --save_name val_ca_temperature_comparison \
  --domain insects \
  --dataset val \
  --ca-mode-comparison-run-id ca_100_epochs

echo "Tuning αloss and βloss (with temp)"
# Tuning αloss and βloss (with temp)
python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --save_name val_ca_alpha_beta_tuning_temp \
  --domain insects \
  --dataset val \
  --include-ca-loss-weights \
  --gbif-model-run-ids ca_a0.5_b0.5 ca_a1.0_b0.0 ca_a0.0_b1.0 ca_a0.75_b0.25 ca_a0.25_b0.75 \
  --gbif-models consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware

echo "Tuning αloss and βloss (without temp)"
# Tuning αloss and βloss (without temp)
python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --save_name val_ca_alpha_beta_tuning_no_temp \
  --domain insects \
  --dataset val \
  --include-ca-loss-weights \
  --disable-test-time-ensemble True \
  --gbif-model-run-ids ca_a0.5_b0.5 ca_a1.0_b0.0 ca_a0.0_b1.0 ca_a0.75_b0.25 ca_a0.25_b0.75 \
  --gbif-models consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware

echo "Changing early stopping criterion (ensemble)"
# Changing early stopping criterion (ensemble)
python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --save_name val_ca_early_stopping_ensemble \
  --domain insects \
  --dataset val \
  --include-criterion \
  --include-ca-loss-weights \
  --disable-test-time-ensemble False \
  --gbif-model-run-ids ca_a0.5_b0.5 ca_macrof1_a0.5_b0.5 ca_a1.0_b0.0 ca_macrof1_a1.0_b0.0 ca_a0.0_b1.0 ca_macrof1_a0.0_b1.0 \
  --gbif-models consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware

echo "Changing early stopping criterion (raw)"
# Changing early stopping criterion (raw)
python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --save_name val_ca_early_stopping_raw \
  --domain insects \
  --dataset val \
  --include-criterion \
  --include-ca-loss-weights \
  --disable-test-time-ensemble True \
  --gbif-model-run-ids ca_a0.5_b0.5 ca_macrof1_a0.5_b0.5 ca_a0.75_b0.25 ca_macrof1_a0.75_b0.25 ca_a0.25_b0.75 ca_macrof1_a0.25_b0.75 ca_a1.0_b0.0 ca_macrof1_a1.0_b0.0 ca_a0.0_b1.0 ca_macrof1_a0.0_b1.0 \
  --gbif-models consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware

python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --save_name val_ca_early_stopping_raw \
  --domain insects \
  --dataset test \
  --include-criterion \
  --include-ca-loss-weights \
  --disable-test-time-ensemble True \
  --gbif-model-run-ids ca_a0.5_b0.5 ca_macrof1_a0.5_b0.5 ca_a0.75_b0.25 ca_macrof1_a0.75_b0.25 ca_a0.25_b0.75 ca_macrof1_a0.25_b0.75 ca_a1.0_b0.0 ca_macrof1_a1.0_b0.0 ca_a0.0_b1.0 ca_macrof1_a0.0_b1.0 \
  --gbif-models consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware
  