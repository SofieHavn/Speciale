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

# True selects raw CA results; False selects test-time ensemble results.
# Change the save name when generating a different table.
python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --domain insects \
  --dataset val \
  --gbif-model-run-ids 100_epochs spicy_100_epochs ca_100_epochs \
  --gbif-models vanilla_single simple_hierarchical consistency_aware \
  --disable-test-time-ensemble False \
  --save_name val_model_comparison_archs

python -u src/modeling/plotting/tables.py \
  --results_dir /home/wzp568/insects/analysis_results \
  --output_dir /home/wzp568/insects/analysis_results/plots/insects \
  --domain insects \
  --dataset val \
  --gbif-model-run-ids vanilla_100_epochs small_100_epochs \
  --gbif-models vanilla_single vanilla_single_small \
  --disable-test-time-ensemble False \
  --save_name low_res_model_comparison