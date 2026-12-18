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

 echo "Early stopping"
  python -u src/modeling/plotting/tables.py \
    --results_dir /home/gdx888/plants/analysis_results \
    --output_dir /home/gdx888/plants/analysis_results/plots/plants \
    --domain plants \
    --dataset val \
    --gbif-model-run-ids ca_a0.5_b0.5 ca_macrof1_a0.5_b0.5 ca_a0.75_b0.25 ca_macrof1_a0.75_b0.25 ca_a0.25_b0.75 ca_macrof1_a0.25_b0.75 ca_a1.0_b0.0 ca_macrof1_a1.0_b0.0 ca_a0.0_b1.0 ca_macrof1_a0.0_b1.0 \
    --gbif-models consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware consistency_aware \
    --disable-test-time-ensemble True \
    --save_name val_ca_early_stopping_raw\
    --include-criterion