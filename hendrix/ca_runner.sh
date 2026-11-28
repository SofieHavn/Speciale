#!/bin/bash
#SBATCH --job-name=ca
#SBATCH --output=ca_%j.out
#SBATCH --error=ca_%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:1

set -euo pipefail

cd /home/gdx888/Speciale

module load python/3.10.18
source .venv/bin/activate

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain plants \
    --num_workers 4 \
    --skip-training \
    --alpha-de 0.0 \
    --beta-in 1.0 \
    --disable-test-time-ensemble \
    --early-stopping-metric hier_macro_f1 \
    --run-id ca_macrof1_a0.0_b1.0 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain plants \
    --num_workers 4 \
    --skip-training \
    --alpha-de 0.5 \
    --beta-in 0.5 \
    --disable-test-time-ensemble \
    --early-stopping-metric hier_macro_f1 \
    --run-id ca_macrof1_a0.5_b0.5 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain plants \
    --num_workers 4 \
    --skip-training \
    --alpha-de 1.0 \
    --beta-in 0.0 \
    --disable-test-time-ensemble \
    --early-stopping-metric hier_macro_f1 \
    --run-id ca_macrof1_a1.0_b0.0 \
    --test
