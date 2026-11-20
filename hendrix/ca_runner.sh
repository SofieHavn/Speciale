#!/bin/bash
#SBATCH --job-name=ca
#SBATCH --output=/home/wzp568/logs/ca_%j.out
#SBATCH --error=/home/wzp568/logs/ca_%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1

set -euo pipefail

cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain insects \
    --num_workers 4 \
    --epochs 100 \
    --early_stopping_metric hier_macro_f1 \
    --alpha-de 0.5 \
    --beta-in 0.5 \
    --disable-test-time-ensemble \
    --run-id ca_macrof1_a0.5_b0.5 \
    --test


