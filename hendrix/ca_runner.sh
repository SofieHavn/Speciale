#!/bin/bash
#SBATCH --job-name=ca
#SBATCH --output=/home/wzp568/logs/ca_%j.out
#SBATCH --error=/home/wzp568/logs/ca_%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:titanrtx:1

set -euo pipefail

cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain insects \
    --num_workers 4 \
    --skip-training \
    --alpha-de 0.25 \
    --beta-in 0.75 \
    --run-id ca_a0.25_b0.75 \
    --disable-test-time-ensemble \
    --analyze \
    --test

