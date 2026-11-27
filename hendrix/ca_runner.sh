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
    --skip-training \
    --alpha-de 0.5 \
    --beta-in 0.5 \
    --run-id ca_a0.5_b0.5 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain insects \
    --num_workers 4 \
    --skip-training \
    --alpha-de 1.0 \
    --beta-in 0.0 \
    --run-id ca_a1.0_b0.0 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain insects \
    --num_workers 4 \
    --skip-training \
    --alpha-de 0.0 \
    --beta-in 1.0 \
    --run-id ca_a0.0_b1.0 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain insects \
    --num_workers 4 \
    --skip-training \
    --alpha-de 0.75 \
    --beta-in 0.25 \
    --run-id ca_a0.75_b0.25 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain insects \
    --num_workers 4 \
    --skip-training \
    --alpha-de 0.25 \
    --beta-in 0.75 \
    --run-id ca_a0.25_b0.75 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain insects \
    --num_workers 4 \
    --skip-training \
    --alpha-de 0.25 \
    --beta-in 0.75 \
    --run-id ca_a0.25_b0.75 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain insects \
    --num_workers 4 \
    --skip-training \
    --alpha-de 0.0 \
    --beta-in 1.0 \
    --early-stopping-criterion hier_macro_f1 \
    --run-id ca_macrof1_a0.0_b1.0 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain insects \
    --num_workers 4 \
    --skip-training \
    --alpha-de 0.0 \
    --beta-in 1.0 \
    --disable-test-time-ensemble \
    --early-stopping-criterion hier_macro_f1 \
    --run-id ca_macrof1_a0.0_b1.0 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain insects \
    --num_workers 4 \
    --skip-training \
    --alpha-de 0.5 \
    --beta-in 0.5 \
    --disable-test-time-ensemble \
    --early-stopping-criterion hier_macro_f1 \
    --run-id ca_macrof1_a0.5_b0.5 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain insects \
    --num_workers 4 \
    --skip-training \
    --alpha-de 1.0 \
    --beta-in 0.0 \
    --disable-test-time-ensemble \
    --early-stopping-criterion hier_macro_f1 \
    --run-id ca_macrof1_a1.0_b0.0 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain insects \
    --num_workers 4 \
    --skip-training \
    --alpha-de 0.0 \
    --beta-in 1.0 \
    --early-stopping-criterion hier_macro_f1 \
    --run-id ca_macrof1_a0.0_b1.0 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain insects \
    --num_workers 4 \
    --skip-training \
    --alpha-de 0.5 \
    --beta-in 0.5 \
    --early-stopping-criterion hier_macro_f1 \
    --run-id ca_macrof1_a0.5_b0.5 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain insects \
    --num_workers 4 \
    --skip-training \
    --alpha-de 1.0 \
    --beta-in 0.0 \
    --early-stopping-criterion hier_macro_f1 \
    --run-id ca_macrof1_a1.0_b0.0 \
    --test