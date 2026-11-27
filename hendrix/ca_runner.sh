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
    --alpha_de 0.5 \
    --beta_in 0.5 \
    --run-id ca_a0.5_b0.5 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain plants \
    --num_workers 4 \
    --skip-training \
    --alpha_de 1.0 \
    --beta_in 0.0 \
    --run-id ca_a1.0_b0.0 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain plants \
    --num_workers 4 \
    --skip-training \
    --alpha_de 0.0 \
    --beta_in 1.0 \
    --run-id ca_a0.0_b1.0 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain plants \
    --num_workers 4 \
    --skip-training \
    --alpha_de 0.75 \
    --beta_in 0.25 \
    --run-id ca_a0.75_b0.25 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain plants \
    --num_workers 4 \
    --skip-training \
    --alpha_de 0.25 \
    --beta_in 0.75 \
    --run-id ca_a0.25_b0.75 \
    --test

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain plants \
    --num_workers 4 \
    --skip-training \
    --alpha_de 0.25 \
    --beta_in 0.75 \
    --run-id ca_a0.25_b0.75 \
    --test