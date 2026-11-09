#!/bin/bash
#SBATCH --job-name=vanilla_single
#SBATCH --output=/home/wzp568/logs/vanilla_single_%j.out
#SBATCH --error=/home/wzp568/logs/vanilla_single_%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1

cd /home/gdx888/Speciale

module load python/3.10.18
source .venv/bin/activate

python -u src/modeling/runners/vanilla_single_runner.py \
    --environment hendrix \
    --domain plants \
    --model vanilla \
    --num_workers 4 \
    --epochs 1 \
    --run-id spicy_1_epochs \
    --analyze \
    --test \


