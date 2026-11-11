#!/bin/bash
#SBATCH --job-name=vanilla_small
#SBATCH --output=/home/wzp568/logs/vanilla_small_%j.out
#SBATCH --error=/home/wzp568/logs/vanilla_small_%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1

cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate

python -u src/modeling/runners/vanilla_single_runner.py \
    --environment hendrix \
    --domain insects \
    --model vanilla_small \
    --num_workers 4 \
    --resume_epoch 20 \
    --epochs 100 \
    --run-id small_100_epochs \
    --analyze \
    --test \


