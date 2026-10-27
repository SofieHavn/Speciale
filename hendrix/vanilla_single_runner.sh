#!/bin/bash
#SBATCH --job-name=vanilla_single
#SBATCH --output=/home/wzp568/logs/vanilla_single_%j.out
#SBATCH --error=/home/wzp568/logs/vanilla_single_%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1

cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate

python -u src/modeling/runners/vanilla_single_runner.py \
    --environment hendrix \
    --domain insects\
    --num_workers 4 \
    --skip_training \
    --analyze \
    --test \
    --evaluate_at_epoch 25 \ 


