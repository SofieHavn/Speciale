#!/bin/bash
#SBATCH --job-name=ca
#SBATCH --output=ca_%j.out
#SBATCH --error=ca_%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1

cd /home/gdx888/Speciale

module load python/3.10.18
source .venv/bin/activate

python -u src/modeling/runners/ca_runner.py \
    --environment hendrix \
    --domain plants \
    --num_workers 4 \
    --epochs 100 \
    --resume_epoch 45 \
    --run-id ca_100_epochs \
    --analyze \
    --test \


