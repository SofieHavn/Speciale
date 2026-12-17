#!/bin/bash
#SBATCH --job-name=vanilla_small
#SBATCH --output=vanilla_small_%j.out
#SBATCH --error=vanilla_small_%j.err
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:titanrtx:1

cd /home/gdx888/Speciale

module load python/3.10.18
source .venv/bin/activate

python -u src/modeling/runners/vanilla_single_runner.py \
    --environment hendrix \
    --domain plants \
    --model vanilla_small \
    --num_workers 4 \
    --skip-training \
    --run-id small_100_epochs \
    --analyze \
    --test \


