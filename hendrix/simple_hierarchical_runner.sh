#!/bin/bash
#SBATCH --job-name=simple_hier
#SBATCH --output=simple_hier%j.out
#SBATCH --error=simple_hier%j.err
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
    --model spicy \
    --skip_training \
    --run-id vanilla_100_epochs \
    --analyze \
    --test 



