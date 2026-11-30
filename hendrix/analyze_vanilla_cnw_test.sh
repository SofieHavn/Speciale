#!/bin/bash
#SBATCH --job-name=analyze_vanilla_cnw
#SBATCH --output=analyze_vanilla_cnw_%j.out
#SBATCH --error=analyze_vanilla_cnw_%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:titanrtx:1

set -euo pipefail

cd /home/gdx888/Speciale
module load python/3.10.18
source .venv/bin/activate

python -u src/modeling/runners/vanilla_single_runner.py \
  --environment hendrix \
  --domain plants \
  --model vanilla \
  --num_workers 4 \
  --skip_training \
  --run-id vanilla_100_epochs \
  --analyze \
  --test