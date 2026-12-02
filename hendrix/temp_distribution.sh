#!/bin/bash
#SBATCH --job-name=ca_logits
#SBATCH --output=ca_logits_%j.out
#SBATCH --error=ca_logits_%j.err
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:titanrtx:1

set -euo pipefail

cd /home/gdx888/Speciale
module load python/3.10.18
source .venv/bin/activate

python -u src/modeling/runners/ca_runner.py \
  --environment hendrix \
  --domain plants \
  --run-id ca_a0.25_b0.75 \
  --skip-training \
  --test \
  --analyze