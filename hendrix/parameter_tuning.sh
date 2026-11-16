#!/bin/bash
#SBATCH --job-name=ca_parameter_tuning
#SBATCH --output=/home/%u/logs/ca_parameter_tuning_%j.out
#SBATCH --error=/home/%u/logs/ca_parameter_tuning_%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1

set -euo pipefail

cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate

configs=(
    "0.5 0.5"
    "1.0 0.0"
    "0.0 1.0"
    "0.75 0.25"
    "0.25 0.75"
)

for config in "${configs[@]}"; do
    read alpha beta <<< "$config"

    run_id="ca_a${alpha}_b${beta}"

    python src/modeling/runners/ca_runner.py \
        --environment hendrix \
        --domain insects \
        --epochs 100 \
        --disable-test-time-ensemble \
        --alpha-de "$alpha" \
        --beta-in "$beta" \
        --run-id "$run_id" \
        --analyze \
        --test 
done

