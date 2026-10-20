#!/bin/bash
#SBATCH --job-name=test_torch
#SBATCH --output=/home/wzp568/logs/test_torch_%j.out
#SBATCH --error=/home/wzp568/logs/test_torch_%j.err
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1

cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate

python -u - <<'PY'
import time

start = time.time()
print("Importing torch...", flush=True)
import torch
print(f"Torch OK: {time.time()-start:.1f}s", flush=True)

start = time.time()
print("Importing torchvision...", flush=True)
import torchvision
print(f"Torchvision OK: {time.time()-start:.1f}s", flush=True)

print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
PY