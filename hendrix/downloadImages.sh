#!/bin/bash

#SBATCH --job-name=gbif_full_download
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=2-00:00:00

#SBATCH --output=full_download_%j.out
#SBATCH --error=full_download_%j.err

# Always work from the directory where the job was submitted
cd "$SLURM_SUBMIT_DIR" || exit 1

# Load Python
module load python/3.9.9

# Activate the virtual environment
source .venv/bin/activate

# Run 
python downloadImages.py \
    --limit 100 \
    --batch_size 10000 \
    --thread_count 8 \
    --processes_count 1 \
    --occurrence /home/wzp568/insects/occurrences.csv \
    --multimedia /home/wzp568/insects/multimedia.txt \
    --output_folder /home/wzp568/image_full_dataset
