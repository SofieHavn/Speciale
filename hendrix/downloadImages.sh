#!/bin/bash

#SBATCH --job-name=download_images
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err

# Go explicitly to the directory where sbatch was submitted
cd "$SLURM_SUBMIT_DIR" || exit 1

echo "Working directory: $PWD"

# Load Python
module load python/3.9.9

# Activate environment located in this project
source .venv/bin/activate

# Run the program
python downloadImages.py \
    --occurrence "$PWD/occurrences.csv" \
    --multimedia "$PWD/multimedia.txt" \
    --output_folder "$PWD/images" \
    --thread_count 4 \
    --processes_count 4