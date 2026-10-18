#!/bin/bash
#SBATCH --job-name=fedala_repro
#SBATCH --output=slurm_repro_%j.out
#SBATCH --error=slurm_repro_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
# Adjust the partition/qos to match your cluster.
#SBATCH --partition=gpu

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_JOB_NODELIST"
echo "Date: $(date)"

# Run from the directory the job was submitted from.
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# Activate your Python environment here (see requirements.txt).

# Install the package in editable mode so local changes are picked up.
python -m pip install -e .

echo "Starting vanilla FedALA reproduction..."
python main.py --experiment reproduce

echo "Done."
