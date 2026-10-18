#!/bin/bash
#SBATCH --job-name=fedala_sa
#SBATCH --output=slurm_sa_%j.out
#SBATCH --error=slurm_sa_%j.err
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

# Activate your Python environment here, e.g.:
#   source .venv/bin/activate
# or load a module and use `python -m venv`. See requirements.txt.

# Install the package in editable mode so local changes are picked up.
python -m pip install -e .

echo "Starting structure-aware FedALA benchmark (3 options + DP)..."
python main.py --experiment structure_aware

echo "Done."
