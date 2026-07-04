#!/bin/bash
# Run the full pipeline locally (baseline reproduction + structure-aware benchmark).
# Activate your Python environment first (see requirements.txt).
set -e

# Install the package in editable mode to ensure local changes are picked up.
echo "Installing package in editable mode..."
python -m pip install -e .

echo "========================================================"
echo "Running FedALA reproduction (baseline)"
echo "========================================================"
python run_reproduction.py

echo "========================================================"
echo "Running structure-aware FedALA (3 options + DP)"
echo "========================================================"
python run_fedala_sa.py

echo "All experiments completed."
