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
python main.py --experiment reproduce

echo "========================================================"
echo "Running structure-aware FedALA (3 options + DP)"
echo "========================================================"
python main.py --experiment structure_aware

echo "All experiments completed."
