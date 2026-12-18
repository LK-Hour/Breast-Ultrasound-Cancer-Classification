#!/usr/bin/env bash
# Runs every step in order (~1.5-2 hours on an 8-core CPU with a GTX 1650).
set -euo pipefail
cd "$(dirname "$0")/.."
for s in 01_prepare_data 02_extract_features 03_compare_classical_models 04_pca_and_learning_curves \
         05_finetune_cnn 06_clustering 07_gradcam_error_analysis 08_final_comparison; do
  echo "=== $s"
  uv run python "scripts/$s.py"
done
