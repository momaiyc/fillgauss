#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python stage4/infer.py \
  --model_path ./checkpoints/fillgauss/epoch_80 \
  --config ./configs/fillgauss.yaml \
  --input ./data/inside-fill/inside_val_object.json \
  --output_dir ./outputs/inference/fillgauss
