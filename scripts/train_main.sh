#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python stage4/train.py \
  --config ./configs/fillgauss.yaml \
  --stage3_checkpoint ./checkpoints/stage3_init
