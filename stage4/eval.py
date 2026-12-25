#!/usr/bin/env python3
"""Evaluate FillGauss main-experiment generations."""
from __future__ import annotations

import argparse
import json
import os
import sys

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _root)
sys.path.append(os.path.join(_root, "audioldm_eval"))

import torch
import torch.multiprocessing

torch.multiprocessing.set_sharing_strategy("file_system")

from stage4.physics_metrics import (
    evaluate_directories,
    extract_physical_core,
    print_physical_core,
    save_physics_results,
)


def run_perceptual_metrics(generated_dir: str, gt_dir: str, device: str, limit_num=None):
    from audioldm_eval import EvaluationHelper

    evaluator = EvaluationHelper(16000, torch.device(device))
    return evaluator.main(generated_dir, gt_dir, limit_num=limit_num)


def main():
    parser = argparse.ArgumentParser(description="FillGauss evaluation: FAD/KL/IS + MR-STFT")
    parser.add_argument("--generated_dir", type=str, required=True)
    parser.add_argument("--gt_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--k_peaks", type=int, default=3, help="Top-K modal peaks")
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--limit_num", type=int, default=None)
    parser.add_argument("--skip_perceptual", action="store_true")
    parser.add_argument("--skip_physics", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir or args.generated_dir
    os.makedirs(output_dir, exist_ok=True)

    results = {"generated_dir": args.generated_dir, "gt_dir": args.gt_dir}

    if not args.skip_perceptual:
        print("=== Perceptual metrics (FAD / KL / IS) ===")
        perceptual = run_perceptual_metrics(
            args.generated_dir, args.gt_dir, args.device, limit_num=args.limit_num
        )
        results["perceptual"] = perceptual
        with open(os.path.join(output_dir, "perceptual_metrics.json"), "w") as f:
            json.dump(perceptual, f, indent=2)
        print(
            f"FAD={perceptual.get('frechet_audio_distance', float('nan')):.5f}  "
            f"KL={perceptual.get('kullback_leibler_divergence_sigmoid', float('nan')):.5f}  "
            f"IS={perceptual.get('inception_score_mean', float('nan')):.5f}"
        )

    if not args.skip_physics:
        print("\n=== Spectral metrics ===")
        df, physics_summary = evaluate_directories(
            args.generated_dir,
            args.gt_dir,
            k_peaks=args.k_peaks,
            sr=args.sr,
            limit=args.limit_num,
        )
        results["physics"] = physics_summary
        results["physics_core"] = extract_physical_core(physics_summary)
        save_physics_results(df, physics_summary, output_dir)
        print_physical_core(physics_summary)

    with open(os.path.join(output_dir, "eval_summary.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nSaved -> {output_dir}")


if __name__ == "__main__":
    main()
