#!/usr/bin/env python
"""End-to-end pipeline: build dataset, train, evaluate, rank candidates.

Quick demo (CPU, ~3-5 min):
    python scripts/run_pipeline.py --quick

Step-by-step:
    python scripts/run_pipeline.py --mode train    # train model
    python scripts/run_pipeline.py --mode eval     # evaluate & visualize
    python scripts/run_pipeline.py --mode rank     # rank candidates

Full experiment (needs GPU):
    python scripts/run_pipeline.py --config configs/full.yaml --mode train
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from protein_triage.config import resolve_config
from protein_triage.data.curated import load_curated_dataset, print_dataset_stats
from protein_triage.train import train, train_baselines
from protein_triage.evaluate import run_evaluation, rank_candidates


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Protein Candidate Triage — end-to-end pipeline"
    )
    parser.add_argument(
        "--config", default=None,
        help="Path to YAML config (default: configs/smoke.yaml)",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Run quick demo: build dataset + train + eval + rank (CPU, ~3-5 min)",
    )
    parser.add_argument(
        "--mode", choices=["all", "train", "ablate", "eval", "rank"],
        default="all",
        help="Which step(s) to run",
    )
    parser.add_argument(
        "--candidates", default="examples/candidates.csv",
    )
    args = parser.parse_args()

    # In --quick mode, always use smoke config and run everything
    if args.quick:
        args.config = args.config or "configs/smoke.yaml"
        args.mode = "all"

    cfg = resolve_config(args.config)
    cfg.setdefault("output", {})
    cfg["output"].setdefault("model_dir", "outputs/checkpoints")
    cfg["output"].setdefault("results_dir", "outputs")
    cfg["output"].setdefault("figure_dir", "outputs/figures")
    cfg["data"].setdefault("dataset_path", "data/processed/property_dataset.csv")

    dataset_path = cfg["data"]["dataset_path"]
    model_path = cfg["output"]["model_dir"] + "/best.pt"

    # ---- Step 1: Build dataset ----
    print("\n" + "=" * 60)
    print("STEP 1: Building curated dataset")
    print("=" * 60)
    df = load_curated_dataset(output_path=dataset_path, seed=cfg["data"]["seed"])
    print_dataset_stats(df)

    # ---- Step 2: Train ----
    if args.mode in ("train", "all") or not Path(model_path).exists():
        if args.mode in ("rank", "eval"):
            print(
                "\n[NOTE] No trained model found at %s.\n"
                "  Run first: python scripts/run_pipeline.py --quick\n"
                "  This will train a model in ~3-5 min on CPU." % model_path
            )
            return

        print("\n" + "=" * 60)
        print("STEP 2: Training fusion model")
        print("=" * 60)
        train(config=cfg)

        print("\n" + "=" * 60)
        print("STEP 3: Ablation study (ESM-only vs Biophysical-only vs Fusion)")
        print("=" * 60)
        train_baselines(config=cfg)

    # ---- Step 4: Evaluate ----
    if args.mode in ("eval", "all"):
        print("\n" + "=" * 60)
        print("STEP 4: Evaluation & visualizations")
        print("=" * 60)
        if Path(model_path).exists():
            run_evaluation(config_path=args.config, model_path=model_path)
        else:
            print("No trained model. Run with --quick first.")

    # ---- Step 5: Rank ----
    if args.mode in ("rank", "all"):
        print("\n" + "=" * 60)
        print("STEP 5: Candidate ranking")
        print("=" * 60)
        if Path(model_path).exists():
            rank_candidates(
                args.candidates, model_path,
                "outputs/ranked_candidates.csv", args.config,
            )
        else:
            print("No trained model. Run with --quick first.")

    print("\n" + "=" * 60)
    print("Pipeline done. Output files:")
    print("  outputs/checkpoints/best.pt     — trained model")
    print("  outputs/results.json             — training metrics")
    print("  outputs/ablation_results.json    — ablation comparison")
    print("  outputs/figures/*.png            — evaluation charts")
    print("  outputs/ranked_candidates.csv    — ranked candidate list")
    print("=" * 60)


if __name__ == "__main__":
    main()
