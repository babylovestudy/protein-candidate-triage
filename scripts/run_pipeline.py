#!/usr/bin/env python
"""Complete pipeline: build dataset → train → ablate → evaluate → rank candidates.

Usage:
    python scripts/run_pipeline.py [--mode all|train|eval|rank]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from protein_triage.config import resolve_config
from protein_triage.data.curated import load_curated_dataset, print_dataset_stats
from protein_triage.train import train, train_baselines
from protein_triage.evaluate import run_evaluation, rank_candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="Path to YAML config")
    parser.add_argument(
        "--mode", choices=["all", "train", "ablate", "eval", "rank"],
        default="all",
    )
    parser.add_argument(
        "--candidates", default="examples/candidates.csv",
    )
    args = parser.parse_args()

    cfg = resolve_config(args.config)
    cfg.setdefault("output", {})
    cfg["output"].setdefault("model_dir", "outputs/checkpoints")
    cfg["output"].setdefault("results_dir", "outputs")
    cfg["output"].setdefault("figure_dir", "outputs/figures")
    cfg["data"].setdefault("dataset_path", "data/processed/property_dataset.csv")

    dataset_path = cfg["data"]["dataset_path"]

    # ---- Build dataset ----
    print("\n" + "=" * 60)
    print("STEP 1: Building curated peptide dataset")
    print("=" * 60)
    df = load_curated_dataset(output_path=dataset_path, seed=cfg["data"]["seed"])
    print_dataset_stats(df)

    if args.mode in ("train", "all"):
        print("\n" + "=" * 60)
        print("STEP 2: Training fusion model")
        print("=" * 60)
        train(config=cfg)

        print("\n" + "=" * 60)
        print("STEP 3: Ablation study (ESM-only vs Biophysical-only vs Fusion)")
        print("=" * 60)
        train_baselines(config=cfg)

    if args.mode in ("eval", "all"):
        print("\n" + "=" * 60)
        print("STEP 4: Evaluation & visualizations")
        print("=" * 60)
        run_evaluation(config_path=args.config)

    if args.mode in ("rank", "all"):
        print("\n" + "=" * 60)
        print("STEP 5: Candidate ranking")
        print("=" * 60)
        mp = cfg["output"]["model_dir"] + "/best.pt"
        if Path(mp).exists():
            rank_candidates(args.candidates, mp, "outputs/ranked_candidates.csv", args.config)
        else:
            print(f"No model found at {mp}; skipping ranking.")

    print("\n" + "=" * 60)
    print("Pipeline complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
