"""Rank candidate sequences using trained model — backward-compatible wrapper."""

from __future__ import annotations

import argparse
from pathlib import Path

from .evaluate import rank_candidates as _rank_candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="outputs/checkpoints/best.pt")
    parser.add_argument("--input", default="examples/candidates.csv")
    parser.add_argument("--out", default="outputs/ranked_candidates.csv")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    _rank_candidates(args.input, args.model, args.out, args.config)


if __name__ == "__main__":
    main()
