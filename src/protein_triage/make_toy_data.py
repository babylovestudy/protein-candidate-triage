from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from .data import write_dataframe
from .features import risk_flags


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
BALANCED_WEIGHTS = {
    "A": 0.08, "C": 0.02, "D": 0.05, "E": 0.06, "F": 0.03,
    "G": 0.07, "H": 0.02, "I": 0.05, "K": 0.06, "L": 0.08,
    "M": 0.02, "N": 0.04, "P": 0.05, "Q": 0.04, "R": 0.06,
    "S": 0.08, "T": 0.06, "V": 0.07, "W": 0.01, "Y": 0.03,
}


def sample_sequence(length: int, rng: random.Random, risky: bool) -> str:
    if risky:
        mode = rng.choice(["hydrophobic", "cys", "repeat", "long"])
        if mode == "hydrophobic":
            alphabet = "AILMFWVY" * 4 + AMINO_ACIDS
            return "".join(rng.choice(alphabet) for _ in range(length))
        if mode == "cys":
            alphabet = "CCCPPGG" + AMINO_ACIDS
            return "".join(rng.choice(alphabet) for _ in range(length))
        if mode == "repeat":
            motif = rng.choice(["AAAA", "GGGG", "PPPP", "VVVV"])
            seq = "".join(rng.choice(AMINO_ACIDS) for _ in range(max(1, length - 12)))
            pos = rng.randrange(0, len(seq))
            return (seq[:pos] + motif * 3 + seq[pos:])[:length]
        length = rng.randint(145, 190)
    aas = list(BALANCED_WEIGHTS)
    weights = [BALANCED_WEIGHTS[aa] for aa in aas]
    return "".join(rng.choices(aas, weights=weights, k=length))


def make_dataset(n: int = 480, seed: int = 7) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        risky = i >= n // 2
        length = rng.randint(10, 130)
        seq = sample_sequence(length, rng, risky=risky)
        flags = risk_flags(seq)
        label = 1.0 if flags == ["none"] or (len(flags) == 1 and flags[0] in {"instability_proxy_high"}) else 0.0
        rows.append(
            {
                "sequence_id": f"toy_{i:04d}",
                "sequence": seq,
                "developability_label": label,
                "synthetic_risk_flags": ";".join(flags),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/toy_sequences.csv")
    parser.add_argument("--n", type=int, default=480)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    df = make_dataset(args.n, args.seed)
    write_dataframe(df, Path(args.out))
    print(f"wrote {len(df)} toy sequences to {args.out}")
    print(df["developability_label"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()

