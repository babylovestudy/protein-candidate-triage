# Protein Candidate Triage

**A reproducible demo: predicting multiple functional properties of protein and peptide sequences using ESM-2 embeddings, interpretable biophysical features, and multi-task learning — with the goal of ranking candidates before wet-lab validation.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests: 34](https://img.shields.io/badge/tests-34%20passed-brightgreen.svg)](.)

---

## What this project is

Given a protein or peptide sequence, this project predicts three properties simultaneously:

1. **Antimicrobial activity** — whether the sequence is likely to kill bacteria
2. **Hemolytic risk** — whether it is likely to damage red blood cells (a common toxicity)
3. **Cell-penetrating ability** — whether it can cross cell membranes (useful for drug delivery)

It then computes a **therapeutic score** and **risk flags** to rank candidate sequences, simulating the kind of computational triage that happens in early-stage drug discovery before expensive wet-lab experiments.

## What this project is NOT

- It is NOT a validated drug discovery tool or developability predictor
- It does NOT use experimentally measured binding or activity data
- It does NOT claim to replace CADD, docking, or any established computational chemistry method
- The results are for demonstration and portfolio purposes only

---

## Quickstart — verified end-to-end path

This default path runs on CPU in ~3-5 minutes and is tested to work from a clean install:

```bash
# 1. Create environment
python -m venv .venv
source .venv/bin/activate          # or .venv\Scripts\activate on Windows

# 2. Install
pip install -e .

# 3. Run smoke-test pipeline (build dataset → train → evaluate → rank)
python scripts/run_pipeline.py --quick

# 4. Check outputs
#    outputs/checkpoints/best.pt     ← trained model
#    outputs/results.json             ← training metrics
#    outputs/figures/*.png            ← evaluation charts
#    outputs/ranked_candidates.csv    ← ranked candidate list

# 5. Run tests
pip install -e ".[dev]"
pytest
```

After training, you can re-rank candidates without re-training:

```bash
python -m protein_triage.evaluate --mode rank
```

---

## Repository structure

```text
protein-candidate-triage/
├── README.md
├── GUIDE_CN.md                       # Chinese guide (local only)
├── pyproject.toml
├── configs/
│   ├── default.yaml                  # Same as smoke.yaml (safe default)
│   ├── smoke.yaml                    # 80 seq, ESM-2 8M, CPU-friendly
│   └── full.yaml                     # 2691 seq, ESM-2 35M, needs GPU
├── src/protein_triage/
│   ├── config.py                     # YAML config loader
│   ├── utils.py                      # Device, seeding, checkpoint I/O
│   ├── data/
│   │   ├── curated.py                # Builds the curated peptide dataset
│   │   └── datasets.py               # PyTorch Dataset + DataLoader utilities
│   ├── features/
│   │   ├── biophysical.py            # 34-dim interpretable features
│   │   ├── esm_embeddings.py         # ESM-2 embedding extraction (frozen)
│   │   ├── esm_finetune.py           # ESM-2 adapter fine-tuning (experimental)
│   │   └── contact_prediction.py     # Contact map extraction (experimental)
│   ├── models/
│   │   ├── fusion.py                 # MultiTaskFusionModel + baselines
│   │   └── gnn.py                    # Lightweight residue-graph GNN
│   ├── train.py                      # Training loop (frozen embedding mode)
│   ├── train_finetune.py             # Fine-tuning training (experimental)
│   └── evaluate.py                   # Metrics, visualization, candidate ranking
├── scripts/
│   ├── run_pipeline.py               # End-to-end pipeline runner
│   └── download_data.py              # Download 2691-seq dataset from UniProt
├── tests/                            # 34 tests (features, models, pipeline, contact)
├── streamlit_app.py                  # Interactive demo (experimental)
├── examples/candidates.csv
└── outputs/                          # Generated outputs (tracked in git for reproducibility)
```

---

## Data

### Verified dataset (80 sequences — smoke/default config)

A curated set of biochemically characterized peptide sequences from published databases (APD3, DBAASP, CPPsite 2.0, Hemolytik):

| Source | Count | Description |
|---|---|---|
| Literature AMPs | 20 | Antimicrobial peptides (magainin, LL-37, cecropin, etc.) |
| Literature hemolytic | 15 | Hemolytic/cytolytic peptides (melittin, mastoparan, etc.) |
| Literature CPPs | 15 | Cell-penetrating peptides (TAT, penetratin, R9, etc.) |
| Negative controls | 20 | Non-functional protein fragments |
| Antibody CDR-H3 | 10 | Therapeutic antibody CDR loops (Herceptin, etc.) |
| **Total** | **80** | |

Each sequence carries 3 binary labels: `is_antimicrobial`, `is_hemolytic`, `is_cell_penetrating`.

### Experimental dataset (2,691 sequences — full config)

A larger dataset assembled from the literature set above plus 33 UniProt keyword queries (antimicrobial, toxin, enzyme, structural, signaling, etc.). Built by running:

```bash
python scripts/download_data.py
```

This dataset is NOT used in the verified smoke pipeline. It is provided for further experiments and needs a GPU to train on effectively.

**Note**: UniProt annotation labels are less reliable than experimentally validated labels from curated databases. Both positive and negative labels from UniProt should be considered noisy.

---

## Model

### Verified pipeline: frozen ESM-2 embeddings

```
ESM-2 (8M, frozen) → 320-dim embedding → MLP projector
Biophysical (34d)  → MLP projector            |
                                              ├→ Fusion MLP → 3 task heads
Contact features   → (experimental)  ---------/
```

- ESM-2 (`esm2_t6_8M_UR50D`) encodes each sequence into a 320-dim vector
- Biophysical features (hydrophobicity, charge, amino acid composition, etc.) provide an interpretable 34-dim representation
- A fusion MLP combines both and outputs three binary predictions
- Training uses BCEWithLogitsLoss with class-balanced weighting

**Baseline variants** (for ablation):
- ESM-only MLP (~132K params)
- Biophysical-only MLP (~17K params)
- Fusion (ESM + Biophysical, ~279K params)

### Experimental extensions (code exists, not verified in smoke pipeline)

*See [Experimental features](#experimental-features) section below.*

- **Adapter fine-tuning** (`esm_finetune.py`): Bottleneck adapters + top-2 layer unfreezing for ESM-2 35M. API verified, needs GPU for full training.
- **Contact prediction** (`contact_prediction.py`): Extracts inter-residue contact maps from ESM-2 attention patterns. 8 tests passing.
- **GNN** (`gnn.py`): Lightweight k-NN graph over residue embeddings with message passing. No PyG dependency.
- **Streamlit demo** (`streamlit_app.py`): Interactive web UI for single-sequence prediction.

---

## Verified results (smoke config, 80 sequences, ESM-2 8M)

All results below are from `outputs/results.json` and `outputs/ablation_results.json` — fully reproducible by running `python scripts/run_pipeline.py --quick`.

### Ablation comparison

| Model | Trainable params | Test AUROC | Test F1 |
|---|---|---|---|
| ESM-only MLP | 132,035 | **0.988** | 0.841 |
| Biophysical-only MLP | 17,123 | 0.864 | 0.819 |
| Fusion (ESM + Bio) | 278,563 | 0.938 | 0.802 |

### Per-task performance (Fusion model)

| Task | AUROC | Notes |
|---|---|---|
| Antimicrobial prediction | 0.926 | Good separation |
| Hemolytic risk prediction | 0.889 | Moderate; needs more data |
| Cell-penetrating prediction | 1.000 | Trivial on this test split |

### Key finding

ESM-2 embeddings alone outperform the biophysical baseline by a wide margin (0.988 vs 0.864), suggesting the language model captures biophysical properties (hydrophobicity, charge patterns) implicitly. The fusion model shows slightly lower test AUROC on this small dataset — likely due to increased model complexity with limited samples.

The biophysical-only model, at only 17K parameters, achieves a respectable 0.864 AUROC, confirming the predictive value of interpretable sequence features.

### Candidate ranking example (from `outputs/ranked_candidates.csv`)

| Candidate | Therapeutic | Adjusted | Risk |
|---|---|---|---|
| cand_006 | 0.665 | 0.665 | none |
| cand_001 (Herceptin CDR) | 0.665 | 0.665 | none |
| cand_007 (Cys/Pro-rich) | 0.667 | **0.517** | too_many_cys; repeat_risk |
| cand_002 (poly-Gly) | 0.333 | **0.183** | repeat_risk |

The ranking correctly penalizes sequences with biophysical red flags (many cysteines, repeats) and places known functional sequences (antibody CDRs) near the top.

---

## Limitations (please read before citing)

1. **Small verified dataset**: 80 sequences is a demonstration scale. The 0.988 AUROC reflects a 12-sequence test set and should not be interpreted as robust generalization.
2. **Label noise in negative set**: "Non-functional" peptides are protein fragments, not experimentally confirmed negatives.
3. **No cross-validation**: Results use a single 70/15/15 split. k-fold CV is deferred.
4. **Frozen 8M ESM-2**: The verified pipeline uses the smallest ESM-2 variant. Larger variants (35M, 150M) exist in the configs but have not been verified end-to-end in the current results.
5. **No wet-lab validation**: All predictions are computational. The therapeutic score is a heuristic, not calibrated against any experimental assay.
6. **Antibody coverage is minimal**: Only CDR-H3 sequences; full VH+VL domains would be needed for industrial relevance.
7. **Toy instability proxy**: The instability index is a simple heuristic, not the Guruprasad et al. (1990) biochemical index.
8. **Contact prediction is structural hints only**: Does not replace AlphaFold/ESMFold for accurate 3D modeling.

---

## Experimental features

These modules are implemented and have passing tests, but are NOT part of the verified smoke pipeline. They are included to show technical range and for further experimentation on GPU hardware:

### 1. Adapter fine-tuning (`src/protein_triage/features/esm_finetune.py`)

Code for fine-tuning ESM-2 with bottleneck adapters. The API has been verified (forward pass + gradient flow), but full training on the 2691-sequence dataset requires a GPU.

```bash
# Needs GPU — not expected to complete on CPU
python -m protein_triage.train_finetune --config configs/full.yaml
```

With the 35M model: ~18% of parameters trainable (6.3M/34M), adapter dim=64, top-2 layers unfrozen.

### 2. Contact prediction (`src/protein_triage/features/contact_prediction.py`)

Extracts inter-residue contact maps from ESM-2's built-in contact prediction head. Provides a 6-dim structural feature vector. 8 tests passing.

### 3. Streamlit demo (`streamlit_app.py`)

Interactive web UI for single-sequence prediction. Requires a trained model checkpoint.

```bash
pip install streamlit
streamlit run streamlit_app.py
```

### 4. Large-scale dataset builder (`scripts/download_data.py`)

Fetches 2,691 peptide sequences from UniProt REST API using 33 keyword queries plus curated literature data.

---

## Config reference

| Config | Dataset | ESM-2 model | Training | Hardware |
|---|---|---|---|---|
| `smoke.yaml` (default) | 80 seq | 8M (320d) | Frozen embeddings | CPU, ~3-5 min |
| `full.yaml` | 2,691 seq | 35M (480d) | Adapter fine-tuning | GPU recommended |

```bash
# Quick demo (smoke config)
python scripts/run_pipeline.py --quick

# Use full config for training
python scripts/run_pipeline.py --config configs/full.yaml --mode train
```

---

## Development

```bash
pip install -e ".[dev]"
pytest                            # 34 tests
python scripts/run_pipeline.py --quick   # End-to-end smoke test
```

---

## Related

- **Chinese guide** (local only): `GUIDE_CN.md` — comprehensive background, prerequisite knowledge, biological/algorithm abbreviations, interview talking points
- **GitHub**: [github.com/babylovestudy/protein-candidate-triage](https://github.com/babylovestudy/protein-candidate-triage)

---

## License

MIT License. See LICENSE for details.
