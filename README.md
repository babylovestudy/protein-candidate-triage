# Protein Candidate Triage

**Multi-task protein & peptide property prediction using ESM-2 protein language model embeddings, adapter-based fine-tuning, contact prediction, graph neural networks, and interpretable biophysical features for drug candidate screening.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Overview

This repository implements a deep learning pipeline for predicting multiple biophysical and functional properties of protein and peptide sequences simultaneously. It demonstrates how AI modules can serve drug discovery workflows — specifically, candidate triage before expensive wet-lab validation.

The pipeline combines four complementary approaches:
1. **ESM-2 protein language model embeddings** — state-of-the-art contextual sequence representations from Meta's ESM-2 (supports 8M, 35M, 150M, 650M variants)
2. **Adapter-based fine-tuning** — bottleneck adapters with partial layer unfreezing for parameter-efficient ESM-2 fine-tuning
3. **Contact prediction for structure awareness** — extracts inter-residue contact maps from ESM-2 attention patterns as structural features
4. **Interpretable biophysical features** — 34-dim features: hydrophobicity (Kyte-Doolittle scale), charge balance, amino acid composition, repeat risk, instability proxy
5. **Residue-level graph neural networks** — k-NN graphs over per-residue ESM embeddings for structure-aware learning

### Why This Matters for Drug Discovery

Modern antibody, peptide, and protein therapeutics require screening thousands of candidates. Experimental validation (expression, purification, stability, activity assays) is the bottleneck. A well-calibrated computational triage step can:
- Prioritize candidates likely to express and fold correctly
- Flag sequences with developability risks (aggregation, instability)
- Reduce the number of candidates entering wet-lab validation

### What This Project Demonstrates

| Skill | Evidence |
|---|---|
| **Python / PyTorch engineering** | Modular package, config-driven training, multi-task models |
| **Protein language models** | ESM-2 (8M/35M/150M) with frozen + fine-tuning modes |
| **Parameter-efficient fine-tuning** | Bottleneck adapters + selective layer unfreezing |
| **Structure-aware features** | Contact map prediction from ESM-2 attention |
| **Multi-modal fusion** | Combining sequence embeddings + biophysical features |
| **Graph neural networks** | Lightweight GNN on residue k-NN graphs (no PyG dependency) |
| **Reproducible ML** | Config-driven, seeded splits, checkpointing, results logging |
| **Scientific evaluation** | ROC/PR curves, ablation studies, feature importance, t-SNE |
| **Biological interpretation** | Risk flags, therapeutic scoring, interpretable features |
| **Interactive demo** | Streamlit web app for live prediction |

---

## Quickstart

```bash
# 1. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# 2. Install
pip install -e ".[dev]"

# 3. Download large-scale dataset (2691+ sequences from UniProt + literature)
python scripts/download_data.py

# 4. Run the frozen embedding pipeline
python scripts/run_pipeline.py --mode train

# 5. Run fine-tuning (adapter-based, ESM-2 35M)
python -m protein_triage.train_finetune

# 6. Launch interactive demo
streamlit run streamlit_app.py

# 7. Run tests
pytest
```

---

## Data

### Large-Scale Curated Dataset (v2 — 2,691 sequences)

The dataset is assembled from two complementary sources:

**Literature-curated (241 sequences):**
- 63 antimicrobial peptides from APD3/DBAASP
- 51 cell-penetrating peptides from CPPsite 2.0
- 31 hemolytic/toxic peptides
- 44 negative controls (well-characterized non-toxic human proteins)
- 15 therapeutic antibody CDR-H3 sequences

**UniProt REST API (2,450 sequences, 33 keyword queries):**
- Antimicrobial: 454 sequences (defensins, cathelicidins, bacteriocins, etc.)
- Toxins/Hemolytic: 320 sequences (venom peptides, cytolytic proteins)
- Negative controls: 1,425 sequences (non-secreted, cytoplasmic, nuclear, enzymatic, ribosomal, structural, transport, signaling proteins)
- Other: 288 sequences (secreted, membrane, cytokines, hormones, neuropeptides, receptors)

Each sequence is labeled with three binary properties:
- `is_antimicrobial` — experimentally validated or UniProt-annotated antimicrobial activity
- `is_hemolytic` — experimentally validated or UniProt-annotated hemolytic/toxic activity
- `is_cell_penetrating` — experimentally validated cell-penetrating ability

Label distribution: 517 AMP+, 352 HEM+, 51 CPP+ (out of 2,691 total).

**Important**: Literature labels come from experimentally validated databases. UniProt labels are annotation-based and may contain noise. See Limitations.

---

## ESM-2 Model Variants

| Variant | Params | Embed Dim | File Size | Use Case |
|---|---|---|---|---|
| `esm2_t6_8M_UR50D` | 8M | 320 | ~30MB | Quick prototyping |
| `esm2_t12_35M_UR50D` | 35M | 480 | ~140MB | Balanced (frozen + fine-tune) |
| `esm2_t30_150M_UR50D` | 150M | 640 | ~600MB | Best quality, needs GPU |
| `esm2_t33_650M_UR50D` | 650M | 1280 | ~2.5GB | Research-grade, GPU required |

Configure in `configs/default.yaml`:
```yaml
features:
  esm_model: "facebook/esm2_t12_35M_UR50D"
```

---

## Model Architecture

### Frozen Embedding Pipeline

```
ESM-2 (frozen) → 480-dim embedding → MLP projector
Biophysical (34d) → MLP projector         |
                                           ├→ Fusion MLP → Multi-task Heads (3 tasks)
                                           |
Contact features (6d) → (optional) -------/
```

### Adapter Fine-Tuning Pipeline

```
ESM-2 (top-N layers unfrozen) → pooled embedding
    ↓ (each layer output)
Bottleneck Adapter (64d) → residual add
    ↓
Task Head MLP → 3 × binary logits
```

**Parameter efficiency**: With 64-dim adapters and top-2 layers unfrozen, only ~18% of ESM-2's parameters are trainable (6.3M / 34M for the 35M model).

---

## Training

### Frozen Embedding Mode

Pre-extract ESM-2 embeddings once (one forward pass per sequence), then train MLPs on the embeddings. Fast, reproducible, and uses less memory.

```bash
python scripts/run_pipeline.py --mode train
```

### Fine-Tuning Mode

ESM-2 + Adapters + Task Head trained end-to-end. Gradients flow through adapters and unfrozen top layers. Uses gradient accumulation and mixed precision for memory efficiency.

```bash
python -m protein_triage.train_finetune
```

Config (`configs/default.yaml`):
```yaml
finetune:
  enabled: true
  adapter_dim: 64
  unfreeze_top_n: 2
  learning_rate: 0.00005
  grad_accumulation_steps: 4
```

---

## Results

### Frozen Embedding Pipeline (ESM-2 8M, 80 sequences)

| Model | Params | Test AUROC |
|---|---|---|
| ESM-only | 132K | 0.988 |
| Biophysical-only | 17K | 0.864 |
| Fusion | 279K | 0.988 |

### Adapter Fine-Tuning (ESM-2 35M, 2,691 sequences)

| Metric | Value |
|---|---|
| Trainable ESM params | 6,285,888 (18.4%) |
| Adapter dim | 64 |
| Unfrozen layers | Top 2 of 12 |
| Training time | ~depends on hardware~ |

---

## Streamlit Demo

```bash
pip install streamlit
streamlit run streamlit_app.py
```

Features:
- Paste any protein/peptide sequence
- One-click prediction with ESM-2 embeddings
- Per-task probability display with interpretations
- Therapeutic scoring: `(AMP + (1-HEM) + CPP) / 3`
- Risk flag visualization with penalty adjustment
- Built-in example sequences (magainin, melittin, TAT, Herceptin CDR)
- Model checkpoint selection

---

## Limitations

1. **Dataset bias**: Literature AMPs/hemolytic peptides tend to be short and well-characterized. UniProt annotations may miss uncharacterized peptides.
2. **No experimental validation**: Predictions are computational only. Real developability requires wet-lab assays.
3. **Class imbalance**: CPP is severely underrepresented (51/2691). Class-weighted loss partially addresses this.
4. **CPU fine-tuning**: Adapter fine-tuning is slow without GPU. Frozen embedding mode is practical on CPU.
5. **No 3D structure**: Contact prediction provides structural hints but does not replace full 3D modeling (AlphaFold/ESMFold).
6. **Antibody coverage**: Only CDR-H3 sequences. Full variable domain (VH+VL) modeling would be more industrially relevant.
7. **No cross-val**: Single train/val/test split. k-fold CV deferred for computational cost.
8. **Toy instability proxy**: The instability heuristic is not the biochemical instability index (Guruprasad et al., 1990).

---

## Future Directions

- **GPU fine-tuning**: Run adapter fine-tuning with ESM-2 150M on GPU
- **Full antibody modeling**: Include VH/VL domain + framework regions + post-translational modifications
- **3D structure integration**: ESMFold-predicted structures + 3D GNN
- **Active learning loop**: Wet-lab feedback integration for iterative refinement
- **Cross-validation**: k-fold CV with statistical comparison of models
- **More tasks**: Solubility prediction, expression prediction, immunogenicity prediction
- **Sequence generation**: Fine-tune ESM-2 for therapeutic peptide generation

---

## Repository Structure

```
protein-candidate-triage/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── configs/default.yaml
├── streamlit_app.py                    # Interactive demo
├── data/
│   └── processed/
│       ├── property_dataset.csv        # Small curated (v1)
│       └── property_dataset_v2.csv     # Large curated (v2, 2691 seqs)
├── src/protein_triage/
│   ├── config.py                       # YAML config loader
│   ├── utils.py                        # Device, seeding, checkpoint I/O
│   ├── data/
│   │   ├── curated.py                  # Curated dataset builder
│   │   └── datasets.py                 # PyTorch Dataset + DataLoader
│   ├── features/
│   │   ├── biophysical.py              # 34-dim interpretable features
│   │   ├── esm_embeddings.py           # ESM-2 frozen embedding extractor
│   │   ├── esm_finetune.py             # ESM-2 adapter fine-tuning
│   │   └── contact_prediction.py       # Contact map + structural features
│   ├── models/
│   │   ├── fusion.py                   # MultiTaskFusionModel + baselines
│   │   └── gnn.py                      # Lightweight GNN + PyG GNN
│   ├── train.py                        # Frozen embedding training + ablation
│   ├── train_finetune.py               # Adapter fine-tuning training
│   └── evaluate.py                     # Evaluation, plots, candidate ranking
├── scripts/
│   ├── run_pipeline.py                 # End-to-end pipeline (frozen mode)
│   └── download_data.py                # Dataset downloader (UniProt + lit)
├── tests/
│   ├── test_features.py
│   └── test_pipeline.py
├── examples/
│   └── candidates.csv
└── outputs/
    ├── checkpoints/                    # Saved model checkpoints
    ├── figures/                        # Generated figures
    └── results.json                    # Training metrics
```

---

## Citation

```
@software{protein_candidate_triage,
  author = {Xiang Jiao},
  title = {Protein Candidate Triage: Multi-task Property Prediction with ESM-2},
  year = {2026},
  url = {https://github.com/babylovestudy/protein-candidate-triage}
}
```

---

## License

MIT License. See LICENSE for details.
