#!/usr/bin/env python
"""Streamlit demo: Protein Candidate Triage.

Interactive web UI for predicting peptide/protein properties
using a trained multi-task model.

Usage:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from protein_triage.features.biophysical import BiophysicalExtractor
from protein_triage.features.esm_embeddings import ESMEmbedder
from protein_triage.models.fusion import MultiTaskFusionModel


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Protein Candidate Triage",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 Protein Candidate Triage")
st.markdown(
    "**Multi-task property prediction for therapeutic peptide & protein candidates**  \n"
    "Predicts antimicrobial activity, hemolytic risk, and cell-penetrating potential "
    "using ESM-2 protein language model embeddings."
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Model Settings")
    model_path = st.text_input(
        "Model checkpoint",
        value="outputs/checkpoints/best.pt",
        help="Path to a trained model checkpoint (.pt file)",
    )
    esm_model = st.selectbox(
        "ESM-2 variant",
        options=[
            "facebook/esm2_t6_8M_UR50D",
            "facebook/esm2_t12_35M_UR50D",
            "facebook/esm2_t30_150M_UR50D",
        ],
        index=0,
        help="Smaller models are faster but less accurate",
    )

    st.divider()
    st.header("Example Sequences")
    examples = {
        "Magainin-2 (antimicrobial)": "GIGKFLHSAKKFGKAFVGEIMNS",
        "Melittin (antimicrobial + hemolytic)": "GIGAVLKVLTTGLPALISWIKRKRQQ",
        "TAT (cell-penetrating)": "GRKKRRQRRRPPQ",
        "Penetratin (cell-penetrating)": "RQIKIWFQNRRMKWKK",
        "Herceptin CDR-H3 (antibody)": "WGGDGFYAMDY",
        "High-risk poly-Gly": "GGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGG",
        "High-risk poly-Leu": "LLLLVVVVIIIIMMMMFFFFYYYYLLLLVVVVIIIIMMMM",
    }
    selected_example = st.selectbox("Load example", [""] + list(examples.keys()))
    if selected_example:
        st.session_state["input_seq"] = examples[selected_example]

    st.divider()
    st.caption(
        "Protein Candidate Triage v0.2.0  \n"
        "Xiang Jiao | SJTU | 2026  \n"
        "[GitHub](https://github.com/babylovestudy/protein-candidate-triage)"
    )

# ---------------------------------------------------------------------------
# Cache model loading
# ---------------------------------------------------------------------------

@st.cache_resource
def load_models(model_path: str, esm_model_name: str) -> tuple:
    """Load ESM-2 embedder and trained task model."""
    # Load task model
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    n_tasks = checkpoint.get("n_tasks", 3)
    esm_dim = checkpoint.get("esm_dim", 480)
    phys_dim = checkpoint.get("phys_dim", 34)
    task_columns = checkpoint.get("task_columns", ["is_antimicrobial", "is_hemolytic", "is_cell_penetrating"])

    model = MultiTaskFusionModel(
        esm_dim=esm_dim,
        biophysical_dim=phys_dim,
        n_tasks=n_tasks,
        hidden_dims=[256, 128, 64],
        dropout=0.2,
        use_biophysical=True,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    # Load ESM-2
    embedder = ESMEmbedder(
        model_name=esm_model_name,
        max_length=256,
        pooling="mean",
        device="cpu",
    )

    return model, embedder, task_columns


# ---------------------------------------------------------------------------
# Prediction function
# ---------------------------------------------------------------------------

def predict_sequence(
    sequence: str, model, embedder, task_columns: list[str]
) -> dict:
    """Run prediction on a single sequence."""
    seq = BiophysicalExtractor.normalize(sequence)
    esm_emb = embedder.embed([seq])
    phys_emb = BiophysicalExtractor.extract_batch([seq])
    risk = BiophysicalExtractor.risk_flags(seq)

    with torch.no_grad():
        logits = model(
            torch.tensor(esm_emb),
            torch.tensor(phys_emb),
        )
        probs = torch.sigmoid(logits)[0].numpy()

    # Therapeutic score: AMP + (1-HEM) + CPP / 3
    amp_idx = task_columns.index("is_antimicrobial") if "is_antimicrobial" in task_columns else 0
    hem_idx = task_columns.index("is_hemolytic") if "is_hemolytic" in task_columns else 1
    cpp_idx = task_columns.index("is_cell_penetrating") if "is_cell_penetrating" in task_columns else 2

    therapeutic = float(
        (probs[amp_idx] + (1.0 - probs[hem_idx]) + probs[cpp_idx]) / 3.0
    )
    risk_penalty = 0.15 if risk != ["none"] else 0.0
    adjusted = max(0.0, therapeutic - risk_penalty)

    return {
        "sequence": seq,
        "length": len(seq),
        "probabilities": {task_columns[i]: float(probs[i]) for i in range(len(task_columns))},
        "therapeutic_score": round(therapeutic, 4),
        "adjusted_score": round(adjusted, 4),
        "risk_flags": risk,
    }


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------

# Input
st.subheader("Input Sequence")
seq_input = st.text_area(
    "Enter a protein or peptide sequence (single-letter amino acid codes)",
    value=st.session_state.get("input_seq", "GIGKFLHSAKKFGKAFVGEIMNS"),
    height=80,
    help="Paste any protein sequence using standard 20 amino acid codes",
)

# Validation
valid = True
error_msg = ""
if seq_input.strip():
    try:
        seq_clean = BiophysicalExtractor.normalize(seq_input)
    except ValueError as e:
        valid = False
        error_msg = str(e)
else:
    valid = False
    error_msg = "Please enter a sequence"

if not valid:
    st.error(f"Invalid sequence: {error_msg}")

# Predict button
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_btn = st.button(
        "🔬 Predict Properties",
        type="primary",
        disabled=not valid,
        use_container_width=True,
    )

# Results
if predict_btn and valid:
    try:
        model_obj, embedder_obj, tasks = load_models(model_path, esm_model)
        result = predict_sequence(seq_clean, model_obj, embedder_obj, tasks)
    except FileNotFoundError as e:
        st.error(
            f"Model checkpoint not found at `{model_path}`. "
            "Please run `python scripts/run_pipeline.py` first to train a model."
        )
        st.stop()
    except Exception as e:
        st.error(f"Prediction error: {e}")
        st.stop()

    st.divider()
    st.subheader("Prediction Results")

    # Sequence info
    st.markdown(f"**Sequence**: `{result['sequence'][:60]}{'...' if len(result['sequence']) > 60 else ''}`")
    st.markdown(f"**Length**: {result['length']} amino acids")

    # Scores row
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        st.metric("Therapeutic Score", f"{result['therapeutic_score']:.3f}",
                  help="(AMP + (1-HEM) + CPP) / 3")
    with sc2:
        st.metric("Adjusted Score", f"{result['adjusted_score']:.3f}",
                  delta=f"{-0.15 if result['risk_flags'] != ['none'] else 0:.2f}",
                  help="Therapeutic score minus risk penalty")
    with sc3:
        has_risk = result['risk_flags'] != ["none"]
        st.metric("Risk Status", "⚠️ Risk" if has_risk else "✅ Clean",
                  delta_color="inverse" if has_risk else "normal")

    # Per-task probabilities
    st.subheader("Task Predictions")

    prob_df = pd.DataFrame({
        "Task": list(result["probabilities"].keys()),
        "Probability": list(result["probabilities"].values()),
    })
    prob_df["Interpretation"] = prob_df.apply(
        lambda row: _interpret(row["Task"], row["Probability"]), axis=1
    )

    # Bar chart
    st.bar_chart(
        prob_df.set_index("Task")["Probability"],
        horizontal=True,
    )

    # Table
    for _, row in prob_df.iterrows():
        color = "green" if row["Probability"] > 0.5 else "gray"
        st.markdown(
            f"- **{row['Task']}**: `{row['Probability']:.3f}` → {row['Interpretation']}",
            help=f":{color}[{'Positive' if row['Probability'] > 0.5 else 'Negative'}]",
        )

    # Risk flags
    st.subheader("Biophysical Risk Assessment")
    if result["risk_flags"] == ["none"]:
        st.success("No biophysical risk flags detected.")
    else:
        st.warning("Risk flags detected:")
        flag_descriptions = {
            "length_out_of_range": "Sequence length is outside the typical therapeutic range (8-140 aa)",
            "high_hydrophobicity": "Hydrophobic fraction > 48% — may cause aggregation",
            "charge_imbalance": "Charged residue fraction out of range (8-38%) — may affect solubility",
            "too_many_cys": "Cysteine fraction > 8% — risk of disulfide scrambling",
            "repeat_risk": "Consecutive identical residues > 14% — may indicate low complexity",
            "instability_proxy_high": "Instability proxy score > 0.33 — may be less stable",
        }
        for flag in result["risk_flags"]:
            desc = flag_descriptions.get(flag, flag)
            st.markdown(f"- **{flag}**: {desc}")

    # Footer
    st.divider()
    st.caption(
        "Predictions are for research demonstration only. "
        "Not validated for clinical or production use. "
        "See the [README](https://github.com/babylovestudy/protein-candidate-triage) for limitations."
    )


def _interpret(task: str, prob: float) -> str:
    """Return a human-readable interpretation of a prediction."""
    if task == "is_antimicrobial":
        if prob > 0.7:
            return "Likely antimicrobial"
        elif prob > 0.5:
            return "Possibly antimicrobial"
        else:
            return "Not antimicrobial"
    elif task == "is_hemolytic":
        if prob > 0.7:
            return "⚠️ Likely hemolytic (toxic risk)"
        elif prob > 0.5:
            return "Possibly hemolytic (caution)"
        else:
            return "Low hemolytic risk"
    elif task == "is_cell_penetrating":
        if prob > 0.7:
            return "Likely cell-penetrating"
        elif prob > 0.5:
            return "Possibly cell-penetrating"
        else:
            return "Not cell-penetrating"
    return f"Probability: {prob:.3f}"


# Initial state
if "input_seq" not in st.session_state:
    st.session_state["input_seq"] = "GIGKFLHSAKKFGKAFVGEIMNS"
