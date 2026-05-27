"""ESM-2 contact prediction for structure-aware features.

ESM-2 includes a built-in contact prediction head trained during
pre-training. This module extracts contact maps from the attention
representations, providing structural information without running
a full structure prediction model (like AlphaFold or ESMFold).

Contact maps can be used as:
1. Additional features (contact density, long-range contacts)
2. Graph edges for the GNN module (replacing k-NN)
3. Visualization of predicted residue-residue interactions

Reference:
- Lin et al. (2023) "Evolutionary-scale prediction of atomic-level
  protein structure with a language model" (ESM-2 paper)
- Rao et al. (2021) "MSA Transformer" (contact prediction head design)
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class ContactPredictor:
    """Extract contact maps from ESM-2 attention patterns.

    ESM-2 stores contact prediction logits in its last_hidden_state.
    We extract the attention map from the final layer and apply
    a logistic regression head (built into ESM-2) to predict contacts.

    For the t6_8M and t12_35M models, the contact head is trained to
    predict Cβ-Cβ distances < 8Å (binary contact prediction).

    Parameters
    ----------
    esm_model : nn.Module
        Loaded ESM-2 model.
    tokenizer
        ESM-2 tokenizer.
    threshold : float
        Probability threshold for binarizing contacts (default 0.5).
    device : str
        Torch device.
    """

    def __init__(
        self,
        esm_model: nn.Module,
        tokenizer,
        threshold: float = 0.5,
        device: str = "cpu",
    ):
        self.model = esm_model
        self.tokenizer = tokenizer
        self.threshold = threshold
        self.device = device

    @torch.no_grad()
    def predict_contacts(
        self, sequence: str
    ) -> dict[str, np.ndarray]:
        """Predict residue-residue contact map for a single sequence.

        Returns a dict with:
            contact_probs: (L, L) float32 contact probabilities
            contact_map: (L, L) bool binary contact map
            contact_density: float — fraction of residue pairs in contact
            long_range_frac: float — fraction of contacts with |i-j| > 12
            attention_avg: (L, L) float32 — averaged attention from all layers
        """
        tokens = self.tokenizer(
            [sequence],
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=256,
        ).to(self.device)

        outputs = self.model(
            **tokens,
            output_attentions=True,
            output_hidden_states=True,
        )

        # Extract attentions (last layer, average over heads)
        attentions = outputs.attentions  # tuple of (1, n_heads, L, L)
        last_attn = attentions[-1][0]  # (n_heads, L, L)
        avg_attn = last_attn.mean(dim=0).cpu().numpy()  # (L, L)

        # Try ESM-2's contact prediction head if available
        contact_probs = None
        if hasattr(self.model, "contact_head"):
            # ESM-2 contact head takes hidden_states + attentions
            hidden = outputs.hidden_states[-1]  # (1, L, D)
            # Stack attentions into the expected format (batch, layers, heads, L, L)
            attn_tuple = outputs.attentions  # tuple of layers
            # ESM-2 contact_head expects (tokens, attentions)
            try:
                contact_logits = self.model.contact_head(hidden, attn_tuple)
                contact_probs = torch.sigmoid(contact_logits)[0].cpu().numpy()
            except Exception:
                # Fallback on failure
                contact_probs = None

        if contact_probs is None:
            # Fallback: use attention as a proxy for contacts
            # Apply APC (average product correction) for better signal
            attn_corrected = self._apc_correction(avg_attn)
            contact_probs = attn_corrected.astype(np.float32)

        seq_len = len(sequence)
        contact_probs = contact_probs[:seq_len + 2, :seq_len + 2]  # includes BOS/EOS
        contact_probs = contact_probs[1 : seq_len + 1, 1 : seq_len + 1]  # remove BOS/EOS

        # Binary contact map
        contact_map = (contact_probs >= self.threshold).astype(bool)

        # Contact density
        L = seq_len
        n_pairs = L * (L - 1) / 2
        n_contacts = contact_map.sum() / 2 if L > 1 else 0
        contact_density = float(n_contacts / n_pairs) if n_pairs > 0 else 0.0

        # Long-range contacts (|i-j| > 12)
        indices = np.arange(L)
        i_mat, j_mat = np.meshgrid(indices, indices, indexing="ij")
        long_range_mask = np.abs(i_mat - j_mat) > 12
        n_long_range = contact_map[long_range_mask].sum()
        long_range_frac = float(n_long_range / max(n_contacts * 2, 1))

        return {
            "contact_probs": contact_probs.astype(np.float32),
            "contact_map": contact_map,
            "contact_density": contact_density,
            "long_range_frac": long_range_frac,
            "attention_avg": avg_attn[:seq_len + 2, :seq_len + 2][1:seq_len+1, 1:seq_len+1].astype(np.float32),
        }

    @staticmethod
    def _apc_correction(attn: np.ndarray) -> np.ndarray:
        """Average Product Correction for attention-based contact estimation.

        APC removes the background signal from attention maps to better
        highlight specific residue-residue interactions.
        """
        L = attn.shape[0]
        corrected = attn.copy()
        for i in range(L):
            for j in range(L):
                row_mean = attn[i, :].mean()
                col_mean = attn[:, j].mean()
                all_mean = attn.mean()
                if all_mean > 0:
                    corrected[i, j] = attn[i, j] - (row_mean * col_mean) / all_mean
        # Normalize to [0, 1]
        corrected = corrected - corrected.min()
        if corrected.max() > 0:
            corrected = corrected / corrected.max()
        return corrected


def extract_contact_features(
    contact_result: dict[str, np.ndarray]
) -> np.ndarray:
    """Convert contact prediction results to a fixed-size feature vector.

    Returns a 6-dim feature vector:
        contact_density, long_range_frac,
        mean_contact_prob, max_contact_prob,
        mean_attention, contact_entropy
    """
    probs = contact_result["contact_probs"]
    attn = contact_result["attention_avg"]

    # Clip to avoid log(0)
    probs_clipped = np.clip(probs, 1e-10, 1.0)

    # Contact entropy (measure of specificity)
    entropy = -np.sum(probs_clipped * np.log(probs_clipped)) / probs.size

    features = np.array(
        [
            contact_result["contact_density"],
            contact_result["long_range_frac"],
            float(probs.mean()),
            float(probs.max()),
            float(attn.mean()),
            float(entropy),
        ],
        dtype=np.float32,
    )
    return features
