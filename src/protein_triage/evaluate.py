"""Evaluation and visualization for protein property prediction models.

Generates:
- ROC and PR curves per task
- Confusion matrices
- t-SNE embedding visualization
- Feature importance from biophysical baseline
- Ablation comparison bar charts
- Ranked candidate output
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.manifold import TSNE

from .config import resolve_config
from .data.curated import load_curated_dataset
from .data.datasets import PropertyDataset, build_dataloaders, make_splits
from .features.biophysical import FEATURE_SPEC, BiophysicalExtractor
from .features.esm_embeddings import ESMEmbedder
from .models.fusion import BiophysicalMLP, MultiTaskFusionModel, SingleModalMLP
from .utils import get_device, load_checkpoint


# ---------------------------------------------------------------------------
# Figure generators
# ---------------------------------------------------------------------------

def plot_roc_pr_curves(
    all_labels: np.ndarray,
    all_probs: np.ndarray,
    task_names: list[str],
    save_path: str | Path,
) -> None:
    """Per-task ROC and PR curves."""
    from sklearn.metrics import (
        auc,
        average_precision_score,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
    )

    n_tasks = len(task_names)
    fig, axes = plt.subplots(2, n_tasks, figsize=(5 * n_tasks, 10))
    if n_tasks == 1:
        axes = axes.reshape(2, 1)

    colors = sns.color_palette("husl", n_tasks)

    for t in range(n_tasks):
        yt = all_labels[:, t]
        yp = all_probs[:, t]

        if len(np.unique(yt)) < 2:
            axes[0, t].set_title(f"{task_names[t]}\n(single class — no curve)")
            axes[1, t].set_title(f"{task_names[t]}\n(single class — no curve)")
            continue

        # ROC
        fpr, tpr, _ = roc_curve(yt, yp)
        auroc = roc_auc_score(yt, yp)
        axes[0, t].plot(fpr, tpr, color=colors[t], lw=2, label=f"AUROC={auroc:.3f}")
        axes[0, t].plot([0, 1], [0, 1], "k--", lw=1)
        axes[0, t].set_xlabel("False Positive Rate")
        axes[0, t].set_ylabel("True Positive Rate")
        axes[0, t].set_title(f"ROC: {task_names[t]}")
        axes[0, t].legend(loc="lower right")

        # PR
        precision, recall, _ = precision_recall_curve(yt, yp)
        auprc = average_precision_score(yt, yp)
        axes[1, t].plot(recall, precision, color=colors[t], lw=2, label=f"AUPRC={auprc:.3f}")
        axes[1, t].axhline(y=yt.mean(), color="k", ls="--", lw=1, label="baseline")
        axes[1, t].set_xlabel("Recall")
        axes[1, t].set_ylabel("Precision")
        axes[1, t].set_title(f"PR: {task_names[t]}")
        axes[1, t].legend(loc="lower left")

    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_tsne_embeddings(
    esm_embeddings: np.ndarray,
    labels: np.ndarray,
    task_names: list[str],
    seq_ids: list[str],
    save_path: str | Path,
) -> None:
    """t-SNE visualization of ESM-2 embeddings colored by task labels."""
    n_tasks = len(task_names)
    fig, axes = plt.subplots(1, n_tasks, figsize=(6 * n_tasks, 5))
    if n_tasks == 1:
        axes = [axes]

    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(esm_embeddings) - 1))
    emb_2d = tsne.fit_transform(esm_embeddings)

    for t in range(n_tasks):
        ax = axes[t]
        pos = labels[:, t] == 1
        neg = labels[:, t] == 0
        ax.scatter(emb_2d[neg, 0], emb_2d[neg, 1], c="steelblue", alpha=0.5, s=30, label="negative")
        ax.scatter(emb_2d[pos, 0], emb_2d[pos, 1], c="coral", alpha=0.7, s=50, label="positive")
        ax.set_title(f"ESM-2 t-SNE: {task_names[t]}")
        ax.legend()

    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_ablation_comparison(
    ablation_results: dict[str, dict],
    save_path: str | Path,
) -> None:
    """Bar chart comparing ablation model metrics."""
    models = list(ablation_results.keys())
    metric_names = ["macro_auroc", "macro_auprc", "macro_f1", "macro_mcc"]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(models))
    width = 0.18
    colors = sns.color_palette("Set2", len(metric_names))

    for i, (metric, color) in enumerate(zip(metric_names, colors)):
        values = [
            ablation_results[m]["test_metrics"].get(metric, 0)
            for m in models
        ]
        bars = ax.bar(x + i * width, values, width, label=metric.replace("macro_", ""), color=color)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + width * (len(metric_names) - 1) / 2)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel("Score")
    ax.set_title("Ablation Study: ESM-2 vs Biophysical vs Fusion")
    ax.legend(loc="lower right")
    ax.set_ylim(0, 1.1)
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(
    model: BiophysicalMLP,
    save_path: str | Path,
) -> None:
    """First-layer weight magnitude as proxy for biophysical feature importance."""
    first_weights = model.trunk.net[0].weight.detach().cpu().numpy()  # (H, 34)
    importance = np.abs(first_weights).mean(axis=0)  # (34,)
    sorted_idx = np.argsort(importance)[::-1]
    feature_names = np.array(FEATURE_SPEC.all_names)

    fig, ax = plt.subplots(figsize=(10, 6))
    top_k = min(20, len(feature_names))
    ax.barh(np.arange(top_k)[::-1], importance[sorted_idx[:top_k]], color="steelblue")
    ax.set_yticks(np.arange(top_k)[::-1])
    ax.set_yticklabels(feature_names[sorted_idx[:top_k]])
    ax.set_xlabel("Mean |weight| (first layer)")
    ax.set_title("Biophysical Feature Importance (Biophysical-only MLP)")
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Full evaluation pipeline
# ---------------------------------------------------------------------------

def run_evaluation(
    config_path: str | Path | None = None,
    model_path: str | Path | None = None,
) -> dict:
    """Run full evaluation: ROC/PR, t-SNE, ablation, feature importance, ranked output."""
    cfg = resolve_config(config_path)
    device = get_device()
    figure_dir = Path(cfg["output"]["figure_dir"])
    figure_dir.mkdir(parents=True, exist_ok=True)

    # Data
    dataset_path = cfg["data"].get("dataset_path", "data/processed/property_dataset.csv")
    df = load_curated_dataset(output_path=dataset_path, seed=cfg["data"]["seed"])
    task_columns = cfg["data"]["tasks"]
    sequences = df["sequence"].tolist()
    seq_ids = df["sequence_id"].tolist()

    embedder = ESMEmbedder(
        model_name=cfg["features"]["esm_model"],
        max_length=cfg["features"]["max_length"],
        pooling=cfg["features"]["pooling"],
        cache_dir=cfg["features"].get("cache_dir"),
        device=str(device),
    )
    esm_embeddings = embedder.embed(sequences)
    biophysical_features = BiophysicalExtractor.extract_batch(sequences)

    train_ds, val_ds, test_ds = make_splits(
        df, esm_embeddings, biophysical_features, task_columns,
        val_size=cfg["data"]["split"]["val"],
        test_size=cfg["data"]["split"]["test"],
        seed=cfg["data"]["seed"],
    )
    loaders = build_dataloaders(
        train_ds, val_ds, test_ds, batch_size=cfg["training"]["batch_size"]
    )

    n_tasks = len(task_columns)
    esm_dim = esm_embeddings.shape[1]
    phys_dim = biophysical_features.shape[1]

    # Load best fusion model
    model = MultiTaskFusionModel(
        esm_dim=esm_dim, biophysical_dim=phys_dim, n_tasks=n_tasks,
        hidden_dims=cfg["model"]["hidden_dims"],
        dropout=cfg["model"]["dropout"],
        use_biophysical=True,
    ).to(device)

    mp = model_path or (cfg["output"]["model_dir"] + "/best.pt")
    if Path(mp).exists():
        load_checkpoint(mp, model, map_location=str(device))
        print(f"Loaded model from {mp}")
    else:
        print(f"Model not found at {mp}; using untrained model for evaluation")

    # Collect predictions on test set
    model.eval()
    all_labels, all_probs = [], []
    with torch.no_grad():
        for batch in loaders["test"]:
            esm_emb = batch["esm_embedding"].to(device)
            phys = batch["biophysical"].to(device)
            labels = batch["labels"]
            logits = model(esm_emb, phys)
            all_labels.append(labels)
            all_probs.append(torch.sigmoid(logits).cpu())

    labels_np = torch.cat(all_labels).numpy()
    probs_np = torch.cat(all_probs).numpy()

    # Generate figures
    print("Generating ROC/PR curves...")
    plot_roc_pr_curves(labels_np, probs_np, task_columns, figure_dir / "roc_pr_curves.png")

    print("Generating t-SNE visualization...")
    plot_tsne_embeddings(esm_embeddings, BiophysicalExtractor.extract_batch(sequences), task_columns, seq_ids, figure_dir / "tsne_embeddings.png")

    # Feature importance from biophysical model
    print("Generating feature importance...")
    bphys_model = BiophysicalMLP(input_dim=phys_dim, n_tasks=n_tasks).to(device)
    bp = cfg["output"]["model_dir"] + "/Biophysical_only_best.pt"
    if Path(bp).exists():
        load_checkpoint(bp, bphys_model, map_location=str(device))
        plot_feature_importance(bphys_model, figure_dir / "feature_importance.png")

    # Ablation comparison
    ab_file = Path(cfg["output"]["results_dir"]) / "ablation_results.json"
    if ab_file.exists():
        import json
        with open(ab_file) as f:
            ablation = json.load(f)
        plot_ablation_comparison(ablation, figure_dir / "ablation_comparison.png")
        print("Generated ablation comparison.")

    print(f"All figures saved to {figure_dir}")
    return {"labels": labels_np, "probs": probs_np, "task_names": task_columns}


# ---------------------------------------------------------------------------
# Rank candidates
# ---------------------------------------------------------------------------

def rank_candidates(
    candidates_csv: str | Path,
    model_path: str | Path,
    output_path: str | Path,
    config_path: str | Path | None = None,
) -> pd.DataFrame:
    """Rank candidate sequences using a trained model.

    Outputs candidates sorted by therapeutic developability score.
    Therapeutic score = (AMP_score + (1-HEM_score) + CPP_score) / 3
    i.e., favors functional peptides with low hemolytic risk.
    """
    cfg = resolve_config(config_path) if config_path else resolve_config()
    device = get_device()

    df = pd.read_csv(candidates_csv)
    if "sequence" not in df.columns:
        raise ValueError("candidates CSV must have a 'sequence' column")
    if "sequence_id" not in df.columns:
        df["sequence_id"] = [f"cand_{i:04d}" for i in range(len(df))]

    sequences = df["sequence"].tolist()

    # Extract features
    embedder = ESMEmbedder(
        model_name=cfg["features"]["esm_model"],
        max_length=cfg["features"]["max_length"],
        pooling=cfg["features"]["pooling"],
        device=str(device),
    )
    esm_emb = embedder.embed(sequences)
    phys_emb = BiophysicalExtractor.extract_batch(sequences)

    # Load model
    checkpoint = torch.load(model_path, map_location=str(device), weights_only=False)
    n_tasks = checkpoint.get("n_tasks", len(cfg["data"]["tasks"]))
    esm_dim = checkpoint.get("esm_dim", esm_emb.shape[1])
    phys_dim = checkpoint.get("phys_dim", phys_emb.shape[1])

    model = MultiTaskFusionModel(
        esm_dim=esm_dim, biophysical_dim=phys_dim, n_tasks=n_tasks,
        hidden_dims=cfg["model"]["hidden_dims"],
        dropout=cfg["model"]["dropout"],
        use_biophysical=True,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    with torch.no_grad():
        logits = model(
            torch.tensor(esm_emb, dtype=torch.float32).to(device),
            torch.tensor(phys_emb, dtype=torch.float32).to(device),
        )
        scores = torch.sigmoid(logits).cpu().numpy()

    out = df.copy()
    task_names = cfg["data"]["tasks"]
    for t, task in enumerate(task_names):
        out[f"score_{task}"] = scores[:, t].round(4)

    # Therapeutic developability score
    # High AMP + Low hemolytic + High CPP = good therapeutic candidate
    amp_idx = task_names.index("is_antimicrobial") if "is_antimicrobial" in task_names else 0
    hem_idx = task_names.index("is_hemolytic") if "is_hemolytic" in task_names else 1
    cpp_idx = task_names.index("is_cell_penetrating") if "is_cell_penetrating" in task_names else 2

    out["therapeutic_score"] = (
        (scores[:, amp_idx] + (1.0 - scores[:, hem_idx]) + scores[:, cpp_idx]) / 3.0
    ).round(4)

    # Risk flags
    out["risk_flags"] = [
        ";".join(BiophysicalExtractor.risk_flags(seq)) for seq in sequences
    ]

    # Penalize flagged candidates
    out["risk_penalty"] = out["risk_flags"].apply(
        lambda f: 0.15 if f != "none" else 0.0
    )
    out["adjusted_score"] = (
        out["therapeutic_score"] - out["risk_penalty"]
    ).clip(0.0, 1.0).round(4)

    out = out.sort_values("adjusted_score", ascending=False).reset_index(drop=True)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    print(f"Wrote ranked candidates to {output_path}")
    cols = ["sequence_id", "therapeutic_score", "adjusted_score", "risk_flags"]
    print(out[cols].head(15).to_string(index=False))
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate protein property prediction model")
    parser.add_argument("--config", default=None, help="YAML config path")
    parser.add_argument("--model", default=None, help="Model checkpoint path")
    parser.add_argument("--mode", choices=["eval", "rank"], default="eval")
    parser.add_argument("--candidates", default="examples/candidates.csv")
    parser.add_argument("--output", default="outputs/ranked_candidates.csv")
    args = parser.parse_args()

    if args.mode == "rank":
        rank_candidates(args.candidates, args.model or "outputs/checkpoints/best.pt", args.output, args.config)
    else:
        run_evaluation(config_path=args.config, model_path=args.model)


if __name__ == "__main__":
    main()
