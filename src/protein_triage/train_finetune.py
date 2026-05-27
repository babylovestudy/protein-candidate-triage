"""Fine-tuning training loop for ESM-2 + Adapters + Task Head.

Unlike train.py (which uses frozen pre-extracted embeddings), this module
trains the full model end-to-end with gradient flow through adapter modules
and top encoder layers.

Usage:
    python -m protein_triage.train_finetune [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.amp import GradScaler, autocast

from .config import resolve_config
from .data.curated import load_curated_dataset
from .data.datasets import make_splits
from .features.biophysical import BiophysicalExtractor
from .features.esm_finetune import AdapterESMModel
from .features.esm_embeddings import ESMEmbedder
from .utils import count_parameters, get_device, set_seed


# ---------------------------------------------------------------------------
# Sequence dataset for fine-tuning (tokenizes on-the-fly)
# ---------------------------------------------------------------------------

class SequenceDataset(Dataset):
    """Lightweight dataset: sequences + labels, no pre-computed embeddings."""

    def __init__(self, sequences: list[str], labels: np.ndarray):
        self.sequences = sequences
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self._n_tasks = labels.shape[1]

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict:
        return {
            "sequence": self.sequences[idx],
            "labels": self.labels[idx],
        }

    @property
    def n_tasks(self) -> int:
        return self._n_tasks


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        matthews_corrcoef,
        roc_auc_score,
    )

    n_tasks = y_true.shape[1]
    metrics: dict[str, float] = {}
    for t in range(n_tasks):
        if len(np.unique(y_true[:, t])) < 2:
            for m in ["auroc", "auprc", "f1", "mcc", "acc"]:
                metrics[f"task{t}_{m}"] = 0.0 if m != "auroc" else 0.5
            continue
        yt, yp = y_true[:, t], y_prob[:, t]
        ypred = (yp >= 0.5).astype(np.float32)
        metrics[f"task{t}_auroc"] = roc_auc_score(yt, yp)
        metrics[f"task{t}_auprc"] = average_precision_score(yt, yp)
        metrics[f"task{t}_f1"] = f1_score(yt, ypred, zero_division=0)
        metrics[f"task{t}_mcc"] = matthews_corrcoef(yt, ypred)
        metrics[f"task{t}_acc"] = accuracy_score(yt, ypred)

    for m in ["auroc", "auprc", "f1", "mcc", "acc"]:
        vals = [metrics[f"task{t}_{m}"] for t in range(n_tasks)]
        metrics[f"macro_{m}"] = float(np.mean(vals))
    return metrics


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_finetune(config_path: str | Path | None = None) -> dict:
    cfg = resolve_config(config_path)
    ft_cfg = cfg.get("finetune", {})
    set_seed(cfg["data"]["seed"])
    device = get_device()

    # --- Data ---
    dataset_path = cfg["data"].get("dataset_path", "data/processed/property_dataset_v2.csv")
    df = load_curated_dataset(output_path=None)  # Don't overwrite with small dataset
    if Path(dataset_path).exists():
        df = pd.read_csv(dataset_path)

    print(f"Dataset: {len(df)} sequences")
    task_columns = cfg["data"]["tasks"]
    sequences = df["sequence"].tolist()
    labels = df[task_columns].to_numpy(dtype=np.float32)

    # Split
    idx_all = np.arange(len(df))
    from sklearn.model_selection import train_test_split
    idx_train, idx_temp = train_test_split(
        idx_all, test_size=0.3, random_state=cfg["data"]["seed"],
        stratify=labels[:, 0] if labels[:, 0].sum() > 1 and (len(labels) - labels[:, 0].sum()) > 1 else None,
    )
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=0.5, random_state=cfg["data"]["seed"],
    )

    train_ds = SequenceDataset(
        [sequences[i] for i in idx_train], labels[idx_train]
    )
    val_ds = SequenceDataset(
        [sequences[i] for i in idx_val], labels[idx_val]
    )
    test_ds = SequenceDataset(
        [sequences[i] for i in idx_test], labels[idx_test]
    )
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    batch_size = cfg["training"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False)

    # --- Model ---
    model_name = cfg["features"]["esm_model"]
    n_tasks = len(task_columns)

    print(f"\nBuilding model: {model_name}")
    print(f"  Adapter dim: {ft_cfg.get('adapter_dim', 64)}")
    print(f"  Unfreeze top N: {ft_cfg.get('unfreeze_top_n', 2)}")

    model = AdapterESMModel(
        model_name=model_name,
        n_tasks=n_tasks,
        max_length=ft_cfg.get("max_length", 150),
        pooling=cfg["features"]["pooling"],
        adapter_dim=ft_cfg.get("adapter_dim", 64),
        unfreeze_top_n=ft_cfg.get("unfreeze_top_n", 2),
        head_hidden_dims=cfg["model"]["hidden_dims"],
        head_dropout=cfg["model"]["dropout"],
    ).to(device)

    total_p = model.esm.total_params
    trainable_p = model.esm.trainable_params
    head_p = count_parameters(model.head)
    print(f"  ESM total params: {total_p:,}")
    print(f"  ESM trainable: {trainable_p:,} ({100*trainable_p/total_p:.1f}%)")
    print(f"  Head params: {head_p:,}")

    # --- Loss & optimizer ---
    pos_counts = df[task_columns].sum().values
    neg_counts = len(df) - pos_counts
    pos_weight = torch.tensor(
        [neg / max(pos, 1) for pos, neg in zip(pos_counts, neg_counts)],
        dtype=torch.float32,
    ).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    ft_lr = ft_cfg.get("learning_rate", 5e-5)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.esm.parameters(), "lr": ft_lr},
            {"params": model.head.parameters(), "lr": ft_lr * 10},
        ],
        weight_decay=cfg["training"]["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=cfg["training"]["lr_patience"],
    )

    use_amp = ft_cfg.get("use_amp", False)
    grad_accum = ft_cfg.get("grad_accumulation_steps", 1)
    scaler = GradScaler() if use_amp else None

    # --- Training loop ---
    best_val_loss = float("inf")
    patience_counter = 0
    epochs = cfg["training"]["epochs"]

    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            seqs = batch["sequence"]
            labels_b = batch["labels"].to(device)

            if use_amp:
                with autocast("cuda" if "cuda" in str(device) else "cpu"):
                    logits = model(seqs, return_logits=True)
                    loss = loss_fn(logits, labels_b) / grad_accum
            else:
                logits = model(seqs, return_logits=True)
                loss = loss_fn(logits, labels_b) / grad_accum

            if use_amp and scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                if use_amp and scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip_norm"])
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip_norm"])
                    optimizer.step()
                optimizer.zero_grad()

            total_loss += loss.item() * grad_accum

        avg_train_loss = total_loss / len(train_loader)

        # Validate
        model.eval()
        val_loss = 0.0
        all_val_labels, all_val_probs = [], []
        with torch.no_grad():
            for batch in val_loader:
                seqs = batch["sequence"]
                labels_b = batch["labels"].to(device)
                logits = model(seqs, return_logits=True)
                val_loss += loss_fn(logits, labels_b).item()
                all_val_labels.append(labels_b.cpu().numpy())
                all_val_probs.append(torch.sigmoid(logits).cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        val_metrics = compute_metrics(
            np.concatenate(all_val_labels), np.concatenate(all_val_probs)
        )
        val_metrics["val_loss"] = avg_val_loss
        scheduler.step(avg_val_loss)

        # Checkpoint
        if avg_val_loss < best_val_loss - 1e-5:
            best_val_loss = avg_val_loss
            patience_counter = 0
            out_dir = Path(cfg["output"]["model_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": {k: str(v) for k, v in cfg.items()},
                    "n_tasks": n_tasks,
                    "task_columns": task_columns,
                    "val_metrics": val_metrics,
                },
                out_dir / "finetuned_best.pt",
            )
        else:
            patience_counter += 1

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"train_loss={avg_train_loss:.4f} | val_loss={avg_val_loss:.4f} | "
                f"macro_auroc={val_metrics.get('macro_auroc', 0):.3f}"
            )

        if patience_counter >= cfg["training"]["early_stop_patience"]:
            print(f"Early stopping at epoch {epoch}")
            break

    # --- Test evaluation ---
    print("\nRunning test evaluation...")
    checkpoint = torch.load(
        Path(cfg["output"]["model_dir"]) / "finetuned_best.pt",
        map_location=str(device), weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    test_loss = 0.0
    all_test_labels, all_test_probs = [], []
    with torch.no_grad():
        for batch in test_loader:
            seqs = batch["sequence"]
            labels_b = batch["labels"].to(device)
            logits = model(seqs, return_logits=True)
            test_loss += loss_fn(logits, labels_b).item()
            all_test_labels.append(labels_b.cpu().numpy())
            all_test_probs.append(torch.sigmoid(logits).cpu().numpy())

    test_metrics = compute_metrics(
        np.concatenate(all_test_labels), np.concatenate(all_test_probs)
    )
    test_metrics["test_loss"] = test_loss / len(test_loader)

    print("\nTest metrics:")
    for k, v in sorted(test_metrics.items()):
        print(f"  {k}: {v:.4f}")

    # Save results
    results = {
        "model_name": model_name,
        "adapter_dim": ft_cfg.get("adapter_dim", 64),
        "unfreeze_top_n": ft_cfg.get("unfreeze_top_n", 2),
        "esm_total_params": total_p,
        "esm_trainable_params": trainable_p,
        "test_metrics": test_metrics,
        "val_metrics": val_metrics,
    }
    out_dir = Path(cfg["output"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "finetune_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Results saved to {out_dir / 'finetune_results.json'}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="YAML config path")
    args = parser.parse_args()
    train_finetune(args.config)


if __name__ == "__main__":
    main()
